"""Detektor suara manusia vs AI (model V3) untuk dipakai di luar notebook.

Pipeline di file ini SAMA dengan Bagian 3.3 notebook (tanpa label), lalu
embedding XLS-R (rata-rata layer V3) -> StandardScaler + LogisticRegression.
"""
import hashlib
import json
import os
import shutil
import subprocess
import tempfile

import joblib
import librosa
import numpy as np


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe is None:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    return exe


FFMPEG = find_ffmpeg()


class Detector:
    def __init__(self, model_dir="model", device=None, max_windows=10):
        with open(os.path.join(model_dir, "config.json")) as f:
            self.cfg = cfg = json.load(f)
        self.sr = int(cfg["sr"])
        self.seg_len = int(self.sr * cfg["seg_sec"])
        self.layers = [int(l) for l in cfg["layers"]]
        self.threshold = float(cfg["threshold"])
        self.max_windows = max_windows

        self.clf = joblib.load(os.path.join(model_dir, "classifier.joblib"))
        z = np.load(os.path.join(model_dir, "noise_bank_small.npz"))
        cat, offs = z["cat"].astype(np.float32), z["offs"]
        self.noise_bank = [cat[offs[i]:offs[i + 1]] for i in range(len(offs) - 1)]
        self.floor_pool = z["floors"]

        import torch
        from transformers import AutoModel
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = AutoModel.from_pretrained(cfg["ssl_name"])
        # V3 hanya butuh hidden state sampai layer terbesar (15). Layer sesudahnya dibuang
        # untuk menghemat memori; hidden state layer 9, 11, 15 tidak berubah.
        keep = max(self.layers) + 1
        model.encoder.layers = model.encoder.layers[:keep]
        model.config.num_hidden_layers = keep
        self.model = model.eval().to(self.device)

    # ---------------- pipeline audio (sama dengan notebook) ----------------
    @staticmethod
    def rms_db(y):
        return 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)

    def normalize_loudness(self, y):
        y = y * 10 ** ((self.cfg["target_rms_dbfs"] - self.rms_db(y)) / 20)
        peak = np.max(np.abs(y))
        return (y * (0.99 / peak) if peak > 0.99 else y).astype(np.float32)

    def frame_floor_db(self, y):
        frame = int(self.sr * 0.02)                  # 20 ms, sama dengan notebook
        fr = y[: len(y) // frame * frame].reshape(-1, frame)
        return float(np.percentile(10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12), 10))

    def has_digital_silence(self, y):
        z = np.concatenate([[0], (np.abs(y) <= self.cfg["digital_silence_amp"]).astype(np.int8), [0]])
        d = np.diff(z)
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        longest = int((ends - starts).max()) if len(starts) else 0
        return longest >= self.cfg["digital_silence_sec"] * self.sr

    def clean_stage(self, y):
        y, _ = librosa.effects.trim(y, top_db=self.cfg["trim_top_db"], frame_length=512, hop_length=128)
        return self.normalize_loudness(y)

    def room_noise(self, n, rng):
        seg = self.noise_bank[rng.integers(len(self.noise_bank))]
        reps = int(np.ceil((n + len(seg)) / (2 * len(seg)))) + 1
        tiled = np.tile(np.concatenate([seg, seg[::-1]]), reps)
        start = rng.integers(len(seg))
        return tiled[start:start + n]

    def match_noise_floor(self, y, rng):
        target = rng.choice(self.floor_pool)
        add_pow = 10 ** (target / 10) - 10 ** (self.frame_floor_db(y) / 10)
        if add_pow <= 0:
            return y
        n = self.room_noise(len(y), rng)
        return (y + n * np.sqrt(add_pow) / (np.sqrt(np.mean(n ** 2)) + 1e-12)).astype(np.float32)

    def codec_roundtrip(self, y):
        sr, br, csr = str(self.sr), self.cfg["mp3_bitrate"], str(self.cfg["mp3_sr"])
        enc = subprocess.run([FFMPEG, "-loglevel", "error", "-f", "f32le", "-ar", sr, "-ac", "1", "-i", "pipe:0",
                              "-ar", csr, "-b:a", br, "-f", "mp3", "pipe:1"],
                             input=y.astype(np.float32).tobytes(), capture_output=True, check=True, timeout=120).stdout
        dec = subprocess.run([FFMPEG, "-loglevel", "error", "-f", "mp3", "-i", "pipe:0",
                              "-ar", sr, "-ac", "1", "-f", "f32le", "pipe:1"],
                             input=enc, capture_output=True, check=True, timeout=120).stdout
        out = np.frombuffer(dec, dtype=np.float32)
        return np.pad(out, (0, max(0, len(y) - len(out))))[: len(y)].copy()

    def preprocess(self, y, seed=0):
        rng = np.random.default_rng(seed)
        added = self.has_digital_silence(y)          # diukur pada audio mentah
        y = self.clean_stage(y)
        if added:
            y = self.normalize_loudness(self.match_noise_floor(y, rng))
        y = self.normalize_loudness(self.codec_roundtrip(y))
        return y, added

    # ---------------- membaca file ----------------
    def load_any(self, path):
        """Baca format apa pun lewat ffmpeg, lalu resample dengan librosa (sama seperti notebook)."""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav = tmp.name
        try:
            subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", path, "-vn", "-c:a", "pcm_f32le", wav],
                           check=True, capture_output=True, timeout=300)
            y, _ = librosa.load(wav, sr=self.sr, mono=True)
        finally:
            os.remove(wav)
        return y.astype(np.float32)

    # ---------------- model ----------------
    def windows(self, y):
        L = self.seg_len
        if len(y) <= L:
            if len(y) < L:
                y = np.resize(y, L)                  # wrap-pad, bukan zero-pad
            return np.stack([y]), [0.0]
        n = min(self.max_windows, int(np.ceil(len(y) / L)))
        starts = np.linspace(0, len(y) - L, n).astype(int)
        return np.stack([y[s:s + L] for s in starts]), [float(s) / self.sr for s in starts]

    def embed(self, segs):
        torch = self.torch
        with torch.inference_mode():
            xb = torch.tensor(np.asarray(segs, np.float32))
            xb = (xb - xb.mean(1, keepdim=True)) / (xb.std(1, keepdim=True) + 1e-7)
            hs = self.model(xb.to(self.device), output_hidden_states=True).hidden_states
            E = torch.stack([hs[l].mean(1) for l in self.layers], 1).float().cpu().numpy()
        return E.astype(np.float16).astype(np.float32).mean(1)   # embedding latih disimpan float16

    def predict_wave(self, y, seed=0):
        y_proc, added = self.preprocess(y, seed)
        segs, starts = self.windows(y_proc)
        probs = self.clf.predict_proba(self.embed(segs))[:, 1]
        p = float(np.mean(probs))
        return {
            "p_ai": p,
            "label": "AI" if p >= self.threshold else "Manusia",
            "threshold": self.threshold,
            "window_starts_sec": starts,
            "window_p_ai": [float(v) for v in probs],
            "digital_silence": bool(added),
            "duration_sec": len(y) / self.sr,
        }

    def predict_file(self, path):
        y = self.load_any(path)
        if len(y) < 0.5 * self.sr:
            raise ValueError("Audio terlalu pendek. Minimal 0,5 detik, idealnya 3 detik atau lebih.")
        with open(path, "rb") as f:                   # seed dari isi file -> hasil selalu sama
            seed = int(hashlib.md5(f.read()).hexdigest()[:8], 16)
        return self.predict_wave(y, seed)
