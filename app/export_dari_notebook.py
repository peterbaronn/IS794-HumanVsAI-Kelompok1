# =====================================================================
# SEL EKSPOR MODEL UNTUK DEPLOY
# Tempel sel ini di PALING BAWAH notebook HUMAN_VS_AI_final.ipynb,
# lalu jalankan setelah Bagian 5.4 selesai (FINAL dan THR = model V3).
# Hasil: folder deploy_model/ + deploy_model.zip di RESULTS_DIR (Google Drive).
# =====================================================================
import platform
import sklearn, transformers, torch

assert isinstance(FINAL, SSLMultiPredictor), "FINAL belum model XLS-R V3. Jalankan Bagian 5.3 dan 5.4 dulu."

EXPORT_DIR = f"{RESULTS_DIR}/deploy_model"
os.makedirs(EXPORT_DIR, exist_ok=True)

# 1) Classifier V3: StandardScaler + LogisticRegression (1.025 parameter)
joblib.dump(FINAL.clf, f"{EXPORT_DIR}/classifier.joblib")

# 2) Bank derau ruangan versi kecil: 300 potongan, maks. 1 detik, dinormalisasi ke RMS = 1.
#    Bentuk derau yang dipakai; levelnya diatur ulang oleh match_noise_floor saat inferensi.
_rng = np.random.default_rng(RANDOM_SEED)
_pick = _rng.choice(len(HUMAN_NOISE_BANK), size=min(300, len(HUMAN_NOISE_BANK)), replace=False)
_pieces = []
for i in _pick:
    p = HUMAN_NOISE_BANK[i][:SR].astype(np.float32)
    _pieces.append((p / (np.sqrt(np.mean(p ** 2)) + 1e-12)).astype(np.float16))
np.savez_compressed(f"{EXPORT_DIR}/noise_bank_small.npz",
                    cat=np.concatenate(_pieces),
                    offs=np.cumsum([0] + [len(p) for p in _pieces]),
                    floors=np.asarray(HUMAN_FLOOR_POOL, dtype=np.float32))

# 3) Konfigurasi pipeline + model (harus sama persis dengan saat latihan)
deploy_cfg = {
    "model_name": FINAL_NAME,
    "ssl_name": SSL_NAME,
    "layers": [int(l) for l in FINAL.layers],
    "threshold": float(THR),
    "sr": SR, "seg_sec": SEG_SEC,
    "trim_top_db": TRIM_TOP_DB, "target_rms_dbfs": TARGET_RMS_DBFS,
    "digital_silence_amp": DIGITAL_SILENCE_AMP, "digital_silence_sec": DIGITAL_SILENCE_SEC,
    "mp3_sr": MP3_SR, "mp3_bitrate": MP3_BITRATE,
    "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                 "numpy": np.__version__, "librosa": librosa.__version__,
                 "transformers": transformers.__version__, "torch": torch.__version__},
}
atomic_json(deploy_cfg, f"{EXPORT_DIR}/config.json")

# 4) requirements.txt dengan versi yang sama seperti Colab (scikit-learn WAJIB sama)
with open(f"{EXPORT_DIR}/requirements.txt", "w") as f:
    f.write("--extra-index-url https://download.pytorch.org/whl/cpu\n"
            f"torch=={torch.__version__.split('+')[0]}\n"
            f"transformers=={transformers.__version__}\n"
            f"scikit-learn=={sklearn.__version__}\n"
            f"numpy=={np.__version__}\n"
            f"librosa=={librosa.__version__}\n"
            "soundfile\njoblib\nimageio-ffmpeg\nstreamlit\n")

shutil.make_archive(f"{RESULTS_DIR}/deploy_model", "zip", EXPORT_DIR)
print("Model    :", FINAL_NAME)
print("Layer    :", deploy_cfg["layers"], "| ambang:", round(THR, 4))
print("Python   :", platform.python_version(), "<- pilih versi ini di Streamlit Cloud")
print("Tersimpan:", f"{RESULTS_DIR}/deploy_model.zip")
for fn in sorted(os.listdir(EXPORT_DIR)):
    print(f"  {fn:24s} {os.path.getsize(f'{EXPORT_DIR}/{fn}') / 1e6:7.2f} MB")
