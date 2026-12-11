# Deploy Human vs AI Voice Detector (model V3)

Aplikasi web Streamlit: pengguna mengunggah atau merekam audio, lalu model XLS-R V3
menentukan apakah suara itu **manusia** atau **AI (TTS)**. Pipeline pembersihannya sama
persis dengan notebook dan tidak memakai label, jadi bisa langsung dipakai untuk audio baru.

## Isi paket

| File | Fungsi |
|---|---|
| `export_dari_notebook.py` | Sel yang ditempel ke notebook untuk mengekspor model V3 |
| `detector.py` | Inti deteksi: pipeline audio + XLS-R + classifier |
| `app.py` | Tampilan web Streamlit |
| `model/` | Tempat 3 file hasil ekspor (`config.json`, `classifier.joblib`, `noise_bank_small.npz`) |
| `requirements.txt` | Library Python (ganti dengan versi hasil ekspor) |
| `packages.txt` | Paket sistem: `ffmpeg` (untuk MP3 dan format audio lain) |
| `.streamlit/config.toml` | Batas unggah 25 MB dan warna tema |

## Langkah 1 · Ekspor model dari Colab (±2 menit, tanpa melatih ulang)

1. Buka `HUMAN_VS_AI_final.ipynb` di Colab dan jalankan sampai **Bagian 5.4**.
   Semua hasil sudah di-cache di Drive, jadi tidak ada pelatihan ulang.
2. Tambahkan sel baru di paling bawah, tempel isi `export_dari_notebook.py`, lalu jalankan.
3. Unduh `deploy_model.zip` dari folder `results_v3` di Google Drive.
4. Catat versi **Python** yang dicetak sel tersebut.

Isi zip:
- `config.json`: layer (15, 9, 11), ambang, dan semua pengaturan pipeline
- `classifier.joblib`: StandardScaler + LogisticRegression V3
- `noise_bank_small.npz`: 300 potongan derau ruangan (maksimal ±10 MB)
- `requirements.txt`: versi library yang sama dengan Colab

## Langkah 2 · Susun folder

```
deploy_humanvsai/
├── app.py
├── detector.py
├── requirements.txt          <- ganti dengan yang dari zip
├── packages.txt
├── .streamlit/config.toml
└── model/
    ├── config.json
    ├── classifier.joblib
    └── noise_bank_small.npz
```

## Langkah 3 · Uji di laptop (opsional, disarankan)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Saat pertama dijalankan, XLS-R (±1,2 GB) diunduh otomatis dari Hugging Face. Uji dengan
beberapa klip data uji (pembicara Junjun dan voice id-ID-Gadis). Hasilnya harus sama dengan notebook.

## Langkah 4 · Deploy ke Streamlit Community Cloud (gratis)

1. Pastikan 3 file model sudah ada di `app/model/`, lalu upload (commit) ke repository GitHub.
2. Buka https://share.streamlit.io dan login dengan GitHub.
3. Klik **Create app**, lalu pilih repository, branch `main`, dan **Main file path** `app/app.py` (di repo ini aplikasi ada di folder `app/`).
4. Buka **Advanced settings** dan pilih versi Python yang sama dengan Colab.
5. Klik **Deploy**. Build pertama memakan beberapa menit (instal torch dan unduh XLS-R).

Link aplikasi berbentuk `https://<nama-app>.streamlit.app`.

## Kenapa Streamlit Community Cloud?

- Batas memorinya 2,7 GB. XLS-R muat karena `detector.py` hanya menyimpan 16 dari 24 layer
  transformer (V3 hanya memakai layer 9, 11, 15). Pemangkasan ini sudah diuji dan nilai layer
  tersebut identik dengan model penuh.
- Sejak Juli 2026, akun gratis Hugging Face Spaces tidak bisa lagi membuat Space Gradio/Docker
  di CPU gratis (butuh PRO).
- Aplikasi tidur setelah 12 jam tanpa pengunjung. Buka link-nya sebelum presentasi agar sudah aktif.

## Cara kerja satu prediksi

1. Audio dibaca lewat ffmpeg, lalu di-resample ke 16 kHz mono dengan librosa.
2. Dicek hening digital (≥ 50 ms bernilai nol). Jika ada, bagian itu diisi derau ruangan.
3. Audio di-trim 30 dB, dinormalisasi ke −23 dBFS, dan dikompres-dekompres MP3 48 kbps.
4. Audio dipotong menjadi jendela 3 detik (maksimal 10, tersebar merata).
5. Embedding XLS-R layer 15, 9, 11 dirata-rata, lalu dimasukkan ke logistic regression.
6. Rata-rata p(AI) dari semua jendela dibandingkan dengan ambang dari `config.json`.

## Masalah yang sering muncul

| Gejala | Penyebab | Solusi |
|---|---|---|
| `This app has gone over its resource limits` | Memori habis | Pastikan `torch` versi CPU (baris `--extra-index-url` ada) dan tidak ada model lain yang dimuat |
| `InconsistentVersionWarning` atau error saat membuka `classifier.joblib` | Versi scikit-learn berbeda dengan Colab | Pakai `requirements.txt` hasil ekspor |
| `ffmpeg not found` | `packages.txt` tidak terbaca | Pastikan `packages.txt` ada di root repository |
| Prediksi pertama lama | Model sedang dimuat | Normal; prediksi berikutnya lebih cepat karena model di-cache |

## Batasan

Model hanya dilatih dengan suara AI dari Microsoft Edge TTS dan 10 pembicara manusia.
Hasil untuk mesin TTS lain atau voice cloning belum teruji. Notebook menjalankan XLS-R dalam
float16 di GPU, sedangkan aplikasi ini memakai float32 di CPU, sehingga skor bisa berbeda
sangat sedikit di digit belakang.
