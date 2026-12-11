# =====================================================================
# DEMO LANGSUNG DARI COLAB (tanpa GitHub / Streamlit)
# Tempel sel ini di PALING BAWAH notebook HUMAN_VS_AI_final.ipynb,
# jalankan setelah Run all selesai (FINAL dan THR = model V3 dari Bagian 5.3).
# Hasil: link publik https://xxxx.gradio.live yang bisa dibuka di HP/laptop mana pun.
# Link hanya hidup selama runtime Colab ini masih aktif.
# =====================================================================
!pip -q install gradio

import gradio as gr

def _potong_3_detik(y, maks=10):
    # audio pendek: wrap-pad seperti center_crop; audio panjang: maks. 10 potongan 3 detik merata
    if len(y) <= SEG_LEN:
        return center_crop(y)[None, :]
    n = min(maks, int(np.ceil(len(y) / SEG_LEN)))
    starts = np.linspace(0, len(y) - SEG_LEN, n).astype(int)
    return np.stack([y[s:s + SEG_LEN] for s in starts])

def deteksi(path):
    if path is None:
        return "Unggah atau rekam audio dulu.", ""
    y = load_audio(path)                                   # 16 kHz mono, sama seperti notebook
    if len(y) < int(0.5 * SR):
        return "Audio terlalu pendek (minimal 0,5 detik).", ""
    with open(path, "rb") as f:                            # seed dari isi file -> hasil konsisten
        seed = int(hashlib.md5(f.read()).hexdigest()[:8], 16)
    y, ada_hening, _ = process_wave(y, np.random.default_rng(seed))   # pipeline tanpa label
    X = _potong_3_detik(y)
    p = float(np.mean(FINAL.predict(X)))                   # model V3: XLS-R + logistic regression
    hasil = "SUARA AI (TTS)" if p >= THR else "SUARA MANUSIA"
    detail = (f"Peluang AI: {p:.3f}  |  ambang: {THR:.3f}\n"
              f"Hening digital terdeteksi: {'ya' if ada_hening else 'tidak'}\n"
              f"Potongan 3 detik dianalisis: {len(X)}\n"
              f"Model: {FINAL_NAME}")
    return hasil, detail

demo = gr.Interface(
    fn=deteksi,
    inputs=gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio bahasa Indonesia"),
    outputs=[gr.Textbox(label="Hasil"), gr.Textbox(label="Detail", lines=4)],
    title="Human vs AI Voice Detector",
    description=("IS794 Deep Learning · Kelompok 1. Unggah atau rekam suara (idealnya ≥ 3 detik). "
                 "Model XLS-R V3 menentukan apakah suara itu rekaman manusia atau suara TTS. "
                 "Batasan: dilatih dengan suara AI dari Microsoft Edge TTS."),
)
demo.launch(share=True, debug=False)
