"""Aplikasi Streamlit: deteksi suara manusia vs suara AI (TTS) bahasa Indonesia.

Jalankan lokal:  streamlit run app.py
"""
import os
import tempfile

import streamlit as st

from detector import Detector

st.set_page_config(page_title="Human vs AI Voice Detector", page_icon="🎙️", layout="centered")


@st.cache_resource(show_spinner="Memuat model XLS-R (pertama kali bisa beberapa menit)...")
def load_detector():
    return Detector(model_dir=os.path.join(os.path.dirname(__file__), "model"))


st.title("Human vs AI Voice Detector")
st.caption("IS794 Deep Learning · Kelompok 1 · Model XLS-R V3 (bahasa Indonesia)")
st.write(
    "Unggah atau rekam audio ucapan berbahasa Indonesia. Model akan menentukan apakah suara itu "
    "**rekaman manusia** atau **suara buatan text-to-speech (TTS)**."
)

det = load_detector()

with st.sidebar:
    st.header("Tentang model")
    st.markdown(
        f"""
- **Model:** {det.cfg.get('model_name', 'XLS-R V3')}
- **Layer XLS-R:** {', '.join(map(str, det.layers))}
- **Ambang keputusan:** {det.threshold:.3f}
- **Data uji:** 1.000/1.000 benar (model final), gema 0,5 s 0,957 (V3)

**Batasan**
- Dilatih hanya dengan suara AI dari Microsoft Edge TTS.
- Belum diuji untuk voice cloning dan mesin TTS lain.
- Suara manusia dari 10 pembicara.
"""
    )

tab_up, tab_rec = st.tabs(["Unggah file", "Rekam suara"])
audio_bytes, audio_name = None, None
with tab_up:
    up = st.file_uploader("Pilih file audio", type=["wav", "mp3", "m4a", "ogg", "flac", "webm"])
    if up is not None:
        audio_bytes, audio_name = up.getvalue(), up.name
with tab_rec:
    if hasattr(st, "audio_input"):
        rec = st.audio_input("Tekan untuk merekam, minimal 3 detik")
        if rec is not None and audio_bytes is None:
            audio_bytes, audio_name = rec.getvalue(), "rekaman.wav"
    else:
        st.info("Fitur rekam butuh Streamlit versi terbaru. Gunakan tab Unggah file.")

if audio_bytes is not None:
    st.audio(audio_bytes)
    suffix = os.path.splitext(audio_name)[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_bytes)
        path = tmp.name
    try:
        with st.spinner("Menganalisis audio..."):
            r = det.predict_file(path)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    except Exception as e:  # file rusak atau format tidak dikenal
        st.error(f"Audio tidak bisa diproses: {e}")
        st.stop()
    finally:
        os.remove(path)

    if r["label"] == "AI":
        st.error(f"### Suara AI (TTS)\nPeluang AI: **{r['p_ai']:.1%}**")
    else:
        st.success(f"### Suara manusia\nPeluang AI: **{r['p_ai']:.1%}**")

    c1, c2, c3 = st.columns(3)
    c1.metric("Peluang AI", f"{r['p_ai']:.3f}")
    c2.metric("Ambang", f"{r['threshold']:.3f}")
    c3.metric("Durasi", f"{r['duration_sec']:.1f} s")

    if len(r["window_p_ai"]) > 1:
        st.subheader("Peluang AI per potongan 3 detik")
        st.bar_chart({"detik ke-": [f"{s:.1f}" for s in r["window_starts_sec"]], "p(AI)": r["window_p_ai"]},
                     x="detik ke-", y="p(AI)")

    with st.expander("Detail teknis"):
        st.write(
            f"- Hening digital (≥ 50 ms bernilai nol) terdeteksi: **{'ya' if r['digital_silence'] else 'tidak'}**. "
            "Jika ya, bagian hening diisi derau ruangan sebelum dianalisis, sama seperti saat latihan.\n"
            f"- Jumlah potongan dianalisis: {len(r['window_p_ai'])} (dirata-rata).\n"
            "- Keputusan: AI jika peluang AI ≥ ambang."
        )
