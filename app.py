from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image


APP_DIR = Path(__file__).resolve().parent
ASSET_DIR = APP_DIR / "assets"
MODEL_DIR = APP_DIR / "models"
CLASS_NAMES = ["forest", "glacier", "mountain", "sea"]
IMAGE_SIZE = (150, 150)

MODEL_CANDIDATES = {
    "Model Terbaik (MobileNetV2)": [
        MODEL_DIR / "best_natural_landscape_model.keras",
        APP_DIR / "best_natural_landscape_model.keras",
    ],
    "Custom CNN": [
        MODEL_DIR / "custom_cnn_best.keras",
        APP_DIR / "custom_cnn_best.keras",
    ],
    "MobileNetV2": [
        MODEL_DIR / "mobilenetv2_best.keras",
        APP_DIR / "mobilenetv2_best.keras",
    ],
}

METRICS = pd.DataFrame(
    {
        "Model": ["Custom CNN", "MobileNetV2"],
        "Accuracy": [0.8283, 0.9243],
        "Precision (Macro)": [0.8353, 0.9262],
        "Recall (Macro)": [0.8353, 0.9271],
        "F1-Score (Macro)": [0.8305, 0.9266],
    }
)

CLASS_INFO = {
    "forest": {
        "emoji": "🌲",
        "title": "Forest",
        "description": "Bentang alam yang didominasi pepohonan dan vegetasi rapat.",
        "color": "#15803d",
    },
    "glacier": {
        "emoji": "🧊",
        "title": "Glacier",
        "description": "Massa es alami berukuran besar yang terbentuk dalam waktu lama.",
        "color": "#0891b2",
    },
    "mountain": {
        "emoji": "⛰️",
        "title": "Mountain",
        "description": "Bentang alam dengan elevasi tinggi, lereng, dan puncak yang menonjol.",
        "color": "#92400e",
    },
    "sea": {
        "emoji": "🌊",
        "title": "Sea",
        "description": "Perairan luas dengan karakteristik pantai, ombak, atau horizon laut.",
        "color": "#2563eb",
    },
}


st.set_page_config(
    page_title="NatureVision AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@700&display=swap');
    :root { --green:#166534; --lime:#84cc16; --ink:#10231a; --soft:#f3f8f2; }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: linear-gradient(180deg, #f8fcf7 0%, #ffffff 42%); color: var(--ink); }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #102a1d 0%, #173d29 100%); }
    [data-testid="stSidebar"] * { color: #f2faef !important; }
    [data-testid="stSidebar"] .stRadio label { padding: .35rem .25rem; }
    .hero {
        position: relative; overflow: hidden; border-radius: 26px; padding: 3.3rem 3.2rem;
        background: radial-gradient(circle at 85% 10%, rgba(163,230,53,.45), transparent 28%),
                    linear-gradient(125deg, #123d29 0%, #1d6b42 58%, #4d7c0f 100%);
        color: white; box-shadow: 0 22px 55px rgba(20,83,45,.22); margin-bottom: 1.4rem;
    }
    .hero:after { content:'◌'; position:absolute; right:4%; bottom:-55%; font-size:19rem; color:rgba(255,255,255,.06); }
    .hero-tag { display:inline-block; padding:.4rem .75rem; border:1px solid rgba(255,255,255,.35); border-radius:999px; font-size:.82rem; letter-spacing:.06em; }
    .hero h1 { font-family:'Playfair Display',serif; font-size:3.3rem; line-height:1.05; margin:.8rem 0; color:white; }
    .hero p { max-width:760px; font-size:1.05rem; color:#e8f5e5; }
    .glass-card { background:rgba(255,255,255,.88); border:1px solid #e1eee0; border-radius:20px; padding:1.2rem 1.35rem; box-shadow:0 10px 30px rgba(26,74,45,.08); }
    .result-card { border-radius:22px; padding:1.5rem; background:linear-gradient(145deg,#ecfdf3,#f7fee7); border:1px solid #bbdfbd; }
    .class-pill { display:inline-block; padding:.3rem .7rem; border-radius:999px; background:#eaf7e7; color:#166534; font-weight:700; }
    .small-muted { color:#5f7167; font-size:.9rem; }
    .section-title { font-family:'Playfair Display',serif; color:#173d29; margin-top:.2rem; }
    div[data-testid="stMetric"] { background:white; border:1px solid #e1eee0; border-radius:18px; padding:1rem; box-shadow:0 8px 24px rgba(26,74,45,.06); }
    .footer { text-align:center; color:#6b7c70; padding:2.5rem 0 1rem; font-size:.86rem; }
    .stButton>button { border-radius:12px; background:#166534; color:white; border:none; font-weight:700; }
    .stProgress > div > div > div > div { background-color:#65a30d; }
    </style>
    """,
    unsafe_allow_html=True,
)


def existing_model_paths() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for label, candidates in MODEL_CANDIDATES.items():
        for candidate in candidates:
            if candidate.exists():
                found[label] = candidate
                break
    return found


@st.cache_resource(show_spinner="Memuat model klasifikasi...")
def load_model(model_path: str):
    import tensorflow as tf

    return tf.keras.models.load_model(model_path, compile=False)


def predict_image(model, image: Image.Image) -> tuple[str, float, np.ndarray]:
    prepared = image.convert("RGB").resize(IMAGE_SIZE)
    batch = np.expand_dims(np.asarray(prepared, dtype=np.float32), axis=0)
    probabilities = np.asarray(model.predict(batch, verbose=0)[0], dtype=float)
    probabilities = probabilities / probabilities.sum()
    best_index = int(np.argmax(probabilities))
    return CLASS_NAMES[best_index], float(probabilities[best_index]), probabilities


def render_header(title: str, subtitle: str) -> None:
    st.markdown(f"<h1 class='section-title'>{title}</h1><p class='small-muted'>{subtitle}</p>", unsafe_allow_html=True)


def asset(name: str) -> Path:
    return ASSET_DIR / name


with st.sidebar:
    st.markdown("## 🌿 NatureVision AI")
    st.caption("Natural Landscape Classifier")
    st.markdown("---")
    page = st.radio(
        "Navigasi",
        ["Beranda", "Klasifikasi", "Perbandingan Model", "Evaluasi", "Metodologi"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    available_models = existing_model_paths()
    if available_models:
        st.success(f"Model siap: {len(available_models)}")
    else:
        st.warning("Model belum ditempatkan")
    st.caption("4 kelas · 11.523 gambar · 150×150 px")


if page == "Beranda":
    st.markdown(
        """
        <div class="hero">
          <span class="hero-tag">UAP MACHINE LEARNING · NATURE</span>
          <h1>Kenali lanskap alam<br/>melalui kecerdasan visual.</h1>
          <p>NatureVision AI membandingkan Custom CNN dan MobileNetV2 untuk mengklasifikasikan citra forest, glacier, mountain, dan sea.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset", "11.523", "gambar berlabel")
    c2.metric("Kategori", "4", "kelas Nature")
    c3.metric("Model terbaik", "MobileNetV2", "transfer learning")
    c4.metric("Test accuracy", "92,43%", "+9,60 poin")
    st.markdown("### Empat lanskap yang dikenali")
    cols = st.columns(4)
    for column, class_name in zip(cols, CLASS_NAMES):
        info = CLASS_INFO[class_name]
        with column:
            st.markdown(
                f"<div class='glass-card'><div style='font-size:2rem'>{info['emoji']}</div>"
                f"<h3>{info['title']}</h3><p class='small-muted'>{info['description']}</p></div>",
                unsafe_allow_html=True,
            )
    st.markdown("### Hasil utama")
    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        if asset("model_comparison.webp").exists():
            st.image(str(asset("model_comparison.webp")), use_container_width=True)
    with right:
        st.markdown(
            """
            <div class="glass-card">
            <h3>MobileNetV2 unggul</h3>
            <p>Transfer learning menghasilkan representasi visual yang lebih kuat dibandingkan CNN yang dilatih dari awal.</p>
            <ul><li>1.906 dari 2.062 gambar test diprediksi benar.</li><li>Forest menjadi kelas paling stabil.</li><li>Glacier dan mountain paling sering tertukar.</li></ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

elif page == "Klasifikasi":
    render_header("Klasifikasi Lanskap", "Unggah foto atau gunakan kamera, lalu pilih model yang tersedia.")
    available_models = existing_model_paths()
    if not available_models:
        st.error("File model belum ditemukan. Salin file .keras ke folder models, lalu jalankan ulang aplikasi.")
        st.code("models/best_natural_landscape_model.keras", language="text")
        st.stop()

    selected_model_name = st.selectbox("Model klasifikasi", list(available_models.keys()))
    upload_tab, camera_tab = st.tabs(["📁 Unggah gambar", "📷 Gunakan kamera"])
    with upload_tab:
        uploaded_file = st.file_uploader("Pilih JPG, JPEG, PNG, atau WEBP", type=["jpg", "jpeg", "png", "webp"])
    with camera_tab:
        camera_file = st.camera_input("Ambil foto lanskap")
    source = uploaded_file if uploaded_file is not None else camera_file

    if source is None:
        st.info("Masukkan satu gambar untuk memulai prediksi.")
    else:
        input_image = Image.open(source)
        with st.spinner("Menganalisis pola visual..."):
            model = load_model(str(available_models[selected_model_name]))
            predicted_class, confidence, probabilities = predict_image(model, input_image)
        left, right = st.columns([0.9, 1.1], gap="large")
        with left:
            st.image(input_image, caption="Gambar masukan", use_container_width=True)
        with right:
            info = CLASS_INFO[predicted_class]
            st.markdown(
                f"<div class='result-card'><span class='class-pill'>HASIL PREDIKSI</span>"
                f"<h1>{info['emoji']} {info['title']}</h1>"
                f"<h3>Confidence: {confidence * 100:.2f}%</h3>"
                f"<p>{info['description']}</p><p class='small-muted'>Model: {selected_model_name}</p></div>",
                unsafe_allow_html=True,
            )
            st.progress(confidence)
        probability_df = pd.DataFrame(
            {"Class": [CLASS_INFO[name]["title"] for name in CLASS_NAMES], "Probability": probabilities * 100}
        ).sort_values("Probability", ascending=True)
        fig = px.bar(
            probability_df, x="Probability", y="Class", orientation="h", text_auto=".2f",
            color="Probability", color_continuous_scale=["#dff0d8", "#65a30d", "#166534"],
        )
        fig.update_layout(height=340, coloraxis_showscale=False, xaxis_title="Confidence (%)", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)
        if confidence < 0.60:
            st.warning("Confidence rendah. Coba gunakan foto yang lebih jelas dan menampilkan lanskap utama secara dominan.")

elif page == "Perbandingan Model":
    render_header("Perbandingan Model", "Evaluasi adil menggunakan test set yang sama sebanyak 2.062 gambar.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Custom CNN")
        st.metric("Accuracy", "82,83%")
        st.caption("Dilatih dari awal menggunakan empat blok convolution.")
    with c2:
        st.markdown("#### MobileNetV2")
        st.metric("Accuracy", "92,43%", "+9,60 poin")
        st.caption("Transfer learning ImageNet dilanjutkan dengan fine-tuning.")
    display_metrics = METRICS.copy()
    for column in display_metrics.columns[1:]:
        display_metrics[column] = (display_metrics[column] * 100).map(lambda value: f"{value:.2f}%")
    st.dataframe(display_metrics, use_container_width=True, hide_index=True)
    chart_df = METRICS.melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig = px.bar(chart_df, x="Model", y="Score", color="Metric", barmode="group", text_auto=".3f")
    fig.update_layout(yaxis_range=[0, 1], height=470, legend_title="Metrik")
    st.plotly_chart(fig, use_container_width=True)
    st.success("MobileNetV2 dipilih sebagai model utama karena memperoleh Macro F1 tertinggi, yaitu sekitar 92,66%.")

elif page == "Evaluasi":
    render_header("Evaluasi Model", "Confusion matrix memperlihatkan distribusi prediksi benar dan salah pada setiap kelas.")
    tab1, tab2, tab3 = st.tabs(["MobileNetV2", "Custom CNN", "Contoh Prediksi"])
    with tab1:
        if asset("confusion_matrix_mobilenetv2.webp").exists():
            st.image(str(asset("confusion_matrix_mobilenetv2.webp")), use_container_width=True)
        st.info("Kesalahan terbesar terjadi antara glacier dan mountain karena kemiripan salju, batuan, dan kontur pegunungan.")
    with tab2:
        if asset("confusion_matrix_custom_cnn.webp").exists():
            st.image(str(asset("confusion_matrix_custom_cnn.webp")), use_container_width=True)
        st.info("Custom CNN lebih sering tertukar pada kelas glacier, mountain, dan sea dibandingkan MobileNetV2.")
    with tab3:
        if asset("prediction_samples.webp").exists():
            st.image(str(asset("prediction_samples.webp")), use_container_width=True)
        st.caption("Teks hijau menunjukkan contoh prediksi yang benar.")

elif page == "Metodologi":
    render_header("Metodologi Penelitian", "Rangkaian eksperimen dari dataset hingga implementasi aplikasi.")
    st.markdown(
        """
        1. **Dataset** — Intel Image Classification dengan kelas forest, glacier, mountain, dan sea.
        2. **Audit** — pemeriksaan struktur folder, jumlah data, format, dan gambar rusak.
        3. **Pembagian data** — `seg_train` dibagi 80% train dan 20% validation secara stratified; `seg_test` dipertahankan sebagai test independen.
        4. **Preprocessing** — gambar dikonversi ke RGB dan diubah menjadi 150×150 piksel.
        5. **Augmentasi** — horizontal flip, rotation, zoom, dan contrast pada data training.
        6. **Model pertama** — Custom CNN dengan convolution, batch normalization, pooling, dan dropout.
        7. **Model kedua** — MobileNetV2 pretrained ImageNet, dilanjutkan fine-tuning 30 layer terakhir.
        8. **Evaluasi** — accuracy, macro precision, macro recall, macro F1, serta confusion matrix.
        """
    )
    st.markdown("### Arsitektur eksperimen")
    st.code(
        "Dataset → Audit → Train/Validation/Test → Augmentasi\n"
        "        ├── Custom CNN ────────┐\n"
        "        └── MobileNetV2 ──────┤ → Evaluasi → Streamlit\n",
        language="text",
    )
    st.markdown("### Catatan interpretasi")
    st.warning("Confidence menunjukkan keyakinan relatif model, bukan jaminan bahwa prediksi selalu benar. Aplikasi hanya mengenali empat kelas yang digunakan saat training.")


st.markdown(
    "<div class='footer'>NatureVision AI · UAP Machine Learning · Natural Landscape Classification</div>",
    unsafe_allow_html=True,
)
