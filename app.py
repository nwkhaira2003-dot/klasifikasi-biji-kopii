import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="Klasifikasi Biji Kopi CNN",
    page_icon="☕",
    layout="centered",
)

CLASS_NAMES = ["arabika", "liberika", "robusta"]
IMG_SIZE = (224, 224)
BASE_DIR = Path(__file__).resolve().parent

INFO_KOPI = {
    "arabika": "Bentuk cenderung lonjong/oval dengan garis tengah (belahan) agak melengkung seperti huruf S.",
    "liberika": "Ukuran biji paling besar dan bentuknya sering tampak tidak simetris/lebih memanjang.",
    "robusta": "Ukuran lebih kecil, bentuk lebih bulat/gemuk, dengan garis tengah cenderung lurus.",
}


@st.cache_resource
def load_models_and_weights():
    m_c = tf.keras.models.load_model(BASE_DIR / "model_kopi_final_90.keras", compile=False)
    m_d = tf.keras.models.load_model(BASE_DIR / "model_kopi_super.keras", compile=False)
    m_e = tf.keras.models.load_model(BASE_DIR / "model_kopi_balanced.keras", compile=False)

    with open(BASE_DIR / "calibration_weights.json", "r", encoding="utf-8") as f:
        w_dict = json.load(f)
    weights = np.array([w_dict[cls] for cls in CLASS_NAMES], dtype=np.float32)
    return (m_c, m_d, m_e), weights


def predict_coffee(pil_img: Image.Image, models, weights):
    img = pil_img.convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)

    m_c, m_d, m_e = models
    p_c = m_c.predict(arr, verbose=0)[0]
    p_d = m_d.predict(arr, verbose=0)[0]
    p_e = m_e.predict(arr, verbose=0)[0]

    p_ens = (p_c + p_d + p_e) / 3.0
    p_cal = p_ens * weights
    p_norm = p_cal / np.sum(p_cal)

    idx = int(np.argmax(p_norm))
    return CLASS_NAMES[idx], float(p_norm[idx]), p_norm


st.title("☕ Klasifikasi Jenis Biji Kopi")
st.write(
    "Unggah foto biji kopi (**Arabika**, **Liberika**, atau **Robusta**). "
    "Sistem menggunakan **Ensemble 3 Model CNN MobileNetV2** dengan kalibrasi probabilitas "
    "(Akurasi Uji: **92,01%**, Recall tiap kelas **≥ 90%**)."
)

with st.spinner("Memuat 3 model CNN, tunggu sebentar..."):
    models, weights = load_models_and_weights()

uploaded = st.file_uploader(
    "Pilih gambar biji kopi (.jpg, .jpeg, .png)",
    type=["jpg", "jpeg", "png"],
)

if uploaded is not None:
    image = Image.open(uploaded)
    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(image, caption="Foto yang diunggah", use_container_width=True)

    with col2:
        with st.spinner("Menganalisis gambar..."):
            label, conf, probs = predict_coffee(image, models, weights)

        st.subheader("Hasil Prediksi")
        st.success(f"**{label.upper()}** ({conf * 100:.2f}% yakin)")
        st.caption(INFO_KOPI[label])

        df_prob = pd.DataFrame({
            "Jenis Kopi": [c.capitalize() for c in CLASS_NAMES],
            "Probabilitas (%)": np.round(probs * 100, 2),
        }).set_index("Jenis Kopi")
        st.bar_chart(df_prob)
        st.dataframe(df_prob, use_container_width=True)
else:
    st.info("Silakan unggah foto biji kopi untuk memulai prediksi.")

st.divider()
st.caption("Tugas Besar Pengolahan Citra • MobileNetV2 Ensemble (Arabika, Liberika, Robusta)")