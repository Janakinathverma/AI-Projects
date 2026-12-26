from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.preprocess import FEATURE_COLUMNS

MODEL_PATH = Path("models/crop_knn_pipeline.joblib")

st.set_page_config(
    page_title="Smart Crop Recommendation (k-NN)",
    page_icon="🌱",
    layout="centered",
)

st.title("🌱 Smart Crop Recommendation System")
st.write(
    "Apni soil ke nutrients (N, P, K, pH) aur weather conditions enter karein—"
    "trained **k-NN Classifier** sabse suitable crop aur confidence score predict karega."
)


@st.cache_resource
def load_model(path: Path):
    return joblib.load(path)


if not MODEL_PATH.exists():
    st.error(
        f"Trained model nahi mila: `{MODEL_PATH}`.\n\n"
        "Pehle terminal mein `python main.py` (ya `python -m src.train`) run karein."
    )
    st.stop()

model = load_model(MODEL_PATH)

st.subheader("Soil & Weather Parameters")

col1, col2 = st.columns(2)
with col1:
    n = st.number_input("Nitrogen (N)", min_value=0.0, max_value=200.0, value=90.0, step=1.0)
    p = st.number_input("Phosphorous (P)", min_value=0.0, max_value=200.0, value=42.0, step=1.0)
    k = st.number_input("Potassium (K)", min_value=0.0, max_value=250.0, value=43.0, step=1.0)
    ph = st.slider("Soil pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1)

with col2:
    temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=21.0, step=0.5)
    humidity = st.slider("Humidity (%)", min_value=0.0, max_value=100.0, value=82.0, step=0.5)
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=202.0, step=1.0)

if st.button("Predict Suitable Crop", type="primary", use_container_width=True):
    input_df = pd.DataFrame(
        [[n, p, k, temperature, humidity, ph, rainfall]],
        columns=FEATURE_COLUMNS,
    )

    prediction = model.predict(input_df)[0]
    st.success(f"### Recommended Crop: **{prediction.title()}**")

    # Neighbor-based probability / confidence scores
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(input_df)[0]
        classes = model.classes_
        top_idx = np.argsort(probs)[::-1][:3]

        st.subheader("Top 3 Crop Matches (Neighbor Confidence)")
        for idx in top_idx:
            score = probs[idx]
            if score > 0:
                st.write(f"**{classes[idx].title()}** — `{score * 100:.1f}%`")
                st.progress(float(score))
