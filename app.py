from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image

from src.model import predict_abnormality
from src.utils import count_images_in_folder, load_image_to_grayscale_array


ROOT_DIR = Path(__file__).parent
TRAIN_NORMAL_DIR = ROOT_DIR / "data" / "train" / "normal"
TRAIN_ABNORMAL_DIR = ROOT_DIR / "data" / "train" / "abnormal"


st.set_page_config(page_title="MediScan MVP", page_icon="🩺", layout="wide")

st.markdown(
    """
    <style>
    .main-card {
        border: 1px solid #e8e8e8;
        border-radius: 12px;
        padding: 16px;
        background: #ffffff;
    }
    .metric-box {
        padding: 10px;
        border-radius: 10px;
        background: #f5f7fb;
        text-align: center;
    }
    .small-muted {
        color: #666;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Medical Image Analysis MVP")
st.caption("Beginner-friendly demo for X-ray/MRI abnormality screening")

col_left, col_right = st.columns([2, 1])

with col_left:
    st.markdown('<div class="main-card">', unsafe_allow_html=True)
    st.subheader("1) Choose Input")

    modality = st.selectbox("Scan Type", ["X-ray", "MRI"])
    uploaded_file = st.file_uploader("Upload medical image", type=["png", "jpg", "jpeg"])

    active_image = None
    image_name = None

    if uploaded_file is not None:
        active_image = Image.open(uploaded_file)
        image_name = uploaded_file.name

    if active_image is not None:
        st.image(active_image, caption=f"Selected image: {image_name}", use_container_width=True)

        if st.button("Run Detection", type="primary"):
            gray_array = load_image_to_grayscale_array(active_image, size=256)
            result = predict_abnormality(gray_array, modality=modality)

            st.session_state["last_result"] = result
            st.session_state["last_image_name"] = image_name
    else:
        st.info("Upload an image to continue.")

    st.markdown("</div>", unsafe_allow_html=True)

with col_right:
    st.markdown('<div class="main-card">', unsafe_allow_html=True)
    st.subheader("2) Prediction Output")

    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        image_name = st.session_state.get("last_image_name", "unknown")

        st.success(f"Scan Status: {result.label}")
        st.markdown(f"### Predicted Disease: **{result.disease_prediction}**")
        st.markdown(f"**Image:** `{image_name}`")

        m1, m2 = st.columns(2)
        with m1:
            st.markdown('<div class="metric-box">', unsafe_allow_html=True)
            st.metric("Confidence", f"{result.confidence * 100:.1f}%")
            st.markdown("</div>", unsafe_allow_html=True)
        with m2:
            st.markdown('<div class="metric-box">', unsafe_allow_html=True)
            st.metric("Anomaly Score", f"{result.anomaly_score * 100:.1f}%")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("### Feature Signals")
        st.write(
            {
                "mean_intensity": round(result.details["mean_intensity"], 4),
                "std_intensity": round(result.details["std_intensity"], 4),
                "edge_energy": round(result.details["edge_energy"], 4),
                "bright_ratio": round(result.details["bright_ratio"], 4),
                "modality": result.details["modality"],
            }
        )
    else:
        st.warning("No prediction yet. Run detection first.")

    st.markdown(
        '<p class="small-muted">This MVP uses a simple heuristic model for demonstration only.</p>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("---")
st.subheader("Training Dataset Status")
n_col1, n_col2 = st.columns(2)
with n_col1:
    st.metric("Normal Images", count_images_in_folder(TRAIN_NORMAL_DIR))
with n_col2:
    st.metric("Abnormal Images", count_images_in_folder(TRAIN_ABNORMAL_DIR))

st.caption("Put your dataset images inside `data/train/normal` and `data/train/abnormal`.")
st.caption("Disclaimer: This is not a diagnostic device and must not be used for clinical decisions.")
