from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from week2 import segment_with_yolo

st.set_page_config(page_title="Particle Size Analyzer - Week 3", layout="wide")
st.title("Real-Time CV Object & Particle Size Analyzer")

with st.sidebar:
    st.header("Input & Calibration")
    uploaded_file = st.file_uploader("Upload sample image", type=["jpg", "jpeg", "png"])
    conf_threshold = st.slider("YOLO Confidence Threshold", 0.05, 0.90, 0.25, 0.05)
    um_per_px = st.number_input(
        "Calibration (µm per pixel)", min_value=0.01, max_value=1000.0, value=1.0, step=0.1
    )

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
else:
    default_path = Path("sample_particles.jpg")
    image_bgr = cv2.imread(str(default_path)) if default_path.exists() else None

if image_bgr is None:
    st.warning("Upload an image or place sample_particles.jpg in the project folder.")
    st.stop()

segmented_bgr, stats = segment_with_yolo(image_bgr, conf_threshold=conf_threshold)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Original Image")
    st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
with col2:
    st.subheader("Segmented Output")
    st.image(cv2.cvtColor(segmented_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

if stats:
    df = pd.DataFrame(stats)
    df["eq_diameter_um"] = (df["eq_diameter_px"] * um_per_px).round(2)
    df["area_um2"] = (df["area_px"] * (um_per_px ** 2)).round(2)

    m1, m2, m3 = st.columns(3)
    m1.metric("Detected Objects", len(df))
    m2.metric("Mean Eq. Diameter (µm)", f"{df['eq_diameter_um'].mean():.2f}")
    m3.metric("Median Eq. Diameter (µm)", f"{df['eq_diameter_um'].median():.2f}")

    st.subheader("Particle Size Distribution (Equivalent Diameter)")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(df["eq_diameter_um"], bins=15, edgecolor="black")
    ax.set_xlabel("Equivalent Diameter (µm)")
    ax.set_ylabel("Count")
    st.pyplot(fig)

    st.subheader("Measurements Table")
    st.dataframe(df, use_container_width=True)
    st.download_button(
        "Download CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="particle_measurements.csv",
        mime="text/csv",
    )
else:
    st.info("No objects segmented at the current confidence threshold.")
