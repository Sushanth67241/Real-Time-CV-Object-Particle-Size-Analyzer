from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from week2 import segment_with_yolo


def segment_with_watershed(
    image_bgr: np.ndarray,
    min_area: int = 80,
    dist_ratio: float = 0.45,
    invert_thresh: bool = False,
) -> tuple[np.ndarray, list[dict]]:
    """Segment touching particles using Otsu thresholding + Distance Transform + Watershed."""
    output = image_bgr.copy()
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh_flag = (
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        if invert_thresh
        else cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    _, binary = cv2.threshold(blurred, 0, 255, thresh_flag)

    # Clean small speckles and fill tiny holes
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    # Distance transform to locate particle centers
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(
        dist_transform, dist_ratio * dist_transform.max(), 255, 0
    )
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Marker labelling for watershed
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(output, markers)

    measurements = []
    obj_id = 0
    for marker_id in np.unique(markers):
        if marker_id <= 1:  # Skip background (1) and watershed boundary (-1)
            continue

        mask = np.zeros(gray.shape, dtype=np.uint8)
        mask[markers == marker_id] = 255

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue

        cnt = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        obj_id += 1
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)

        color = np.array(
            [(obj_id * 67) % 256, (obj_id * 131) % 256, (obj_id * 197) % 256],
            dtype=np.uint8,
        )
        colored_mask = np.zeros_like(output)
        colored_mask[mask > 0] = color
        output = cv2.addWeighted(output, 1.0, colored_mask, 0.35, 0)

        eq_diameter = np.sqrt((4.0 * area) / np.pi)
        aspect_ratio = (w / h) if h > 0 else 0.0

        measurements.append(
            {
                "object_id": obj_id,
                "class": "particle",
                "confidence": 1.0,
                "area_px": round(float(area), 1),
                "eq_diameter_px": round(float(eq_diameter), 1),
                "aspect_ratio": round(float(aspect_ratio), 2),
            }
        )

    return output, measurements


st.set_page_config(page_title="Particle Size Analyzer", layout="wide")
st.title("Real-Time CV Object & Particle Size Analyzer")

with st.sidebar:
    st.header("1. Input & Model")
    uploaded_file = st.file_uploader("Upload sample image", type=["jpg", "jpeg", "png"])
    mode = st.radio(
        "Segmentation Engine",
        ["Watershed (Particles / Beads)", "YOLOv8-seg (Everyday Objects)"],
    )

    if mode.startswith("YOLOv8"):
        conf_threshold = st.slider("YOLO Confidence Threshold", 0.05, 0.90, 0.25, 0.05)
    else:
        min_area = st.slider("Min Particle Area (px)", 20, 1000, 100, 10)
        dist_ratio = st.slider("Center Separation Ratio", 0.15, 0.80, 0.45, 0.05)
        invert_thresh = st.checkbox(
            "Dark particles on light background", value=False
        )

    st.header("2. Calibration Scale")
    cal_mode = st.radio("Calibration Method", ["Direct (µm / px)", "From Scale Bar"])
    if cal_mode == "Direct (µm / px)":
        um_per_px = st.number_input(
            "Scale (µm per pixel)", min_value=0.01, max_value=1000.0, value=1.0, step=0.1
        )
    else:
        known_um = st.number_input("Known Reference Length (µm)", min_value=1.0, value=1000.0)
        measured_px = st.number_input("Measured Reference Pixels (px)", min_value=1.0, value=100.0)
        um_per_px = known_um / measured_px
        st.caption(f"Computed scale: **{um_per_px:.3f} µm/px**")

# Load image
if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
else:
    default_path = Path("sample_particles.jpg")
    image_bgr = cv2.imread(str(default_path)) if default_path.exists() else None

if image_bgr is None:
    st.warning("Upload an image in the sidebar or place sample_particles.jpg in your folder.")
    st.stop()

# Run selected segmentation engine
if mode.startswith("YOLOv8"):
    segmented_bgr, stats = segment_with_yolo(image_bgr, conf_threshold=conf_threshold)
else:
    segmented_bgr, stats = segment_with_watershed(
        image_bgr,
        min_area=min_area,
        dist_ratio=dist_ratio,
        invert_thresh=invert_thresh,
    )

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

    d10, d50, d90 = np.percentile(df["eq_diameter_um"], [10, 50, 90])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Count", len(df))
    m2.metric("D10 (µm)", f"{d10:.1f}")
    m3.metric("D50 Median (µm)", f"{d50:.1f}")
    m4.metric("D90 (µm)", f"{d90:.1f}")

    st.subheader("Particle Size Distribution (PSD)")
    c1, c2 = st.columns(2)

    with c1:
        fig1, ax1 = plt.subplots(figsize=(5.5, 3.5))
        ax1.hist(df["eq_diameter_um"], bins=15, edgecolor="black")
        ax1.set_title("Size Frequency Histogram")
        ax1.set_xlabel("Equivalent Diameter (µm)")
        ax1.set_ylabel("Particle Count")
        st.pyplot(fig1)

    with c2:
        sorted_d = np.sort(df["eq_diameter_um"])
        cum_pct = np.arange(1, len(sorted_d) + 1) / len(sorted_d) * 100.0
        fig2, ax2 = plt.subplots(figsize=(5.5, 3.5))
        ax2.plot(sorted_d, cum_pct, linewidth=2)
        ax2.axhline(50, linestyle="--", alpha=0.6, label="D50")
        ax2.set_title("Cumulative Distribution Curve")
        ax2.set_xlabel("Equivalent Diameter (µm)")
        ax2.set_ylabel("Cumulative Passing (%)")
        ax2.grid(True, alpha=0.3)
        st.pyplot(fig2)

    st.subheader("Calibrated Measurements")
    st.dataframe(df, use_container_width=True)
    st.download_button(
        "Download Calibrated CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="calibrated_particle_measurements.csv",
        mime="text/csv",
    )
else:
    st.info("No particles/objects detected. Try adjusting the sidebar sliders or inverting the threshold.")
