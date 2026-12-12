from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from week2 import segment_with_yolo


def segment_with_watershed(
    image_bgr: np.ndarray,
    min_area: int = 80,
    dist_ratio: float = 0.55,
    invert_thresh: bool = False,
) -> tuple[np.ndarray, list[dict]]:
    """Segment hollow-rimmed or touching particles under uneven lighting using Watershed."""
    output = image_bgr.copy()
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Flatten uneven microscope background illumination across the field of view
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
    if invert_thresh:
        background = cv2.morphologyEx(blurred, cv2.MORPH_CLOSE, bg_kernel)
        levelled = cv2.subtract(background, blurred)
    else:
        background = cv2.morphologyEx(blurred, cv2.MORPH_OPEN, bg_kernel)
        levelled = cv2.subtract(blurred, background)

    levelled = cv2.normalize(levelled, None, 0, 255, cv2.NORM_MINMAX)
    _, binary = cv2.threshold(levelled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Lightly close hollow bead rims without overly fusing separate neighbors
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel, iterations=2)

    # Fill interior holes inside each closed region
    filled = closed.copy()
    h, w = filled.shape
    flood = filled.copy()
    mask_ff = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, mask_ff, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    solid_mask = cv2.bitwise_or(filled, holes)

    # Clean tiny noise speckles
    open_kernel = np.ones((3, 3), np.uint8)
    fg_mask = cv2.morphologyEx(solid_mask, cv2.MORPH_OPEN, open_kernel, iterations=1)
    sure_bg = cv2.dilate(fg_mask, open_kernel, iterations=2)

    # Distance transform to find distinct bead centers & split touching particles
    dist_transform = cv2.distanceTransform(fg_mask, cv2.DIST_L2, 5)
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
        if marker_id <= 1:
            continue

        part_mask = np.zeros(gray.shape, dtype=np.uint8)
        part_mask[markers == marker_id] = 255

        # Erode slightly to remove watershed boundary overlap between touching beads
        part_mask = cv2.erode(part_mask, open_kernel, iterations=1)

        cnts, _ = cv2.findContours(
            part_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not cnts:
            continue

        cnt = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        obj_id += 1
        bx, by, bw, bh = cv2.boundingRect(cnt)
        cv2.rectangle(output, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)

        label = f"#{obj_id}"
        text_x = max(0, bx)
        text_y = by - 6 if by - 6 > 12 else min(output.shape[0] - 5, by + bh + 16)
        cv2.putText(
            output,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

        color = np.array(
            [(obj_id * 67) % 256, (obj_id * 131) % 256, (obj_id * 197) % 256],
            dtype=np.uint8,
        )
        colored_mask = np.zeros_like(output)
        colored_mask[part_mask > 0] = color
        output = cv2.addWeighted(output, 1.0, colored_mask, 0.35, 0)

        M = cv2.moments(cnt)
        cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else (bx + bw // 2)
        cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else (by + bh // 2)

        eq_diameter = np.sqrt((4.0 * area) / np.pi)
        aspect_ratio = (bw / bh) if bh > 0 else 0.0

        measurements.append(
            {
                "object_id": obj_id,
                "class": "particle",
                "confidence": 1.0,
                "cx": cx,
                "cy": cy,
                "bbox": [bx, by, bw, bh],
                "area_px": round(float(area), 1),
                "eq_diameter_px": round(float(eq_diameter), 1),
                "aspect_ratio": round(float(aspect_ratio), 2),
            }
        )

    return output, measurements


def decode_image(file_obj) -> np.ndarray | None:
    """Decode a Streamlit UploadedFile or camera snapshot into an OpenCV BGR image."""
    if file_obj is None:
        return None
    file_bytes = np.asarray(bytearray(file_obj.read()), dtype=np.uint8)
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)


def compute_sharpness_score(image_bgr: np.ndarray) -> float:
    """Return Laplacian variance as an image sharpness score (higher = sharper)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


st.set_page_config(page_title="Particle Size Analyzer", layout="wide")
st.title("Real-Time CV Object & Particle Size Analyzer")

if "input_key" not in st.session_state:
    st.session_state.input_key = 0

with st.sidebar:
    st.header("1. Input & Model")
    input_source = st.radio("Image Source", ["Upload Image", "Live Camera"])

    uploaded_file = None
    camera_photo = None
    if input_source == "Upload Image":
        uploaded_file = st.file_uploader(
            "Upload sample image",
            type=["jpg", "jpeg", "png"],
            key=f"up_{st.session_state.input_key}",
        )
    else:
        camera_photo = st.camera_input(
            "Capture sample image",
            key=f"cam_{st.session_state.input_key}",
        )

    if st.button("Retake / Clear Image", use_container_width=True):
        st.session_state.input_key += 1
        st.rerun()

    blur_threshold = st.slider(
        "Min Clarity Score (Laplacian)",
        min_value=10.0,
        max_value=500.0,
        value=80.0,
        step=10.0,
    )

    mode = st.radio(
        "Segmentation Engine",
        ["Watershed (Particles / Beads)", "YOLOv8-seg (Everyday Objects)"],
    )

    if mode.startswith("YOLOv8"):
        conf_threshold = st.slider("YOLO Confidence Threshold", 0.05, 0.90, 0.25, 0.05)
    else:
        min_area = st.slider("Min Particle Area (px)", 20, 1000, 100, 10)
        dist_ratio = st.slider("Center Separation Ratio", 0.15, 0.80, 0.55, 0.05)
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

active_file = uploaded_file if input_source == "Upload Image" else camera_photo
image_bgr = decode_image(active_file)

if image_bgr is None:
    default_path = Path("sample_particles.jpg")
    image_bgr = cv2.imread(str(default_path)) if default_path.exists() else None

if image_bgr is None:
    st.info("Upload an image, capture a photo with Live Camera, or place sample_particles.jpg in your folder.")
    st.stop()

sharpness_score = compute_sharpness_score(image_bgr)
if sharpness_score < blur_threshold:
    st.warning(
        f"Image may not be clear (Clarity score: {sharpness_score:.1f} < {blur_threshold:.1f}). "
        "Consider clicking 'Retake / Clear Image' or focusing the camera for more accurate particle sizing."
    )
else:
    st.caption(f"Image clarity check passed — Clarity score: **{sharpness_score:.1f}**")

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

    st.subheader("Interactive Inspection: Single Particle & Manual Shape")
    insp_col1, insp_col2 = st.columns([1, 1.4])

    with insp_col1:
        selected_id = st.selectbox(
            "Select a Particle ID for Detailed Dimensions",
            options=df["object_id"].tolist(),
            format_func=lambda oid: f"Particle #{oid}",
        )
        row = df[df["object_id"] == selected_id].iloc[0]
        width_um = round(float(row["bbox"][2] * um_per_px), 2)
        height_um = round(float(row["bbox"][3] * um_per_px), 2)

        st.markdown(f"**Selected: Particle #{int(row['object_id'])}**")
        s1, s2 = st.columns(2)
        s1.metric("Eq. Diameter (µm)", f"{row['eq_diameter_um']:.2f}")
        s2.metric("Area (µm²)", f"{row['area_um2']:.2f}")
        s3, s4 = st.columns(2)
        s3.metric("BBox Size (µm)", f"{width_um} × {height_um}")
        s4.metric("Aspect Ratio", f"{row['aspect_ratio']:.2f}")

        highlight_bgr = segmented_bgr.copy()
        hx, hy, hw, hh = row["bbox"]
        cv2.rectangle(highlight_bgr, (hx, hy), (hx + hw, hy + hh), (0, 255, 255), 3)
        cv2.putText(
            highlight_bgr,
            f"SELECTED #{int(row['object_id'])}",
            (max(0, hx), max(15, hy - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        st.image(
            cv2.cvtColor(highlight_bgr, cv2.COLOR_BGR2RGB),
            caption=f"Highlighted Particle #{int(row['object_id'])}",
            use_container_width=True,
        )

    with insp_col2:
        st.markdown("### Manual Region Selector")
        st.caption(
            "Drag directly on the image to select particles inside a **Rectangle** or **Freehand Lasso**."
        )

        ctrl_col1, ctrl_col2 = st.columns([2, 1])
        with ctrl_col1:
            drag_tool = st.radio(
                "Selection Mode",
                ["Rectangle Box", "Freehand Lasso"],
                horizontal=True,
                key=f"roi_tool_{st.session_state.input_key}",
            )
        with ctrl_col2:
            st.write("")
            if st.button(
                "Clear Selection",
                use_container_width=True,
                key=f"clr_roi_{st.session_state.input_key}",
            ):
                st.session_state[f"roi_reset_{st.session_state.input_key}"] = (
                    st.session_state.get(f"roi_reset_{st.session_state.input_key}", 0) + 1
                )
                st.rerun()

        reset_nonce = st.session_state.get(f"roi_reset_{st.session_state.input_key}", 0)
        plotly_key = f"plotly_roi_{st.session_state.input_key}_{reset_nonce}"

        img_rgb = cv2.cvtColor(segmented_bgr, cv2.COLOR_BGR2RGB)
        img_h, img_w = img_rgb.shape[:2]

        fig_roi = px.imshow(img_rgb)
        fig_roi.add_trace(
            go.Scatter(
                x=df["cx"],
                y=df["cy"],
                mode="markers",
                customdata=df["object_id"],
                marker=dict(
                    size=9,
                    color="rgba(15, 23, 42, 0.25)",
                    line=dict(width=1.5, color="#38BDF8"),
                ),
                selected=dict(
                    marker=dict(
                        size=12,
                        color="rgba(250, 204, 21, 0.85)",
                        line=dict(width=2, color="#FFFFFF"),
                    )
                ),
                unselected=dict(
                    marker=dict(
                        opacity=0.35,
                    )
                ),
                hovertemplate="<b>Particle #%{customdata}</b> (%{x}, %{y})<extra></extra>",
                showlegend=False,
            )
        )

        plotly_dragmode = "select" if drag_tool == "Rectangle Box" else "lasso"
        fig_roi.update_layout(
            dragmode=plotly_dragmode,
            newselection=dict(mode="gradual"),
            margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(visible=False, range=[0, img_w], fixedrange=True),
            yaxis=dict(visible=False, range=[img_h, 0], fixedrange=True),
            height=430,
        )

        event = st.plotly_chart(
            fig_roi,
            use_container_width=True,
            on_select="rerun",
            selection_mode=("box", "lasso"),
            config={"displayModeBar": False},
            key=plotly_key,
        )

        selected_ids = []
        if event and hasattr(event, "selection") and event.selection:
            for pt in event.selection.get("points", []):
                if "customdata" in pt:
                    selected_ids.append(pt["customdata"])

        roi_df = (
            df[df["object_id"].isin(selected_ids)]
            if selected_ids
            else pd.DataFrame()
        )

        if not roi_df.empty:
            rd10, rd50, rd90 = np.percentile(roi_df["eq_diameter_um"], [10, 50, 90])
            st.success(f"Selected **{len(roi_df)}** particles in region")
            r1, r2, r3 = st.columns(3)
            r1.metric("ROI D10 (µm)", f"{rd10:.1f}")
            r2.metric("ROI D50 (µm)", f"{rd50:.1f}")
            r3.metric("ROI D90 (µm)", f"{rd90:.1f}")
            st.dataframe(
                roi_df[["object_id", "eq_diameter_um", "area_um2", "aspect_ratio"]],
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Download ROI CSV",
                data=roi_df.to_csv(index=False).encode("utf-8"),
                file_name="roi_particle_measurements.csv",
                mime="text/csv",
                use_container_width=True,
                key=f"dl_roi_{st.session_state.input_key}_{reset_nonce}",
            )
        else:
            st.info(
                "Draw a rectangle or freehand lasso over any particles above to view region stats and export CSV."
            )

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
