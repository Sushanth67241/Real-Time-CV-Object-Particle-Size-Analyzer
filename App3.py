import json
from pathlib import Path
import tempfile
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from week2 import segment_with_yolo

st.set_page_config(
    page_title="Particle Size Analyzer",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom UI Styling ---
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        [data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 10px;
            padding: 0.7rem 0.9rem;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.82rem;
            opacity: 0.88;
        }
        .ui-banner {
            background: rgba(56, 189, 248, 0.08);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 10px;
            padding: 0.65rem 0.95rem;
            margin-bottom: 0.85rem;
            font-size: 0.9rem;
        }
        .ui-section-title {
            font-size: 1.05rem;
            font-weight: 600;
            margin-top: 0.4rem;
            margin-bottom: 0.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Real-Time CV Object & Particle Size Analyzer")
st.caption("Interactive particle segmentation, morphology & Feret analysis, PSD modeling, ROI inspection, and stream tracking.")

OBJECTIVE_PRESETS_UM_PX: dict[str, float | None] = {
    "Custom": None,
    "4x Objective": 2.500,
    "10x Objective": 1.000,
    "20x Objective": 0.500,
    "40x Objective": 0.250,
    "100x Oil Objective": 0.100,
}

# Initialize session state keys
if "input_key" not in st.session_state:
    st.session_state.input_key = 0
if "selected_ids" not in st.session_state:
    st.session_state.selected_ids = []
if "deleted_ids" not in st.session_state:
    st.session_state.deleted_ids = []
if "inspected_id" not in st.session_state:
    st.session_state.inspected_id = None
if "measured_bar_px" not in st.session_state:
    st.session_state.measured_bar_px = 100.0
if "um_per_px_val" not in st.session_state:
    st.session_state.um_per_px_val = 1.0


@st.dialog("Big Screen View", width="large")
def show_big_screen_dialog(title: str, rgb_img: np.ndarray, caption: str = "") -> None:
    st.subheader(title)
    st.image(rgb_img, caption=caption, use_container_width=True)


@st.cache_data(show_spinner=False)
def compute_clarity_cached(img_bytes: bytes) -> float:
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    bgr_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr_img is None:
        return 0.0
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def generate_synthetic_beads(mode: str = "Uniform Beads", seed: int = 42) -> np.ndarray:
    """Generate a synthetic microscope-style bead field with bright refracted cores and dark rims."""
    rng = np.random.default_rng(seed)
    h, w = 540, 720
    canvas = np.full((h, w), 205, dtype=np.uint8)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 12.0 * np.exp(-((xx - w * 0.5) ** 2 + (yy - h * 0.5) ** 2) / (2 * (w * 0.45) ** 2))
    canvas = np.clip(canvas.astype(np.float32) + grad - 6.0, 0, 255).astype(np.uint8)

    count = 45 if mode == "Uniform Beads" else 55
    placed: list[tuple[int, int, int]] = []

    for _ in range(count * 5):
        if len(placed) >= count:
            break
        if mode == "Uniform Beads":
            r = int(rng.integers(14, 18))
        else:
            r = int(rng.choice([9, 14, 19, 25, 32], p=[0.20, 0.35, 0.25, 0.14, 0.06]))

        cx = int(rng.integers(r + 25, w - r - 25))
        cy = int(rng.integers(r + 25, h - r - 25))

        min_sep = int(r * 1.85) if mode == "Uniform Beads" else int(r * 1.45)
        if any((cx - px) ** 2 + (cy - py) ** 2 < (min_sep + pr * 0.6) ** 2 for px, py, pr in placed):
            continue

        placed.append((cx, cy, r))
        cv2.circle(canvas, (cx, cy), r, 75, thickness=-1)
        cv2.circle(canvas, (cx, cy), max(4, int(r * 0.72)), 155, thickness=-1)
        cv2.circle(canvas, (cx, cy), max(2, int(r * 0.42)), 245, thickness=-1)

    cv2.line(canvas, (w - 140, h - 32), (w - 40, h - 32), 35, thickness=4)
    cv2.line(canvas, (w - 140, h - 39), (w - 140, h - 25), 35, thickness=2)
    cv2.line(canvas, (w - 40, h - 39), (w - 40, h - 25), 35, thickness=2)

    noisy = np.clip(canvas.astype(np.float32) + rng.normal(0, 3.5, size=(h, w)), 0, 255).astype(np.uint8)
    return cv2.cvtColor(noisy, cv2.COLOR_GRAY2BGR)


def classify_particle_shape(circularity: float, aspect_ratio: float) -> str:
    if circularity >= 0.75 and 0.75 <= aspect_ratio <= 1.35:
        return "Spherical"
    if aspect_ratio > 1.75 or aspect_ratio < 0.57:
        return "Elongated"
    if circularity >= 0.55:
        return "Oval"
    return "Irregular / Cluster"


def detect_scale_bar_px(bgr_img: np.ndarray) -> float | None:
    """Detect a horizontal scale bar near the bottom region using morphological horizontal filtering."""
    h, w = bgr_img.shape[:2]
    roi = bgr_img[int(h * 0.65) : h, 0:w]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    dark_bars = cv2.morphologyEx(255 - gray, cv2.MORPH_OPEN, horiz_kernel)
    bright_bars = cv2.morphologyEx(gray, cv2.MORPH_OPEN, horiz_kernel)
    cand = cv2.bitwise_or(dark_bars, bright_bars)

    _, bw = cv2.threshold(cand, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_w = 0.0
    for cnt in contours:
        _, _, cw, ch = cv2.boundingRect(cnt)
        if cw >= 35 and ch <= max(18, int(h * 0.04)) and cw < w * 0.6:
            if cw > best_w:
                best_w = float(cw)

    return round(best_w, 1) if best_w >= 35.0 else None


@st.cache_data(show_spinner=False)
def run_watershed_cached(
    img_bytes: bytes,
    min_area_px: int,
    dist_ratio: float,
    dark_on_light: bool,
    ring_sensitivity: int,
    exclude_border: bool,
) -> tuple[bytes, list[dict], dict[str, bytes]]:
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    bgr_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    kernel_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
    if dark_on_light:
        bg = cv2.morphologyEx(blur, cv2.MORPH_CLOSE, kernel_bg)
    else:
        bg = cv2.morphologyEx(blur, cv2.MORPH_OPEN, kernel_bg)

    dark_rim = cv2.subtract(bg, blur)
    bright_core = cv2.subtract(blur, bg)

    _, mask_rim = cv2.threshold(dark_rim, ring_sensitivity, 255, cv2.THRESH_BINARY)
    _, mask_core = cv2.threshold(bright_core, ring_sensitivity, 255, cv2.THRESH_BINARY)
    combined = cv2.bitwise_or(mask_rim, mask_core)

    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close, iterations=1)

    h, w = closed.shape
    padded = cv2.copyMakeBorder(closed, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood_mask_pad = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(padded, flood_mask_pad, (0, 0), 255)
    filled_no_border = padded[1 : h + 1, 1 : w + 1]
    holes = cv2.bitwise_not(filled_no_border)
    binary = cv2.bitwise_or(closed, holes)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=1)

    num_labels, labels, stats_cc, centroids_cc = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    markers = np.zeros_like(labels, dtype=np.int32)
    next_marker_id = 1

    for comp_id in range(1, num_labels):
        comp_area = stats_cc[comp_id, cv2.CC_STAT_AREA]
        if comp_area < min_area_px:
            continue
        comp_mask = labels == comp_id
        comp_dist = np.where(comp_mask, dist, 0.0)
        max_d = float(comp_dist.max())
        if max_d <= 0:
            continue
        peaks = (comp_dist >= dist_ratio * max_d).astype(np.uint8)
        n_peaks, peak_labels = cv2.connectedComponents(peaks)
        if n_peaks > 1:
            for p_id in range(1, n_peaks):
                markers[peak_labels == p_id] = next_marker_id
                next_marker_id += 1
        else:
            markers[comp_mask] = next_marker_id
            next_marker_id += 1

    ws_markers = markers + 1
    ws_markers[binary == 0] = 1
    ws_markers = cv2.watershed(bgr_img.copy(), ws_markers)

    output = bgr_img.copy()
    measurements: list[dict] = []
    obj_id = 1

    rng = np.random.default_rng(42)
    unique_regions = [m for m in np.unique(ws_markers) if m > 1]

    for m_id in unique_regions:
        region_mask = (ws_markers == m_id).astype(np.uint8)
        area_px = int(np.sum(region_mask > 0))
        if area_px < min_area_px:
            continue

        contours, _ = cv2.findContours(
            region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(cnt)

        touches_border = (x <= 1) or (y <= 1) or ((x + bw) >= (w - 1)) or ((y + bh) >= (h - 1))
        if exclude_border and touches_border:
            continue

        (_, _), (rect_w, rect_h), _ = cv2.minAreaRect(cnt)
        min_feret_px = float(min(rect_w, rect_h))
        max_feret_px = float(max(rect_w, rect_h))

        perimeter_px = float(cv2.arcLength(cnt, True))
        circularity = float((4.0 * np.pi * area_px) / (perimeter_px ** 2)) if perimeter_px > 0 else 0.0
        circularity = min(1.0, max(0.0, circularity))

        m_moments = cv2.moments(region_mask)
        if m_moments["m00"] > 0:
            cx = float(m_moments["m10"] / m_moments["m00"])
            cy = float(m_moments["m01"] / m_moments["m00"])
        else:
            cx, cy = float(centroids_cc[0][0]), float(centroids_cc[0][1])

        eq_diameter_px = float(np.sqrt((4.0 * area_px) / np.pi))
        aspect_ratio = float(bw / bh) if bh > 0 else 0.0
        shape_class = classify_particle_shape(circularity, aspect_ratio)

        color = tuple(int(c) for c in rng.integers(60, 240, size=3))
        colored_mask = np.zeros_like(output)
        colored_mask[region_mask > 0] = color
        output = cv2.addWeighted(output, 1.0, colored_mask, 0.25, 0)

        cv2.drawContours(output, [cnt], -1, (0, 220, 255), 1)
        cv2.rectangle(output, (x, y), (x + bw, y + bh), (0, 255, 120), 1)
        label_pos = (max(0, x), max(12, y - 4))
        cv2.putText(
            output,
            f"#{obj_id}",
            label_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        measurements.append(
            {
                "object_id": obj_id,
                "class": "particle",
                "shape_class": shape_class,
                "circularity": round(circularity, 2),
                "confidence": 1.0,
                "area_px": area_px,
                "eq_diameter_px": round(eq_diameter_px, 2),
                "min_feret_px": round(min_feret_px, 2),
                "max_feret_px": round(max_feret_px, 2),
                "bbox_w_px": int(bw),
                "bbox_h_px": int(bh),
                "aspect_ratio": round(aspect_ratio, 2),
                "cx": round(cx, 1),
                "cy": round(cy, 1),
            }
        )
        obj_id += 1

    dist_norm = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    dist_heatmap = cv2.applyColorMap(dist_norm, cv2.COLORMAP_JET)

    debug_rgb = {
        "dark_rim": cv2.cvtColor(dark_rim, cv2.COLOR_GRAY2RGB),
        "bright_core": cv2.cvtColor(bright_core, cv2.COLOR_GRAY2RGB),
        "binary_mask": cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB),
        "distance_heatmap": cv2.cvtColor(dist_heatmap, cv2.COLOR_BGR2RGB),
    }

    _, out_png = cv2.imencode(".png", output)
    return out_png.tobytes(), measurements, debug_rgb


@st.cache_data(show_spinner=False)
def run_yolo_cached(
    img_bytes: bytes,
    conf_threshold: float,
    weights_bytes: bytes | None,
    weights_suffix: str,
    exclude_border: bool,
) -> tuple[bytes, list[dict]]:
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    bgr_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    h, w = bgr_img.shape[:2]

    custom_path: str | None = None
    tmp_file = None
    if weights_bytes:
        tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=weights_suffix or ".pt")
        tmp_file.write(weights_bytes)
        tmp_file.flush()
        tmp_file.close()
        custom_path = tmp_file.name

    try:
        if custom_path:
            from ultralytics import YOLO

            model = YOLO(custom_path)
            results = model.predict(bgr_img, conf=conf_threshold, verbose=False)
            out_img = bgr_img.copy()
            stats: list[dict] = []
            oid = 1
            for res in results:
                if res.masks is not None and res.masks.data is not None:
                    masks = res.masks.data.cpu().numpy()
                    confs = res.boxes.conf.cpu().numpy() if res.boxes is not None else []
                    cls_ids = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None else []
                    names = res.names or {}
                    for idx, m_arr in enumerate(masks):
                        m_resized = cv2.resize((m_arr > 0.5).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                        area_px = int(np.sum(m_resized > 0))
                        if area_px < 10:
                            continue
                        cnts, _ = cv2.findContours(m_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if not cnts:
                            continue
                        cnt = max(cnts, key=cv2.contourArea)
                        x, y, bw, bh = cv2.boundingRect(cnt)
                        if exclude_border and ((x <= 1) or (y <= 1) or ((x + bw) >= (w - 1)) or ((y + bh) >= (h - 1))):
                            continue
                        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
                        perim = float(cv2.arcLength(cnt, True))
                        circ = min(1.0, max(0.0, float((4.0 * np.pi * area_px) / (perim ** 2)))) if perim > 0 else 0.0
                        eq_d = float(np.sqrt((4.0 * area_px) / np.pi))
                        ar = float(bw / bh) if bh > 0 else 0.0
                        cx = float(x + bw / 2.0)
                        cy = float(y + bh / 2.0)
                        label = names.get(int(cls_ids[idx]), "object") if idx < len(cls_ids) else "object"
                        conf_v = float(confs[idx]) if idx < len(confs) else conf_threshold

                        overlay = np.zeros_like(out_img)
                        overlay[m_resized > 0] = (0, 200, 120)
                        out_img = cv2.addWeighted(out_img, 1.0, overlay, 0.30, 0)
                        cv2.rectangle(out_img, (x, y), (x + bw, y + bh), (0, 255, 120), 1)
                        cv2.putText(out_img, f"#{oid} {label}", (max(0, x), max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

                        stats.append(
                            {
                                "object_id": oid,
                                "class": label,
                                "shape_class": classify_particle_shape(circ, ar),
                                "circularity": round(circ, 2),
                                "confidence": round(conf_v, 2),
                                "area_px": area_px,
                                "eq_diameter_px": round(eq_d, 2),
                                "min_feret_px": round(float(min(rw, rh)), 2),
                                "max_feret_px": round(float(max(rw, rh)), 2),
                                "bbox_w_px": int(bw),
                                "bbox_h_px": int(bh),
                                "aspect_ratio": round(ar, 2),
                                "cx": round(cx, 1),
                                "cy": round(cy, 1),
                            }
                        )
                        oid += 1
            _, png_b = cv2.imencode(".png", out_img)
            return png_b.tobytes(), stats
        else:
            out_img, stats = segment_with_yolo(bgr_img, conf_threshold=conf_threshold)
            filtered_stats: list[dict] = []
            for row in stats:
                x = int(row.get("cx", 0) - row.get("bbox_w_px", 0) / 2)
                y = int(row.get("cy", 0) - row.get("bbox_h_px", 0) / 2)
                bw = int(row.get("bbox_w_px", 0))
                bh = int(row.get("bbox_h_px", 0))
                if exclude_border and ((x <= 1) or (y <= 1) or ((x + bw) >= (w - 1)) or ((y + bh) >= (h - 1))):
                    continue
                ar = float(row.get("aspect_ratio", 1.0))
                eq_d = float(row.get("eq_diameter_px", 10.0))
                row_copy = dict(row)
                row_copy.setdefault("shape_class", classify_particle_shape(0.75, ar))
                row_copy.setdefault("circularity", 0.75)
                row_copy.setdefault("min_feret_px", round(min(bw, bh) if (bw and bh) else eq_d, 2))
                row_copy.setdefault("max_feret_px", round(max(bw, bh) if (bw and bh) else eq_d, 2))
                filtered_stats.append(row_copy)
            for i, item in enumerate(filtered_stats, start=1):
                item["object_id"] = i
            _, png_b = cv2.imencode(".png", out_img)
            return png_b.tobytes(), filtered_stats
    finally:
        if tmp_file and Path(tmp_file.name).exists():
            Path(tmp_file.name).unlink(missing_ok=True)


def render_annotated_particle_crop(
    segmented_bgr: np.ndarray,
    particle_row: pd.Series,
    pad_scale: float = 2.0,
) -> np.ndarray:
    """Crop around a single particle and draw detailed dimension callouts on the image."""
    h_img, w_img = segmented_bgr.shape[:2]
    oid = int(particle_row["object_id"])
    cx = int(round(float(particle_row.get("cx", w_img / 2))))
    cy = int(round(float(particle_row.get("cy", h_img / 2))))

    bw_px = float(particle_row.get("bbox_w_px", particle_row.get("eq_diameter_px", 30)))
    bh_px = float(particle_row.get("bbox_h_px", particle_row.get("eq_diameter_px", 30)))

    half_w = max(36, int(round((bw_px * pad_scale) / 2.0)))
    half_h = max(36, int(round((bh_px * pad_scale) / 2.0)))

    x1 = max(0, cx - half_w)
    y1 = max(0, cy - half_h)
    x2 = min(w_img, cx + half_w)
    y2 = min(h_img, cy + half_h)

    crop = segmented_bgr[y1:y2, x1:x2].copy()
    if crop.size == 0:
        crop = segmented_bgr.copy()

    target_min_side = 320
    ch, cw = crop.shape[:2]
    scale_up = max(1.0, target_min_side / max(1, min(ch, cw)))
    if scale_up > 1.0:
        crop = cv2.resize(
            crop,
            (int(round(cw * scale_up)), int(round(ch * scale_up))),
            interpolation=cv2.INTER_CUBIC,
        )

    up_h, up_w = crop.shape[:2]
    box_w_up = max(16, int(round(bw_px * scale_up)))
    box_h_up = max(16, int(round(bh_px * scale_up)))
    bx1 = max(8, (up_w - box_w_up) // 2)
    by1 = max(24, (up_h - box_h_up) // 2)
    bx2 = min(up_w - 8, bx1 + box_w_up)
    by2 = min(up_h - 24, by1 + box_h_up)

    cv2.rectangle(crop, (bx1, by1), (bx2, by2), (0, 245, 255), 2)

    w_line_y = min(up_h - 10, by2 + 10)
    cv2.line(crop, (bx1, w_line_y), (bx2, w_line_y), (255, 230, 0), 1)
    cv2.line(crop, (bx1, w_line_y - 4), (bx1, w_line_y + 4), (255, 230, 0), 1)
    cv2.line(crop, (bx2, w_line_y - 4), (bx2, w_line_y + 4), (255, 230, 0), 1)

    h_line_x = min(up_w - 10, bx2 + 10)
    cv2.line(crop, (h_line_x, by1), (h_line_x, by2), (255, 230, 0), 1)
    cv2.line(crop, (h_line_x - 4, by1), (h_line_x + 4, by1), (255, 230, 0), 1)
    cv2.line(crop, (h_line_x - 4, by2), (h_line_x + 4, by2), (255, 230, 0), 1)

    d_um = float(particle_row.get("eq_diameter_um", 0.0))
    a_um2 = float(particle_row.get("area_um2", 0.0))
    f_min = float(particle_row.get("min_feret_um", d_um))
    f_max = float(particle_row.get("max_feret_um", d_um))
    ar = float(particle_row.get("aspect_ratio", 0.0))
    shp = str(particle_row.get("shape_class", "Particle"))

    lines = [
        f"#{oid} ({shp})",
        f"Eq. Dia: {d_um:.2f} um",
        f"Feret: {f_min:.1f} - {f_max:.1f} um",
        f"Area: {a_um2:.2f} um^2",
        f"AR: {ar:.2f}",
    ]

    banner_h = 16 * len(lines) + 8
    banner_w = min(up_w - 8, 225)
    overlay = crop.copy()
    cv2.rectangle(overlay, (4, 4), (4 + banner_w, 4 + banner_h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.78, crop, 0.22, 0, crop)

    for idx, text in enumerate(lines):
        ty = 18 + idx * 16
        txt_color = (0, 245, 255) if idx == 0 else (248, 250, 252)
        cv2.putText(
            crop,
            text,
            (9, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            txt_color,
            1,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def weighted_percentile(values: np.ndarray, weights: np.ndarray, percentiles: list[float]) -> list[float]:
    if len(values) == 0:
        return [0.0 for _ in percentiles]
    w_sum = float(np.sum(weights))
    if w_sum <= 0:
        return [float(v) for v in np.percentile(values, percentiles)]
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cdf = (np.cumsum(w_sorted) - 0.5 * w_sorted) / w_sum * 100.0
    return [float(np.interp(p, cdf, v_sorted)) for p in percentiles]


def build_summary_report(
    source_label: str,
    clarity: float,
    min_clarity_thr: float,
    engine: str,
    scale_um_px: float,
    d_min_filter: float,
    d_max_filter: float,
    filtered_df: pd.DataFrame,
    total_detected_before_filter: int,
) -> tuple[str, str]:
    d10_v, d50_v, d90_v = np.percentile(filtered_df["eq_diameter_um"], [10, 50, 90])
    span_v = ((d90_v - d10_v) / d50_v) if d50_v > 0 else 0.0
    vols = filtered_df["eq_diameter_um"].to_numpy() ** 3
    vd10, vd50, vd90 = weighted_percentile(filtered_df["eq_diameter_um"].to_numpy(), vols, [10, 50, 90])
    d43_v = float(np.sum((filtered_df["eq_diameter_um"].to_numpy() ** 4)) / np.sum(vols)) if np.sum(vols) > 0 else 0.0

    shape_counts = (
        filtered_df["shape_class"].value_counts().to_dict()
        if "shape_class" in filtered_df.columns
        else {}
    )

    payload = {
        "source": source_label,
        "clarity_score": round(float(clarity), 2),
        "min_clarity_threshold": float(min_clarity_thr),
        "segmentation_engine": engine,
        "scale_um_per_px": round(float(scale_um_px), 5),
        "diameter_filter_um": {"min": float(d_min_filter), "max": float(d_max_filter)},
        "particles_detected_raw": int(total_detected_before_filter),
        "particles_included_after_filter": int(len(filtered_df)),
        "number_psd_um": {
            "D10": round(float(d10_v), 2),
            "D50_median": round(float(d50_v), 2),
            "D90": round(float(d90_v), 2),
            "span": round(float(span_v), 3),
        },
        "volume_psd_um": {
            "V_D10": round(float(vd10), 2),
            "V_D50": round(float(vd50), 2),
            "V_D90": round(float(vd90), 2),
            "D_4_3": round(float(d43_v), 2),
        },
        "shape_distribution": shape_counts,
    }

    md_lines = [
        "# Particle Size Analysis Summary Report",
        f"- **Source:** {source_label}",
        f"- **Image Clarity Score:** {clarity:.2f} (Threshold: {min_clarity_thr:.1f})",
        f"- **Segmentation Engine:** {engine}",
        f"- **Calibration Scale:** {scale_um_px:.4f} µm/px",
        f"- **Diameter Filter:** {d_min_filter:.2f} µm – {d_max_filter:.2f} µm ({len(filtered_df)} / {total_detected_before_filter} particles included)",
        "",
        "## Number-Weighted PSD",
        f"- **D10:** {d10_v:.2f} µm | **D50:** {d50_v:.2f} µm | **D90:** {d90_v:.2f} µm | **Span:** {span_v:.3f}",
        "",
        "## Volume-Weighted PSD",
        f"- **Vol D10:** {vd10:.2f} µm | **Vol D50:** {vd50:.2f} µm | **Vol D90:** {vd90:.2f} µm | **D[4,3]:** {d43_v:.2f} µm",
        "",
        "## Shape Breakdown",
    ]
    for k, v in shape_counts.items():
        md_lines.append(f"- **{k}:** {v}")

    return json.dumps(payload, indent=2), "\n".join(md_lines)


def track_video_stream(
    video_bytes: bytes,
    suffix: str,
    frame_stride: int,
    fps_override: float,
    seg_engine: str,
    min_area_px: int,
    dist_ratio: float,
    dark_on_light: bool,
    ring_sensitivity: int,
    conf_threshold: float,
    weights_bytes: bytes | None,
    weights_suffix: str,
    exclude_border: bool,
    um_per_px: float,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray | None]:
    """Process video frames at `frame_stride` intervals and compute centroid/IoU tracks & velocities."""
    tmp_vid = tempfile.NamedTemporaryFile(delete=False, suffix=suffix or ".mp4")
    tmp_vid.write(video_bytes)
    tmp_vid.flush()
    tmp_vid.close()

    cap = cv2.VideoCapture(tmp_vid.name)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 1e-3:
        fps = fps_override

    frame_idx = 0
    sampled_idx = 0
    next_track_id = 1
    active_tracks: dict[int, dict] = {}
    all_track_rows: list[dict] = []
    frame_metrics: list[dict] = []
    last_annotated_rgb: np.ndarray | None = None

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            if frame_idx % frame_stride != 0:
                frame_idx += 1
                continue

            _, f_png = cv2.imencode(".png", frame_bgr)
            f_bytes = f_png.tobytes()

            if seg_engine.startswith("Watershed"):
                seg_png, f_stats, _ = run_watershed_cached(
                    f_bytes, min_area_px, dist_ratio, dark_on_light, ring_sensitivity, exclude_border
                )
            else:
                seg_png, f_stats = run_yolo_cached(
                    f_bytes, conf_threshold, weights_bytes, weights_suffix, exclude_border
                )

            t_sec = frame_idx / fps
            dt_sec = frame_stride / fps
            max_match_dist_px = max(35.0, 2.5 * float(np.median([s["eq_diameter_px"] for s in f_stats])) if f_stats else 45.0)

            matched_track_ids: set[int] = set()
            diams_um: list[float] = []

            for det in f_stats:
                cx = float(det["cx"])
                cy = float(det["cy"])
                d_um = float(det["eq_diameter_px"]) * um_per_px
                diams_um.append(d_um)

                best_tid = None
                best_dist = max_match_dist_px
                for tid, tr in active_tracks.items():
                    if tid in matched_track_ids:
                        continue
                    dist_px = float(np.hypot(cx - tr["cx"], cy - tr["cy"]))
                    if dist_px <= best_dist:
                        best_dist = dist_px
                        best_tid = tid

                if best_tid is not None:
                    tr = active_tracks[best_tid]
                    speed_um_s = (best_dist * um_per_px) / max(1e-6, dt_sec)
                    tr["cx"] = cx
                    tr["cy"] = cy
                    tr["last_t"] = t_sec
                    tr["frames_seen"] += 1
                    tr["speeds"].append(speed_um_s)
                    matched_track_ids.add(best_tid)
                    tid_assigned = best_tid
                else:
                    tid_assigned = next_track_id
                    next_track_id += 1
                    active_tracks[tid_assigned] = {
                        "track_id": tid_assigned,
                        "cx": cx,
                        "cy": cy,
                        "first_t": t_sec,
                        "last_t": t_sec,
                        "frames_seen": 1,
                        "speeds": [],
                    }
                    matched_track_ids.add(tid_assigned)

                cur_tr = active_tracks[tid_assigned]
                mean_vel = float(np.mean(cur_tr["speeds"])) if cur_tr["speeds"] else 0.0
                residence_s = float(cur_tr["last_t"] - cur_tr["first_t"] + dt_sec)

                all_track_rows.append(
                    {
                        "frame": frame_idx,
                        "time_s": round(t_sec, 2),
                        "track_id": tid_assigned,
                        "eq_diameter_um": round(d_um, 2),
                        "velocity_um_s": round(mean_vel, 2),
                        "residence_time_s": round(residence_s, 2),
                        "frames_tracked": cur_tr["frames_seen"],
                        "cx": cx,
                        "cy": cy,
                    }
                )

            if diams_um:
                _, fd50, _ = np.percentile(diams_um, [10, 50, 90])
            else:
                fd50 = 0.0

            frame_metrics.append(
                {
                    "frame": frame_idx,
                    "time_s": round(t_sec, 2),
                    "particle_count": len(f_stats),
                    "D50_um": round(float(fd50), 2),
                }
            )

            seg_arr = np.frombuffer(seg_png, dtype=np.uint8)
            last_annotated_rgb = cv2.cvtColor(cv2.imdecode(seg_arr, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            sampled_idx += 1
            frame_idx += 1
    finally:
        cap.release()
        Path(tmp_vid.name).unlink(missing_ok=True)

    return pd.DataFrame(frame_metrics), pd.DataFrame(all_track_rows), last_annotated_rgb


# --- Discover Local Sample Files ---
local_samples = [
    name
    for name in ["sample_particles.jpg", "sample_particles1.jpg", "sampleimage2.jpg"]
    if Path(name).exists()
]
preset_options = local_samples + ["Synthetic: Uniform Beads", "Synthetic: Polydisperse Beads"]


# --- Sidebar: Grouped Controls ---
with st.sidebar:
    st.markdown("### 1. Input & Quality")
    input_source = st.radio(
        "Source Type",
        ["Upload Image", "Sample Preset", "Live Camera", "Video Stream (.mp4/.avi)"],
        key=f"source_radio_{st.session_state.input_key}",
    )

    uploaded_file = None
    camera_file = None
    video_file = None
    selected_preset = None
    frame_stride = 5
    fps_fallback = 30.0

    if input_source == "Upload Image":
        uploaded_file = st.file_uploader(
            "Upload sample image",
            type=["jpg", "jpeg", "png"],
            key=f"uploader_{st.session_state.input_key}",
        )
    elif input_source == "Sample Preset":
        selected_preset = st.selectbox(
            "Built-in sample",
            options=preset_options,
            key=f"preset_select_{st.session_state.input_key}",
        )
    elif input_source == "Video Stream (.mp4/.avi)":
        video_file = st.file_uploader(
            "Upload video",
            type=["mp4", "avi"],
            key=f"video_uploader_{st.session_state.input_key}",
        )
        frame_stride = st.slider("Frame Stride (every Nth)", 1, 30, 5, 1)
        fps_fallback = st.number_input("Fallback FPS", min_value=1.0, max_value=240.0, value=30.0, step=1.0)
    else:
        camera_file = st.camera_input(
            "Capture image",
            key=f"camera_{st.session_state.input_key}",
        )

    min_clarity = st.slider("Min Clarity (Laplacian)", 0.0, 500.0, 80.0, 10.0)
    exclude_border = st.checkbox("Exclude border-touching particles", value=False)

    if st.button("Reset Session & Inputs", use_container_width=True):
        st.session_state.input_key += 1
        st.session_state.selected_ids = []
        st.session_state.deleted_ids = []
        st.session_state.inspected_id = None
        st.rerun()

    st.divider()
    st.markdown("### 2. Segmentation Engine")
    seg_engine = st.radio(
        "Algorithm",
        ["Watershed (Particles / Beads)", "YOLOv8-seg (Everyday Objects)"],
    )

    custom_weights_file = None
    if seg_engine.startswith("Watershed"):
        min_area_px = st.slider("Min Particle Area (px)", 10, 5000, 120, 10)
        dist_ratio = st.slider("Center Separation Ratio", 0.20, 0.90, 0.55, 0.05)
        ring_sensitivity = st.slider("Outer Ring Sensitivity", 5, 60, 14, 1)
        dark_on_light = st.checkbox("Dark beads on light background", value=True)
        conf_threshold = 0.25
    else:
        conf_threshold = st.slider("YOLO Confidence", 0.05, 0.90, 0.25, 0.05)
        custom_weights_file = st.file_uploader(
            "Custom weights (.pt)",
            type=["pt"],
            key=f"yolo_pt_{st.session_state.input_key}",
        )
        min_area_px = 120
        dist_ratio = 0.55
        ring_sensitivity = 14
        dark_on_light = True

    st.divider()
    st.markdown("### 3. Calibration & Scale")
    lens_preset = st.selectbox(
        "Objective Preset",
        options=list(OBJECTIVE_PRESETS_UM_PX.keys()),
        key=f"lens_preset_{st.session_state.input_key}",
    )
    if OBJECTIVE_PRESETS_UM_PX[lens_preset] is not None:
        st.session_state.um_per_px_val = float(OBJECTIVE_PRESETS_UM_PX[lens_preset])

    calib_mode = st.radio(
        "Scale Mode",
        ["Direct (µm / px)", "From Scale Bar"],
    )

    if calib_mode == "Direct (µm / px)":
        um_per_px = st.number_input(
            "Scale (µm / px)",
            min_value=0.001,
            max_value=10000.0,
            value=float(st.session_state.um_per_px_val),
            step=0.05,
            format="%.4f",
        )
        st.session_state.um_per_px_val = float(um_per_px)
    else:
        known_um = st.number_input(
            "Known Bar Length (µm)",
            min_value=0.1,
            max_value=100000.0,
            value=100.0,
            step=5.0,
        )
        measured_px = st.number_input(
            "Measured Bar Length (px)",
            min_value=1.0,
            max_value=10000.0,
            value=float(st.session_state.measured_bar_px),
            step=1.0,
            key=f"measured_px_input_{st.session_state.input_key}_{st.session_state.measured_bar_px}",
        )
        st.session_state.measured_bar_px = float(measured_px)
        um_per_px = float(known_um / measured_px)
        st.session_state.um_per_px_val = um_per_px
        st.caption(f"Computed scale: **{um_per_px:.4f} µm/px**")


weights_bytes = custom_weights_file.getvalue() if custom_weights_file is not None else None
weights_suffix = Path(custom_weights_file.name).suffix if custom_weights_file is not None else ".pt"


# --- Load Static Image if Not Using Video Stream ---
image_bgr = None
img_bytes: bytes | None = None
source_label = "None"
is_video_mode = input_source == "Video Stream (.mp4/.avi)"

if not is_video_mode:
    if input_source == "Upload Image" and uploaded_file is not None:
        img_bytes = uploaded_file.getvalue()
        image_bgr = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        source_label = uploaded_file.name
    elif input_source == "Sample Preset" and selected_preset is not None:
        if selected_preset == "Synthetic: Uniform Beads":
            image_bgr = generate_synthetic_beads("Uniform Beads", seed=42)
            source_label = selected_preset
        elif selected_preset == "Synthetic: Polydisperse Beads":
            image_bgr = generate_synthetic_beads("Polydisperse Beads", seed=108)
            source_label = selected_preset
        elif Path(selected_preset).exists():
            image_bgr = cv2.imread(selected_preset)
            source_label = selected_preset
        if image_bgr is not None:
            _, enc = cv2.imencode(".png", image_bgr)
            img_bytes = enc.tobytes()
    elif input_source == "Live Camera" and camera_file is not None:
        img_bytes = camera_file.getvalue()
        image_bgr = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        source_label = "Live Camera Capture"
    else:
        if local_samples:
            image_bgr = cv2.imread(local_samples[0])
            source_label = local_samples[0]
            if image_bgr is not None:
                _, enc = cv2.imencode(".png", image_bgr)
                img_bytes = enc.tobytes()


# --- Main Structured Workspace Tabs ---
tab_overview, tab_roi, tab_video, tab_batch = st.tabs(
    [
        "📊 Overview & PSD",
        "🎯 ROI & Particle Inspector",
        "🎬 Video Tracking",
        "📁 Batch & Exports",
    ]
)


# =====================================================================
# TAB 3: VIDEO TRACKING
# =====================================================================
with tab_video:
    st.markdown('<div class="ui-section-title">Frame-by-Frame Particle Tracking & Velocity</div>', unsafe_allow_html=True)
    if not is_video_mode or video_file is None:
        st.info("Select **Video Stream (.mp4/.avi)** in the sidebar and upload a video file to analyze `D50` trends, counts over time, and particle tracks.")
    else:
        with st.spinner("Tracking particles across sampled video frames..."):
            f_df, t_df, last_rgb = track_video_stream(
                video_bytes=video_file.getvalue(),
                suffix=Path(video_file.name).suffix,
                frame_stride=frame_stride,
                fps_override=fps_fallback,
                seg_engine=seg_engine,
                min_area_px=min_area_px,
                dist_ratio=dist_ratio,
                dark_on_light=dark_on_light,
                ring_sensitivity=ring_sensitivity,
                conf_threshold=conf_threshold,
                weights_bytes=weights_bytes,
                weights_suffix=weights_suffix,
                exclude_border=exclude_border,
                um_per_px=um_per_px,
            )

        if f_df.empty:
            st.warning("No frames could be decoded from the uploaded video.")
        else:
            v1, v2, v3, v4 = st.columns(4)
            v1.metric("Sampled Frames", len(f_df))
            v2.metric("Mean D50 (µm)", f"{f_df['D50_um'].mean():.2f}")
            v3.metric("Unique Tracks", int(t_df["track_id"].nunique()) if not t_df.empty else 0)
            v4.metric("Mean Velocity (µm/s)", f"{t_df['velocity_um_s'].mean():.2f}" if not t_df.empty else "0.00")

            if last_rgb is not None:
                st.image(last_rgb, caption="Latest Sampled Frame Segmentation", use_container_width=True)

            c_left, c_right = st.columns(2)
            with c_left:
                st.line_chart(f_df.set_index("time_s")[["D50_um"]], use_container_width=True)
                st.caption("D50 (µm) over time (s)")
            with c_right:
                st.line_chart(f_df.set_index("time_s")[["particle_count"]], use_container_width=True)
                st.caption("Detected particle count over time (s)")

            if not t_df.empty:
                track_summary = (
                    t_df.groupby("track_id", as_index=False)
                    .agg(
                        frames_tracked=("frames_tracked", "max"),
                        mean_diameter_um=("eq_diameter_um", "mean"),
                        mean_velocity_um_s=("velocity_um_s", "mean"),
                        residence_time_s=("residence_time_s", "max"),
                    )
                    .round(2)
                )
                st.dataframe(track_summary, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Video Tracking CSV",
                    data=t_df.to_csv(index=False).encode("utf-8"),
                    file_name="video_particle_tracks.csv",
                    mime="text/csv",
                )


# =====================================================================
# TAB 4: BATCH COMPARISON & FULL EXPORTS
# =====================================================================
with tab_batch:
    st.markdown('<div class="ui-section-title">Batch / Multi-Image Comparison</div>', unsafe_allow_html=True)
    batch_files = st.file_uploader(
        "Upload multiple images for side-by-side comparison",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key=f"batch_uploader_{st.session_state.input_key}",
    )

    if batch_files:
        batch_rows: list[dict] = []
        preview_items: list[tuple[str, np.ndarray]] = []

        for bfile in batch_files:
            b_bytes = bfile.getvalue()
            b_bgr = cv2.imdecode(np.frombuffer(b_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if b_bgr is None:
                continue

            b_clarity = compute_clarity_cached(b_bytes)
            if seg_engine.startswith("Watershed"):
                b_png, b_stats, _ = run_watershed_cached(
                    b_bytes, min_area_px, dist_ratio, dark_on_light, ring_sensitivity, exclude_border
                )
            else:
                b_png, b_stats = run_yolo_cached(
                    b_bytes, conf_threshold, weights_bytes, weights_suffix, exclude_border
                )

            b_seg = cv2.imdecode(np.frombuffer(b_png, dtype=np.uint8), cv2.IMREAD_COLOR)
            preview_items.append((bfile.name, cv2.cvtColor(b_seg, cv2.COLOR_BGR2RGB)))

            if b_stats:
                bdf = pd.DataFrame(b_stats)
                bdf["eq_diameter_um"] = bdf["eq_diameter_px"] * um_per_px
                bd10, bd50, bd90 = np.percentile(bdf["eq_diameter_um"], [10, 50, 90])
                b_span = ((bd90 - bd10) / bd50) if bd50 > 0 else 0.0
                b_count = int(len(bdf))
            else:
                bd10 = bd50 = bd90 = b_span = 0.0
                b_count = 0

            batch_rows.append(
                {
                    "image": bfile.name,
                    "clarity_score": round(b_clarity, 1),
                    "detected_particles": b_count,
                    "D10_um": round(float(bd10), 2),
                    "D50_um": round(float(bd50), 2),
                    "D90_um": round(float(bd90), 2),
                    "span": round(float(b_span), 3),
                }
            )

        if batch_rows:
            batch_df = pd.DataFrame(batch_rows)
            st.dataframe(batch_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Batch Comparison CSV",
                data=batch_df.to_csv(index=False).encode("utf-8"),
                file_name="batch_particle_comparison.csv",
                mime="text/csv",
            )
            b_cols = st.columns(min(3, len(preview_items)))
            for idx, (fname, rgb_out) in enumerate(preview_items):
                with b_cols[idx % len(b_cols)]:
                    st.image(rgb_out, caption=fname, use_container_width=True)
    else:
        st.caption("Upload 2 or more images above to compare counts, `D10 / D50 / D90`, and PSD span across samples.")


# --- Guard for Static Single-Image Tabs ---
if is_video_mode:
    st.stop()

if image_bgr is None or img_bytes is None:
    with tab_overview:
        st.warning("Upload an image, choose a sample preset, or capture one with the camera.")
    st.stop()

clarity_score = compute_clarity_cached(img_bytes)

with tab_overview:
    if clarity_score < min_clarity:
        st.warning(
            f"Image clarity score is **{clarity_score:.1f}** (below threshold **{min_clarity:.1f}**). "
            "Results may be affected by blur or low contrast."
        )
    else:
        st.markdown(
            f'<div class="ui-banner"><b>Active Source:</b> {source_label} &nbsp;|&nbsp; '
            f'<b>Clarity Score:</b> {clarity_score:.1f} &nbsp;|&nbsp; '
            f'<b>Scale:</b> {um_per_px:.4f} µm/px</div>',
            unsafe_allow_html=True,
        )

    if calib_mode == "From Scale Bar":
        with st.expander("Scale-Bar Calibration Helper (Auto-Detect or Drag Ruler)", expanded=False):
            auto_col, info_col = st.columns([1, 3])
            with auto_col:
                if st.button("Detect Automatically", use_container_width=True):
                    detected_px = detect_scale_bar_px(image_bgr)
                    if detected_px is not None:
                        st.session_state.measured_bar_px = detected_px
                        st.rerun()
                    else:
                        st.warning("No horizontal scale bar detected automatically; drag a box below.")
            with info_col:
                st.caption(f"Current measured bar width: **{st.session_state.measured_bar_px:.1f} px**")

            orig_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            oh, ow = orig_rgb.shape[:2]
            fig_ruler = px.imshow(orig_rgb)
            fig_ruler.update_layout(
                dragmode="select",
                newselection=dict(mode="gradual", line=dict(color="#00F5FF", width=3, dash="solid")),
                margin=dict(l=0, r=0, t=0, b=0),
                xaxis=dict(visible=False, range=[0, ow], fixedrange=True),
                yaxis=dict(visible=False, range=[oh, 0], fixedrange=True),
                height=260,
            )
            ruler_evt = st.plotly_chart(
                fig_ruler,
                use_container_width=True,
                on_select="rerun",
                selection_mode=("box",),
                key=f"ruler_chart_{st.session_state.input_key}",
                config={"displayModeBar": False},
            )
            if ruler_evt and hasattr(ruler_evt, "selection") and ruler_evt.selection:
                box_list = ruler_evt.selection.get("box", [])
                if box_list:
                    x_vals = box_list[0].get("x", [])
                    if len(x_vals) == 2:
                        drag_w = abs(float(x_vals[1]) - float(x_vals[0]))
                        if drag_w >= 1.0 and abs(drag_w - st.session_state.measured_bar_px) > 0.2:
                            st.session_state.measured_bar_px = round(drag_w, 1)
                            st.rerun()

debug_views: dict[str, np.ndarray] = {}
if seg_engine.startswith("Watershed"):
    seg_png_bytes, stats, debug_views = run_watershed_cached(
        img_bytes,
        min_area_px=min_area_px,
        dist_ratio=dist_ratio,
        dark_on_light=dark_on_light,
        ring_sensitivity=ring_sensitivity,
        exclude_border=exclude_border,
    )
else:
    seg_png_bytes, stats = run_yolo_cached(
        img_bytes,
        conf_threshold=conf_threshold,
        weights_bytes=weights_bytes,
        weights_suffix=weights_suffix,
        exclude_border=exclude_border,
    )

segmented_bgr = cv2.imdecode(np.frombuffer(seg_png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
segmented_rgb = cv2.cvtColor(segmented_bgr, cv2.COLOR_BGR2RGB)

with tab_overview:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="ui-section-title">Original Image</div>', unsafe_allow_html=True)
        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
    with col2:
        out_hdr_col, out_btn_col = st.columns([3, 1])
        with out_hdr_col:
            st.markdown('<div class="ui-section-title">Segmented Output</div>', unsafe_allow_html=True)
        with out_btn_col:
            if st.button("Big Screen", key="big_screen_output", use_container_width=True):
                show_big_screen_dialog(
                    "Segmented Output — Big Screen",
                    segmented_rgb,
                    caption=f"Detected {len(stats)} objects/particles",
                )
        st.image(segmented_rgb, use_container_width=True)

    if debug_views:
        with st.expander("Pipeline Debug View (Dark Rim, Bright Core, Binary Mask, Distance Heatmap)", expanded=False):
            d_c1, d_c2, d_c3, d_c4 = st.columns(4)
            d_c1.image(debug_views["dark_rim"], caption="dark_rim", use_container_width=True)
            d_c2.image(debug_views["bright_core"], caption="bright_core", use_container_width=True)
            d_c3.image(debug_views["binary_mask"], caption="binary mask", use_container_width=True)
            d_c4.image(debug_views["distance_heatmap"], caption="distanceTransform", use_container_width=True)

if not stats:
    with tab_overview:
        st.info("No objects/particles were segmented with the current settings. Try adjusting thresholds in the sidebar.")
    st.stop()

raw_df = pd.DataFrame(stats)
raw_df["eq_diameter_um"] = (raw_df["eq_diameter_px"] * um_per_px).round(2)
raw_df["area_um2"] = (raw_df["area_px"] * (um_per_px ** 2)).round(2)
raw_df["min_feret_um"] = (raw_df["min_feret_px"] * um_per_px).round(2)
raw_df["max_feret_um"] = (raw_df["max_feret_px"] * um_per_px).round(2)
if "bbox_w_px" in raw_df.columns and "bbox_h_px" in raw_df.columns:
    raw_df["bbox_w_um"] = (raw_df["bbox_w_px"] * um_per_px).round(2)
    raw_df["bbox_h_um"] = (raw_df["bbox_h_px"] * um_per_px).round(2)
if "shape_class" not in raw_df.columns:
    raw_df["shape_class"] = [
        classify_particle_shape(float(r.get("circularity", 0.75)), float(r.get("aspect_ratio", 1.0)))
        for _, r in raw_df.iterrows()
    ]

if st.session_state.deleted_ids:
    raw_df = raw_df[~raw_df["object_id"].isin(st.session_state.deleted_ids)].copy()

if raw_df.empty:
    with tab_overview:
        st.warning("All detected particles were removed.")
        if st.button("Restore Deleted Particles"):
            st.session_state.deleted_ids = []
            st.rerun()
    st.stop()

min_d_val = float(raw_df["eq_diameter_um"].min())
max_d_val = float(raw_df["eq_diameter_um"].max())

with tab_overview:
    if max_d_val > min_d_val:
        with st.expander("Outlier / Debris Filter (Equivalent Diameter Range in µm)", expanded=False):
            d_range = st.slider(
                "Filter Equivalent Diameter (µm)",
                min_value=round(min_d_val, 2),
                max_value=round(max_d_val, 2),
                value=(round(min_d_val, 2), round(max_d_val, 2)),
                step=0.1,
                key=f"diam_filter_{st.session_state.input_key}",
            )
            df = raw_df[
                (raw_df["eq_diameter_um"] >= d_range[0])
                & (raw_df["eq_diameter_um"] <= d_range[1])
            ].copy()
    else:
        d_range = (min_d_val, max_d_val)
        df = raw_df.copy()

    if st.session_state.deleted_ids:
        if st.button("Restore Deleted Particles"):
            st.session_state.deleted_ids = []
            st.rerun()

if df.empty:
    with tab_overview:
        st.warning("No particles match the selected diameter filter range.")
    st.stop()

valid_oids = df["object_id"].tolist()
if st.session_state.inspected_id not in valid_oids:
    st.session_state.inspected_id = valid_oids[0]

d10, d50, d90 = np.percentile(df["eq_diameter_um"], [10, 50, 90])
span_idx = ((d90 - d10) / d50) if d50 > 0 else 0.0
vols_arr = df["eq_diameter_um"].to_numpy() ** 3
vd10, vd50, vd90 = weighted_percentile(df["eq_diameter_um"].to_numpy(), vols_arr, [10, 50, 90])
d43_val = float(np.sum(df["eq_diameter_um"].to_numpy() ** 4) / np.sum(vols_arr)) if np.sum(vols_arr) > 0 else 0.0

with tab_overview:
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Detected", f"{len(df)} / {len(raw_df)}")
    m2.metric("D10 (µm)", f"{d10:.2f}")
    m3.metric("D50 (µm)", f"{d50:.2f}")
    m4.metric("D90 (µm)", f"{d90:.2f}")
    m5.metric("PSD Span", f"{span_idx:.2f}")

    shape_summary_str = " | ".join(f"**{k}:** {v}" for k, v in df["shape_class"].value_counts().items())
    st.caption(
        f"Volume-Weighted: **Vol D10** {vd10:.2f} µm · **Vol D50** {vd50:.2f} µm · "
        f"**Vol D90** {vd90:.2f} µm · **D[4,3]** {d43_val:.2f} µm  ||  Shapes: {shape_summary_str}"
    )

    st.markdown('<div class="ui-section-title">Particle Size Distribution (PSD)</div>', unsafe_allow_html=True)
    psd_weighting = st.radio(
        "Distribution Weighting",
        ["Number-Weighted", "Volume-Weighted (d³)"],
        horizontal=True,
        key=f"psd_weight_{st.session_state.input_key}",
    )

    plot_sizes = df["eq_diameter_um"].to_numpy()
    plot_weights = np.ones_like(plot_sizes) if psd_weighting == "Number-Weighted" else (plot_sizes ** 3)
    p10, p50, p90 = (d10, d50, d90) if psd_weighting == "Number-Weighted" else (vd10, vd50, vd90)

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        fig_hist, ax_hist = plt.subplots(figsize=(6.5, 3.4))
        ax_hist.hist(plot_sizes, bins=15, weights=plot_weights, color="#38BDF8", edgecolor="#0F172A")
        ax_hist.axvline(p10, color="#FACC15", linestyle="--", linewidth=1.2, label=f"D10 ({p10:.1f})")
        ax_hist.axvline(p50, color="#22C55E", linestyle="-", linewidth=1.4, label=f"D50 ({p50:.1f})")
        ax_hist.axvline(p90, color="#F97316", linestyle="--", linewidth=1.2, label=f"D90 ({p90:.1f})")
        ax_hist.set_title(f"Size Histogram ({psd_weighting})")
        ax_hist.set_xlabel("Equivalent Diameter (µm)")
        ax_hist.set_ylabel("Count" if psd_weighting == "Number-Weighted" else "Volume Weight (d³)")
        ax_hist.legend(fontsize=8)
        st.pyplot(fig_hist)
        plt.close(fig_hist)

    with chart_col2:
        order = np.argsort(plot_sizes)
        s_vals = plot_sizes[order]
        s_w = plot_weights[order]
        cum_pct = np.cumsum(s_w) / max(1e-9, float(np.sum(s_w))) * 100.0
        fig_cum, ax_cum = plt.subplots(figsize=(6.5, 3.4))
        ax_cum.plot(s_vals, cum_pct, color="#38BDF8", linewidth=2)
        ax_cum.axhline(10, color="#FACC15", linestyle=":", linewidth=1)
        ax_cum.axhline(50, color="#22C55E", linestyle=":", linewidth=1)
        ax_cum.axhline(90, color="#F97316", linestyle=":", linewidth=1)
        ax_cum.set_title(f"Cumulative Distribution ({psd_weighting})")
        ax_cum.set_xlabel("Equivalent Diameter (µm)")
        ax_cum.set_ylabel("Cumulative Passing (%)")
        ax_cum.set_ylim(0, 105)
        st.pyplot(fig_cum)
        plt.close(fig_cum)


# =====================================================================
# TAB 2: ROI & PARTICLE INSPECTOR
# =====================================================================
reset_nonce = st.session_state.get(f"roi_reset_{st.session_state.input_key}", 0)
plotly_key = f"plotly_roi_{st.session_state.input_key}_{reset_nonce}"

img_h, img_w = segmented_rgb.shape[:2]
fig_roi = px.imshow(segmented_rgb)
fig_roi.add_trace(
    go.Scatter(
        x=df["cx"],
        y=df["cy"],
        mode="markers",
        customdata=df["object_id"],
        marker=dict(
            size=10,
            color="rgba(15, 23, 42, 0.25)",
            line=dict(width=1.5, color="#38BDF8"),
        ),
        selected=dict(
            marker=dict(
                size=13,
                color="rgba(250, 204, 21, 0.90)",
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

with tab_roi:
    insp_col1, insp_col2 = st.columns([1, 1.35])

    with insp_col2:
        roi_hdr_col, roi_btn_col = st.columns([3, 1])
        with roi_hdr_col:
            st.markdown('<div class="ui-section-title">Interactive ROI & Click Selector</div>', unsafe_allow_html=True)
        with roi_btn_col:
            if st.button("Big Screen", key="big_screen_roi", use_container_width=True):
                show_big_screen_dialog(
                    "ROI & Particle Selection — Big Screen",
                    segmented_rgb,
                    caption="Click markers or drag a box/lasso in the ROI selector to inspect particles",
                )

        ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.8, 1.1, 1.1])
        with ctrl_col1:
            drag_tool = st.radio(
                "Selection Mode",
                ["Rectangle Box", "Freehand Lasso"],
                horizontal=True,
                key=f"drag_tool_{st.session_state.input_key}",
            )
        with ctrl_col2:
            st.write("")
            if st.button("Clear Selection", use_container_width=True):
                st.session_state.selected_ids = []
                reset_key = f"roi_reset_{st.session_state.input_key}"
                st.session_state[reset_key] = st.session_state.get(reset_key, 0) + 1
                st.rerun()
        with ctrl_col3:
            st.write("")
            if st.button("Delete Selected IDs", use_container_width=True):
                if st.session_state.selected_ids:
                    st.session_state.deleted_ids = list(
                        set(st.session_state.deleted_ids).union(st.session_state.selected_ids)
                    )
                    st.session_state.selected_ids = []
                    st.rerun()

        plotly_dragmode = "select" if drag_tool == "Rectangle Box" else "lasso"
        fig_roi.update_layout(
            dragmode=plotly_dragmode,
            newselection=dict(
                mode="gradual",
                line=dict(color="#00F5FF", width=3, dash="solid"),
            ),
            margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(visible=False, range=[0, img_w], fixedrange=True),
            yaxis=dict(visible=False, range=[img_h, 0], fixedrange=True),
            showlegend=False,
            height=430,
        )

        event = st.plotly_chart(
            fig_roi,
            use_container_width=True,
            on_select="rerun",
            selection_mode=("points", "box", "lasso"),
            key=plotly_key,
            config={"displayModeBar": False},
        )

        if event and hasattr(event, "selection") and event.selection:
            pts = event.selection.get("points", [])
            clicked_ids = [int(pt["customdata"]) for pt in pts if "customdata" in pt]
            if len(clicked_ids) == 1:
                st.session_state.inspected_id = clicked_ids[0]
                st.session_state.selected_ids = clicked_ids
            elif len(clicked_ids) > 1:
                st.session_state.selected_ids = clicked_ids
                if st.session_state.inspected_id not in clicked_ids:
                    st.session_state.inspected_id = clicked_ids[0]

        roi_df = (
            df[df["object_id"].isin(st.session_state.selected_ids)]
            if st.session_state.selected_ids
            else pd.DataFrame()
        )

        if not roi_df.empty:
            rd10, rd50, rd90 = np.percentile(roi_df["eq_diameter_um"], [10, 50, 90])
            st.success(f"Selected {len(roi_df)} particles in region")
            r1, r2, r3 = st.columns(3)
            r1.metric("ROI D10 (µm)", f"{rd10:.1f}")
            r2.metric("ROI D50 (µm)", f"{rd50:.1f}")
            r3.metric("ROI D90 (µm)", f"{rd90:.1f}")
            st.dataframe(
                roi_df[["object_id", "shape_class", "eq_diameter_um", "min_feret_um", "max_feret_um", "area_um2"]],
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Download ROI CSV",
                data=roi_df.to_csv(index=False).encode("utf-8"),
                file_name="roi_particle_measurements.csv",
                mime="text/csv",
                use_container_width=True,
                key=f"dl_roi_{st.session_state.input_key}",
            )
        else:
            st.info("Click a marker or drag a box/lasso over particles on the image to inspect a region.")

    with insp_col1:
        st.markdown('<div class="ui-section-title">Single-Particle Detail</div>', unsafe_allow_html=True)
        selected_id = st.selectbox(
            "Inspect Individual Particle",
            options=valid_oids,
            index=valid_oids.index(st.session_state.inspected_id),
            format_func=lambda oid: f"Particle #{oid}",
            key=f"particle_select_{st.session_state.input_key}_{st.session_state.inspected_id}",
        )
        st.session_state.inspected_id = int(selected_id)

        row = df[df["object_id"] == st.session_state.inspected_id].iloc[0]

        st.markdown(f"**Selected: Particle #{int(row['object_id'])} — {row['shape_class']}**")
        i1, i2 = st.columns(2)
        i1.metric("Eq. Diameter (µm)", f"{row['eq_diameter_um']:.2f}")
        i2.metric("Area (µm²)", f"{row['area_um2']:.2f}")

        i3, i4 = st.columns(2)
        i3.metric("Min / Max Feret (µm)", f"{row['min_feret_um']:.1f} / {row['max_feret_um']:.1f}")
        i4.metric("Aspect Ratio", f"{row['aspect_ratio']:.2f}")

        annotated_crop_rgb = render_annotated_particle_crop(segmented_bgr, row)
        st.image(
            annotated_crop_rgb,
            caption=f"Particle #{int(row['object_id'])} — Detailed Dimensions Overlay",
            use_container_width=True,
        )

    if len(roi_df) > 1:
        st.divider()
        st.markdown(
            f'<div class="ui-section-title">Selected ROI Particles — Individual Dimension Views ({len(roi_df)} selected)</div>',
            unsafe_allow_html=True,
        )
        max_cards = st.slider(
            "Max particle dimension images to display",
            min_value=2,
            max_value=min(60, len(roi_df)),
            value=min(12, len(roi_df)),
            step=1,
            key=f"roi_cards_limit_{st.session_state.input_key}",
        )
        cards_per_row = 4
        subset_rows = [r for _, r in roi_df.iloc[:max_cards].iterrows()]

        for start_idx in range(0, len(subset_rows), cards_per_row):
            row_chunk = subset_rows[start_idx : start_idx + cards_per_row]
            grid_cols = st.columns(cards_per_row)
            for col_idx, p_row in enumerate(row_chunk):
                with grid_cols[col_idx]:
                    card_img = render_annotated_particle_crop(segmented_bgr, p_row, pad_scale=2.0)
                    st.image(card_img, use_container_width=True)
                    st.caption(
                        f"**#{int(p_row['object_id'])}** | "
                        f"D: {p_row['eq_diameter_um']:.2f} µm | "
                        f"Feret: {p_row['min_feret_um']:.1f}–{p_row['max_feret_um']:.1f} µm"
                    )


# --- Full Measurements Table & Exports in Tab 4 ---
with tab_batch:
    st.divider()
    st.markdown('<div class="ui-section-title">All Detected Particle Measurements & Summary Reports</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, hide_index=True)

    json_report, md_report = build_summary_report(
        source_label=source_label,
        clarity=clarity_score,
        min_clarity_thr=min_clarity,
        engine=seg_engine,
        scale_um_px=um_per_px,
        d_min_filter=d_range[0],
        d_max_filter=d_range[1],
        filtered_df=df,
        total_detected_before_filter=len(raw_df),
    )

    exp_col1, exp_col2, exp_col3 = st.columns(3)
    with exp_col1:
        st.download_button(
            "Download Measurements CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="particle_measurements.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"dl_all_{st.session_state.input_key}",
        )
    with exp_col2:
        st.download_button(
            "Download Summary Report (JSON)",
            data=json_report.encode("utf-8"),
            file_name="analysis_summary.json",
            mime="application/json",
            use_container_width=True,
            key=f"dl_json_{st.session_state.input_key}",
        )
    with exp_col3:
        st.download_button(
            "Download Summary Report (Markdown)",
            data=md_report.encode("utf-8"),
            file_name="analysis_summary.md",
            mime="text/markdown",
            use_container_width=True,
            key=f"dl_md_{st.session_state.input_key}",
        )
