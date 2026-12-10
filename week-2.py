from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO


def segment_with_yolo(
    image_bgr: np.ndarray,
    model_name: str = "yolov8n-seg.pt",
    conf_threshold: float = 0.25,
) -> tuple[np.ndarray, list[dict]]:
    """Run YOLOv8-seg instance segmentation and compute size metrics per mask."""
    model = YOLO(model_name)
    results = model.predict(source=image_bgr, conf=conf_threshold, verbose=False)
    res = results[0]

    output = image_bgr.copy()
    measurements: list[dict] = []

    if res.masks is None or res.masks.data is None:
        return output, measurements

    img_h, img_w = image_bgr.shape[:2]
    masks_data = res.masks.data.cpu().numpy()  # Shape: (N, mask_h, mask_w)
    boxes = res.boxes

    for idx, raw_mask in enumerate(masks_data, start=1):
        # Resize mask to match original image dimensions
        mask_resized = cv2.resize(
            (raw_mask > 0.5).astype(np.uint8) * 255,
            (img_w, img_h),
            interpolation=cv2.INTER_NEAREST,
        )

        # Tint the segmented region with a semi-transparent color overlay
        color = np.array(
            [(idx * 67) % 256, (idx * 131) % 256, (idx * 197) % 256],
            dtype=np.uint8,
        )
        colored_mask = np.zeros_like(output)
        colored_mask[mask_resized > 0] = color
        output = cv2.addWeighted(output, 1.0, colored_mask, 0.35, 0)

        # Find outer contour of the instance mask for area and shape metrics
        cnts, _ = cv2.findContours(
            mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not cnts:
            continue

        cnt = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)

        eq_diameter = np.sqrt((4.0 * area) / np.pi) if area > 0 else 0.0
        aspect_ratio = (w / h) if h > 0 else 0.0

        cls_id = int(boxes.cls[idx - 1].item()) if boxes is not None else -1
        conf = float(boxes.conf[idx - 1].item()) if boxes is not None else 0.0
        label = res.names.get(cls_id, str(cls_id)) if res.names else str(cls_id)

        measurements.append(
            {
                "object_id": idx,
                "class": label,
                "confidence": round(conf, 2),
                "area_px": round(float(area), 1),
                "eq_diameter_px": round(float(eq_diameter), 1),
                "aspect_ratio": round(float(aspect_ratio), 2),
            }
        )

    return output, measurements


def main() -> None:
    sample_path = Path("sample_particles.jpg")
    if sample_path.exists():
        img = cv2.imread(str(sample_path))
    else:
        # Fallback synthetic scene if no local image is present yet
        img = np.zeros((360, 480, 3), dtype=np.uint8)
        cv2.circle(img, (160, 180), 55, (230, 230, 230), -1)
        cv2.circle(img, (230, 180), 45, (200, 200, 200), -1)

    segmented_img, stats = segment_with_yolo(img, model_name="yolov8n-seg.pt")
    print(f"Segmented instances: {len(stats)}\n")
    for item in stats:
        print(
            f"#{item['object_id']} ({item['class']}, conf={item['confidence']}): "
            f"Area = {item['area_px']} px | "
            f"Eq. Diameter = {item['eq_diameter_px']} px | "
            f"Aspect Ratio = {item['aspect_ratio']}"
        )

    plt.figure(figsize=(8, 5))
    plt.imshow(cv2.cvtColor(segmented_img, cv2.COLOR_BGR2RGB))
    plt.title("Week 2 YOLOv8-seg Instance Segmentation")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
