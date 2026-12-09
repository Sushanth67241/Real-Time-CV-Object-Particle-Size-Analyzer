import cv2
import matplotlib.pyplot as plt
import numpy as np


def analyze_contours(image: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Detect white particles on a dark background, draw boxes, and measure pixel areas."""
    contours, _ = cv2.findContours(
        image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    results = []

    for idx, cnt in enumerate(contours, start=1):
        area = cv2.contourArea(cnt)
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
        results.append(
            {
                "particle_id": idx,
                "area_px": round(float(area), 1),
                "width_px": int(w),
                "height_px": int(h),
            }
        )

    return output, results


def main() -> None:
    # Create a sample test image with 3 separated circular particles
    img = np.zeros((300, 400), dtype=np.uint8)
    cv2.circle(img, (80, 100), 30, 255, -1)
    cv2.circle(img, (200, 150), 45, 255, -1)
    cv2.circle(img, (320, 90), 20, 255, -1)

    output_img, measurements = analyze_contours(img)
    print(f"Total particles detected: {len(measurements)}\n")
    for item in measurements:
        print(
            f"Particle {item['particle_id']}: "
            f"Area = {item['area_px']} px | "
            f"Box = {item['width_px']}x{item['height_px']}"
        )

    plt.figure(figsize=(8, 5))
    plt.imshow(cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB))
    plt.title("Week 1 Contour Detection")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
