import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path

# Settings (tune these for each type of image)
BOTTOM_STRIP = 0.08   # fraction of height holding the scale bar
PEAK_WINDOW = 25      # raise if one particle splits into many
MIN_DEPTH = 12        # minimum distance from edge to a centre (px)
MIN_AREA = 500        # smaller regions are treated as noise (px)

HOW_MANY = 20  # number of images to test

base = Path(__file__).parent
rows = []

for image_path in sorted((base / "dataset" / "images").glob("*.png"))[:HOW_MANY]:
    mask_path = base / "dataset" / "segmaps" / image_path.name
    image = cv2.imread(str(image_path))
    if image is None or not mask_path.exists():
        print("Skipped:", image_path.name)
        continue
    ground_truth = np.array(Image.open(mask_path))
    keep = int(image.shape[0] * (1 - BOTTOM_STRIP))
    image, ground_truth = image[:keep], ground_truth[:keep]

    # Preprocessing: particles are BRIGHT, so use THRESH_BINARY (not INV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.medianBlur(gray, 5)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)

    # Distance transform and particle centres
    distance = cv2.distanceTransform(cleaned, cv2.DIST_L2, 5)
    local_max = cv2.dilate(distance, np.ones((PEAK_WINDOW, PEAK_WINDOW), np.uint8))
    peaks = (distance >= local_max - 0.001) & (distance > MIN_DEPTH)
    sure_fg = cv2.dilate(np.uint8(peaks) * 255, kernel)

    sure_bg = cv2.dilate(cleaned, kernel, iterations=1)
    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(image, markers)

    predictions = [markers == label for label in np.unique(markers[markers > 1])]
    predictions = [p for p in predictions if p.sum() >= MIN_AREA]
    truths = [ground_truth == label for label in np.unique(ground_truth) if label != 0]

    matched_ious = []
    for truth in truths:
        ious = [(truth & p).sum() / (truth | p).sum() for p in predictions]
        if ious and max(ious) > 0.5:  # above 0.5, one prediction can match only one truth
            matched_ious.append(max(ious))

    tp = len(matched_ious)
    fp = len(predictions) - tp
    fn = len(truths) - tp
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    mean_iou = np.mean(matched_ious) if matched_ious else 0

    rows.append({
        "image": image_path.name, "actual": len(truths), "detected": len(predictions),
        "precision": precision, "recall": recall, "mean_iou": mean_iou,
    })
    print("Done:", image_path.name)

table = pd.DataFrame(rows).round(2)
print(table.to_string(index=False))
print("\nAverage over", len(table), "images:")
print(table[["precision", "recall", "mean_iou"]].mean().round(2).to_string())
(base / "outputs").mkdir(exist_ok=True)
table.to_csv(base / "outputs" / "batch_results.csv", index=False)
