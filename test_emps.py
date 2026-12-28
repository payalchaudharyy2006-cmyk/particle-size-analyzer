import cv2
import numpy as np
from PIL import Image
from pathlib import Path

# Settings (tune these for each type of image)
BOTTOM_STRIP = 0.08   # fraction of height holding the scale bar
PEAK_WINDOW = 25      # raise if one particle splits into many
MIN_DEPTH = 12        # minimum distance from edge to a centre (px)
MIN_AREA = 500        # smaller regions are treated as noise (px)

# Dataset paths
base = Path(__file__).parent
image_path = base / "dataset" / "images" / "0a55e7c93f.png"
mask_path = base / "dataset" / "segmaps" / "0a55e7c93f.png"

image = cv2.imread(str(image_path))
if image is None:
    raise FileNotFoundError(image_path)

ground_truth = np.array(Image.open(mask_path))

# Cut off the scale bar strip from both the image and the mask
keep = int(image.shape[0] * (1 - BOTTOM_STRIP))
image, ground_truth = image[:keep], ground_truth[:keep]
gt_labels = np.unique(ground_truth)
gt_labels = gt_labels[gt_labels != 0]
print("Ground Truth particles:", len(gt_labels))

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

# Draw and count only real regions
result = image.copy()
count = 0
for label in np.unique(markers[markers > 1]):
    region = np.uint8(markers == label) * 255
    if cv2.countNonZero(region) < MIN_AREA:
        continue
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, (0, 0, 255), 2)
    count += 1

print("Watershed particles:", count)

# Save comparison images
output = base / "outputs"
output.mkdir(exist_ok=True)

rng = np.random.default_rng(42)
colors = rng.integers(50, 256, (int(ground_truth.max()) + 1, 3), dtype=np.uint8)
colors[0] = 0

cv2.imwrite(str(output / "emps_original.png"), image)
cv2.imwrite(str(output / "emps_ground_truth.png"), colors[ground_truth])
cv2.imwrite(str(output / "emps_binary.png"), cleaned)
cv2.imwrite(str(output / "emps_watershed.png"), result)
print("Comparison images saved in outputs folder.")

# ---------- Evaluation: IoU, Precision, Recall ----------
predictions = [markers == label for label in np.unique(markers[markers > 1])]
predictions = [p for p in predictions if p.sum() >= MIN_AREA]
truths = [ground_truth == label for label in np.unique(ground_truth) if label != 0]

matched_ious = []
for truth in truths:
    ious = [(truth & p).sum() / (truth | p).sum() for p in predictions]
    if ious and max(ious) > 0.5:
        matched_ious.append(max(ious))

tp = len(matched_ious)
fp = len(predictions) - tp
fn = len(truths) - tp
precision = tp / max(tp + fp, 1)
recall = tp / max(tp + fn, 1)
mean_iou = np.mean(matched_ious) if matched_ious else 0

print(f"TP={tp}  FP={fp}  FN={fn}")
print(f"Precision: {precision:.2f}")
print(f"Recall: {recall:.2f}")
print(f"Mean IoU of matched particles: {mean_iou:.2f}")

