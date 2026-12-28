from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from ultralytics import YOLO

BOTTOM_STRIP = 0.08  # same crop as batch_test.py, so the comparison is fair

base = Path(__file__).parent
model = YOLO(str(base / "best.pt"))
rows = []

for path in sorted((base / "dataset" / "images").glob("*.png"))[:20]:
    image = cv2.imread(str(path))
    truth_mask = np.array(Image.open(base / "dataset" / "segmaps" / path.name))
    keep = int(image.shape[0] * (1 - BOTTOM_STRIP))

    result = model.predict(image, conf=0.25, retina_masks=True, verbose=False)[0]
    masks = [] if result.masks is None else result.masks.data.cpu().numpy() > 0.5
    predictions = [m[:keep] for m in masks if m[:keep].any()]
    truth_mask = truth_mask[:keep]
    truths = [truth_mask == label for label in np.unique(truth_mask) if label != 0]

    used, ious = set(), []
    for truth in truths:
        scores = [0 if i in used else (truth & p).sum() / (truth | p).sum()
                  for i, p in enumerate(predictions)]
        if scores and max(scores) > 0.5:
            used.add(int(np.argmax(scores)))
            ious.append(max(scores))

    rows.append({
        "image": path.name, "actual": len(truths), "detected": len(predictions),
        "precision": len(ious) / max(len(predictions), 1),
        "recall": len(ious) / max(len(truths), 1),
        "mean_iou": np.mean(ious) if ious else 0,
    })
    print("Done:", path.name)

table = pd.DataFrame(rows).round(2)
(base / "outputs").mkdir(exist_ok=True)
table.to_csv(base / "outputs" / "yolo_results.csv", index=False)
print(table.to_string(index=False))
print("\nYOLOv8 average:")
print(table[["precision", "recall", "mean_iou"]].mean().round(2).to_string())
