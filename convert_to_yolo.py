import random
import shutil
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

base = Path(__file__).parent
out = base / "yolo_data"
if out.exists():
    shutil.rmtree(out)

files = sorted((base / "dataset" / "images").glob("*.png"))
test, rest = files[:20], files[20:]
random.seed(42)
random.shuffle(rest)
n_val = int(len(rest) * 0.15)
splits = {"test": test, "val": rest[:n_val], "train": rest[n_val:]}

for split, paths in splits.items():
    (out / "images" / split).mkdir(parents=True)
    (out / "labels" / split).mkdir(parents=True)
    for path in paths:
        mask = np.array(Image.open(base / "dataset" / "segmaps" / path.name))
        h, w = mask.shape[:2]
        lines = []
        for label in np.unique(mask):
            if label == 0:
                continue
            contours, _ = cv2.findContours(np.uint8(mask == label),
                                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c = max(contours, key=cv2.contourArea).reshape(-1, 2)
            if len(c) < 3:
                continue
            points = (c / [w, h]).flatten()
            lines.append("0 " + " ".join(f"{v:.6f}" for v in points))
        shutil.copy(path, out / "images" / split / path.name)
        (out / "labels" / split / f"{path.stem}.txt").write_text("\n".join(lines))
    print(split, len(paths), "images")

shutil.make_archive(str(base / "yolo_data"), "zip", out)
print("Created yolo_data.zip")