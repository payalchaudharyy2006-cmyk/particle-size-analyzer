import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def analyze(image, threshold, dark_background, window, min_dist):
    """Watershed segmentation. Returns the processing steps, markers and overlay."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mode = cv2.THRESH_BINARY if dark_background else cv2.THRESH_BINARY_INV
    _, binary = cv2.threshold(gray, threshold, 255, mode)
    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    # Find the peak (centre) of each particle
    distance = cv2.distanceTransform(cleaned, cv2.DIST_L2, 5)
    local_max = cv2.dilate(distance, np.ones((window, window), np.uint8))
    peaks = (distance >= local_max - 0.001) & (distance > min_dist)
    sure_fg = cv2.dilate(np.uint8(peaks) * 255, kernel)

    sure_bg = cv2.dilate(cleaned, kernel, iterations=3)
    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(image, markers)

    overlay = image.copy()
    for label in np.unique(markers[markers > 1]):
        mask = np.uint8(markers == label) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)

    shown = cv2.normalize(distance, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    steps = {
        "Grayscale": gray, "Binary": binary, "Cleaned": cleaned,
        "Distance transform": shown, "Sure foreground": sure_fg,
        "Sure background": sure_bg, "Unknown region": unknown,
    }
    return steps, markers, overlay


@st.cache_resource
def load_model():
    from ultralytics import YOLO
    return YOLO(str(Path(__file__).parent / "best.pt"))


def analyze_yolo(image, confidence):
    """YOLOv8 segmentation. Returns one mask per particle and the overlay."""
    result = load_model().predict(image, conf=confidence, retina_masks=True,
                                  verbose=False)[0]
    found = [] if result.masks is None else result.masks.data.cpu().numpy() > 0.5
    masks = [m for m in found if m.any()]
    overlay = image.copy()
    for mask in masks:
        contours, _ = cv2.findContours(np.uint8(mask), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)
    return masks, overlay


def measure(masks, scale):
    rows = []
    for mask in masks:
        mask = np.uint8(mask)
        area = int(mask.sum())
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        (_, _), (w, h), _ = cv2.minAreaRect(max(contours, key=cv2.contourArea))
        diameter = 2 * np.sqrt(area / np.pi)
        rows.append({
            "Particle ID": len(rows) + 1,
            "Area (px)": area,
            "Area (µm²)": area * scale ** 2,
            "Diameter (px)": diameter,
            "Diameter (µm)": diameter * scale,
            "Aspect ratio": max(w, h) / max(min(w, h), 1),
        })
    return pd.DataFrame(rows).round(2)


def load_input(file):
    """Return a BGR image from an uploaded image, or a chosen video frame."""
    if file.type.startswith("image"):
        data = np.frombuffer(file.getvalue(), np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(file.getvalue())
    video = cv2.VideoCapture(tmp.name)
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    number = st.slider("Video frame", 0, total - 1, 0) if total > 1 else 0
    video.set(cv2.CAP_PROP_POS_FRAMES, number)
    ok, frame = video.read()
    video.release()
    return frame if ok else None


st.set_page_config(page_title="Particle size analyzer", layout="wide")
st.title("Real-Time Particle Size Analyzer")
st.write("Computer vision based particle detection and measurement")

with st.sidebar:
    st.header("Settings")
    method = st.radio("Method", ["YOLOv8", "Watershed"])
    scale = st.number_input("Microns per pixel", 0.001, 1000.0, 0.5, format="%.3f")
    if method == "YOLOv8":
        confidence = st.slider("Confidence", 0.05, 0.95, 0.25)
    else:
        threshold = st.slider("Threshold", 0, 255, 127)
        dark_background = st.checkbox("Dark background")
        window = st.slider("Peak window (raise if one particle splits)", 3, 31, 9, step=2)
        min_dist = st.slider("Minimum centre depth (px)", 1, 30, 4)

file = st.file_uploader("Upload an image or video",
                        type=["png", "jpg", "jpeg", "mp4", "avi", "mov"])
if file is None:
    st.info("Upload a file to start.")
    st.stop()

image = load_input(file)
if image is None:
    st.error("Could not read this file. Try another image or video.")
    st.stop()

if method == "YOLOv8":
    steps = {}
    masks, overlay = analyze_yolo(image, confidence)
else:
    steps, markers, overlay = analyze(image, threshold, dark_background, window, min_dist)
    masks = [markers == label for label in np.unique(markers[markers > 1])]
df = measure(masks, scale)

left, right = st.columns(2)
left.image(image, channels="BGR", caption="Original")
right.image(overlay, channels="BGR", caption="Detected particles")

if df.empty:
    st.warning("No particles found. Change the settings in the sidebar.")
    st.stop()

d = df["Diameter (µm)"]
values = [len(df), d.mean(), *np.percentile(d, [10, 50, 90])]
names = ["Particles", "Average (µm)", "D10 (µm)", "D50 (µm)", "D90 (µm)"]
for column, name, value in zip(st.columns(5), names, values):
    column.metric(name, len(df) if name == "Particles" else f"{value:.2f}")

histogram = px.histogram(df, x="Diameter (µm)", nbins=10, title="Size distribution")
for name, value, color in zip(["D10", "D50", "D90"], values[2:], ["blue", "green", "red"]):
    histogram.add_vline(x=value, line_dash="dash", line_color=color, annotation_text=name)
left, right = st.columns(2)
left.plotly_chart(histogram)
right.plotly_chart(px.ecdf(df, x="Diameter (µm)", ecdfnorm="percent",
                           title="Cumulative curve"))

st.subheader("Measurements")
st.dataframe(df, hide_index=True)
st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8-sig"),
                   "particle_measurements.csv", "text/csv")

if steps:
    with st.expander("Processing steps"):
        columns = st.columns(3)
        for i, (name, step) in enumerate(steps.items()):
            columns[i % 3].image(step, caption=name)

