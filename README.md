# Real-Time Particle Size Analyzer

Segments particles in microscope images, measures their size and shows the size distribution on a Streamlit dashboard.

**Live app:** https://particle-size-analyzer-a9m74gg2mqt9jwice74xvk.streamlit.app/

## Features

- YOLOv8n-seg and OpenCV watershed segmentation
- Image upload, or analysis of a chosen video frame
- Pixel-to-micron calibration
- Equivalent diameter, area and aspect ratio for each particle
- Size histogram with D10, D50, D90, and a cumulative curve
- CSV export

## How it works

1. **Segmentation:** YOLOv8 predicts one mask per particle. Watershed uses thresholding, a distance transform and markers.
2. **Measurement:** area is the number of mask pixels. Equivalent diameter is `2 * sqrt(area / pi)`.
3. **Calibration:** length is multiplied by microns per pixel, and area by its square.

## Dataset and training

[EMPS](https://github.com/by256/emps) electron microscopy dataset: 379 training, 66 validation and 20 test images. YOLOv8n-seg was fine-tuned from pretrained weights on Google Colab (T4 GPU, image size 640, up to 100 epochs, patience 20).

## Results

Tested on 20 images not used for training. A detection is correct when IoU is above 0.5. Values are averages per image, with the bottom 8% (scale bar) removed.

| Method      | Precision | Recall | Mean IoU (matched) |
|-------------|-----------|--------|--------------------|
| Watershed   | 0.20      | 0.21   | 0.26               |
| YOLOv8n-seg | 0.91      | 0.96   | 0.90               |

The watershed settings were tuned on a single image, which partly explains its low scores.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- The microns-per-pixel value must be entered by hand from the image's scale bar. The default 0.5 is only a placeholder.
- Video is analyzed one selected frame at a time, not as a live stream.
- Heavily hidden particles can be missed or merged.
- The model was trained on electron microscopy images, so other image types may give poor results.
- Particles cut off at the image edge are measured as smaller than they are.