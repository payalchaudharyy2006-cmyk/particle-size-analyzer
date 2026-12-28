## Results

Tested on 20 EMPS images that were not used to train YOLOv8. A detection counts as correct when IoU is above 0.5. Values are averages per image, with the bottom 8% of each image (scale bar) removed.

| Method      | Precision | Recall | Mean IoU (matched) |
|-------------|-----------|--------|--------------------|
| Watershed   | 0.20      | 0.21   | 0.26               |
| YOLOv8n-seg | 0.91      | 0.96   | 0.90               |

Note: the watershed settings were tuned on a single image, which partly explains its low scores on other images.
Dataset: EMPS (github.com/by256/emps)