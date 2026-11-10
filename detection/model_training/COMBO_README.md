# Scooter and traffic light detector bundle

This bundle uses the original `seg10` checkpoint for classes 0, 1, 3, 4, 5, 6, 7, and 8. It uses the trained `seg10_plus_tl_scooter` checkpoint for scooter (class 2) and traffic light (class 9). Both checkpoints have the same ten-class order.

## Files

- `weights/legacy_seg10.pt`: original model; supplies the eight unchanged classes.
- `weights/targets_scooter_traffic_light.pt`: trained model; supplies scooter and traffic-light detections.
- `infer_combo.py`: combines the detections and returns pixel-space `xyxy` box coordinates.

The bundle contains two model checkpoints. The combination produces one detection list, but it is not a single standard Ultralytics checkpoint. Keep both PT files and the inference script together.

## Python

```python
import cv2
from infer_combo import Combo

detector = Combo(
    "weights/legacy_seg10.pt",
    "weights/targets_scooter_traffic_light.pt",
    imgsz=1280,
    conf=0.25,
)
image = cv2.imread("sample.jpg")
detections = detector(image)
for class_name, confidence, xyxy, state in detections:
    print(class_name, confidence, xyxy)
```

Each detection is `(class_name, confidence, [x1, y1, x2, y2], state)`. Coordinates use the input image's pixel dimensions. `state` is `None` unless an optional signal-state classifier is passed.

## Command line

```bash
python infer_combo.py weights/legacy_seg10.pt weights/targets_scooter_traffic_light.pt sample.jpg --save output
```

For a directory of JPG, JPEG, or PNG images, pass the directory instead of `sample.jpg`. The command saves annotated images and `detections.json` under `output/`.

## Training and evaluation notes

- The original eight classes come from the original checkpoint, so their model weights and predictions remain those of that checkpoint when inference settings are held constant.
- Scooter and traffic-light predictions come from the trained target checkpoint. On the recorded validation runs, box mAP50 was 0.921 on AI Hub 614 scooter, 0.911 on the Roboflow scooter set, 0.725 on AI Hub 188 traffic lights, and 0.964 on the Roboflow traffic-light set.
- The AI Hub 614 scooter labels include the rider, while the original and Roboflow scooter labels generally cover the scooter device. This is a box-definition difference to consider when interpreting coordinates.
- To continue training target classes, train the target checkpoint separately and replace its PT in the bundle after validation. The two-model bundle itself is not a standard single-model input to `YOLO(...).train()`.
