# Vehicle Detection Under Hard Conditions

Object detection for vehicles (car, bus, truck, motorcycle, bicycle) under
adverse weather — fog, rain, snow, and sandstorms — using the
[DAWN dataset](https://data.mendeley.com/datasets/766ygrbt8y/3) and YOLOv8.

The goal isn't just to train a detector — it's to measure and understand
where detection breaks down under each weather condition, and improve
robustness from there.

## Project structure

```
vehicle-detection-hard-conditions/
├── configs/
│   └── dawn.yaml            # YOLO dataset config (paths + class names)
├── data/
│   └── prepare_dawn.py      # Converts raw DAWN (VOC XML) -> YOLO format, splits train/val/test
├── src/
│   ├── train.py             # Fine-tunes YOLOv8 on the prepared dataset
│   ├── evaluate.py          # Evaluates overall AND per-weather-condition mAP
│   └── inference.py         # Runs the trained model on new images and saves annotated output
├── requirements.txt
└── README.md
```

## 1. Setup

```bash
git clone <your-repo-url>
cd vehicle-detection-hard-conditions
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Get the data

Download DAWN from [Mendeley Data](https://data.mendeley.com/datasets/766ygrbt8y/3)
(or the mirrored version on Kaggle) and unzip it. It should contain four
weather folders (`Fog`, `Rain`, `Snow`, `Sand`), each with images and a
`*_PASCAL_VOC` subfolder of `.xml` annotations.

Place it anywhere, e.g.:

```
raw_data/
├── Fog/
│   ├── *.jpg
│   └── Fog_PASCAL_VOC/*.xml
├── Rain/
│   ├── *.jpg
│   └── Rain_PASCAL_VOC/*.xml
├── Snow/
│   ├── *.jpg
│   └── Snow_PASCAL_VOC/*.xml
└── Sand/
    ├── *.jpg
    └── Sand_PASCAL_VOC/*.xml
```

## 3. Convert to YOLO format + split

```bash
python data/prepare_dawn.py --raw_dir raw_data --out_dir dataset --val_ratio 0.15 --test_ratio 0.15
```

This walks every weather folder, matches each image to its XML annotation,
converts boxes to YOLO's normalized `x_center y_center w h` format, and does
a **stratified split by weather condition** (so train/val/test each contain
a proportional mix of fog/rain/snow/sand — otherwise you could accidentally
train on fog and test only on snow). It also writes `dataset/conditions.csv`,
a lookup table of which weather condition each image belongs to — this is
what makes the per-condition evaluation in step 5 possible.

## 4. Train

```bash
python src/train.py --data configs/dawn.yaml --epochs 100 --imgsz 640 --model yolov8n.pt
```

Notes for a personal/laptop GPU:
- `yolov8n.pt` (nano) is the right starting point — smallest, fastest to iterate on.
- If you hit out-of-memory errors, add `--batch 8` or `--imgsz 512`.
- Training logs, checkpoints, and sample predictions land in `runs/detect/train/`.

## 5. Evaluate — overall and per weather condition

```bash
python src/evaluate.py --weights runs/detect/train/weights/best.pt --data configs/dawn.yaml --conditions dataset/conditions.csv
```

This is the core result of the project: a table and bar chart of mAP@0.5
broken down by fog / rain / snow / sand, so you can point to exactly which
condition the model struggles with most (usually fog and heavy snow, since
they most reduce contrast and edges).

## 6. Run inference on your own images

```bash
python src/inference.py --weights runs/detect/train/weights/best.pt --source path/to/image_or_folder --out predictions/
```

## Suggested next steps (for extending this into something stronger)

- **Augmentation-based robustness**: synthetically add fog/rain/lowlight to
  clear-weather images (e.g. with `albumentations`) as extra training data,
  then re-run step 5 and compare the per-condition mAP shift.
- **Pre-processing baseline**: run a low-light/de-hazing enhancement model
  before detection and see if it helps or hurts.
- **Error analysis**: pull the worst false negatives/positives per condition
  from `runs/detect/val/` and look for patterns (headlight glare, occlusion,
  small/distant vehicles).

## Citation

If you use the DAWN dataset, cite:
> Kenk, M. A., & Hassaballah, M. (2020). DAWN: Vehicle Detection in Adverse
> Weather Nature Dataset. arXiv:2008.05402.
