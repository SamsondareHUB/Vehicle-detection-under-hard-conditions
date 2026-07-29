"""
inference.py

Runs a trained YOLOv8 model on a single image, a folder of images, or a
video, and saves annotated output.

Usage:
    python src/inference.py --weights runs/detect/train/weights/best.pt \
                             --source path/to/image_or_folder_or_video \
                             --out predictions/ \
                             --conf 0.25
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--source", type=str, required=True, help="Image, folder, or video path")
    parser.add_argument("--out", type=str, default="predictions")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    model = YOLO(args.weights)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        save=True,
        project=str(out_dir.parent) if out_dir.parent != Path(".") else "predictions_root",
        name=out_dir.name,
        exist_ok=True,
    )

    for r in results:
        n_detections = len(r.boxes)
        print(f"{Path(r.path).name}: {n_detections} detection(s)")

    print(f"\nAnnotated output saved under {out_dir}/")


if __name__ == "__main__":
    main()
