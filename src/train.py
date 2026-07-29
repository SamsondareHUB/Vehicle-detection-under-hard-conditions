"""
train.py

Fine-tunes a YOLOv8 model on the prepared DAWN dataset.

Usage:
    python src/train.py --data configs/dawn.yaml --epochs 100 --imgsz 640 --model yolov8n.pt

For a personal/laptop GPU with limited VRAM, if you hit CUDA out-of-memory:
    python src/train.py --data configs/dawn.yaml --batch 8 --imgsz 512
"""

import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, default="configs/dawn.yaml", help="Path to dataset YAML")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Base model to fine-tune from")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience (epochs)")
    parser.add_argument("--device", type=str, default="", help="'' = auto-detect, or e.g. '0' / 'cpu'")
    parser.add_argument("--project", type=str, default="runs/detect")
    parser.add_argument("--name", type=str, default="train")
    args = parser.parse_args()

    model = YOLO(args.model)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device or None,
        project=args.project,
        name=args.name,
        # Adverse-weather-relevant augmentations: these help the model
        # generalize a bit further into low-contrast / low-light conditions
        # even before you add any dedicated hard-condition augmentation.
        hsv_v=0.5,       # brightness jitter
        hsv_s=0.6,       # saturation jitter (fog/snow desaturate scenes)
        degrees=5.0,     # small rotations (camera tilt tolerance)
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
    )

    print(f"\nTraining complete. Best weights saved under {args.project}/{args.name}/weights/best.pt")


if __name__ == "__main__":
    main()
