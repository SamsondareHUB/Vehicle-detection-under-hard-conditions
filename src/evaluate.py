"""
evaluate.py

Evaluates a trained YOLOv8 model on the held-out test split, both overall
and broken down per weather condition (fog/rain/snow/sand). This
per-condition breakdown is the central result for this project: it shows
exactly which conditions the model struggles with.

Usage:
    python src/evaluate.py --weights runs/detect/train/weights/best.pt \
                            --data configs/dawn.yaml \
                            --conditions dataset/conditions.csv

Produces:
    - Printed table of mAP50 / mAP50-95 per condition
    - results/per_condition_map.png  (bar chart)
    - results/per_condition_map.csv
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO


def build_condition_subset(dataset_root: Path, conditions_csv: Path, split: str, condition: str, tmp_dir: Path):
    """Create a temporary images/labels folder containing only the test
    images belonging to one weather condition, so YOLO's built-in val()
    can be pointed at just that subset."""
    df = pd.read_csv(conditions_csv)
    subset = df[(df["split"] == split) & (df["weather_condition"] == condition)]

    img_dir = tmp_dir / "images"
    lbl_dir = tmp_dir / "labels"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    src_img_dir = dataset_root / "images" / split
    src_lbl_dir = dataset_root / "labels" / split

    count = 0
    for filename in subset["filename"]:
        stem = Path(filename).stem
        src_img = src_img_dir / filename
        src_lbl = src_lbl_dir / f"{stem}.txt"
        if src_img.exists() and src_lbl.exists():
            shutil.copyfile(src_img, img_dir / filename)
            shutil.copyfile(src_lbl, lbl_dir / f"{stem}.txt")
            count += 1

    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=str, required=True, help="Path to trained .pt weights")
    parser.add_argument("--data", type=str, default="configs/dawn.yaml")
    parser.add_argument("--conditions", type=str, default="dataset/conditions.csv")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    conditions_csv = Path(args.conditions)
    df = pd.read_csv(conditions_csv)
    available_conditions = sorted(df[df["split"] == args.split]["weather_condition"].unique())

    dataset_root = Path(args.data).resolve().parent / "dataset"
    # Fall back: read the actual `path:` from the yaml if the above guess is wrong
    import yaml
    with open(args.data) as f:
        data_cfg = yaml.safe_load(f)
    dataset_root = (Path(args.data).parent / data_cfg["path"]).resolve()

    model = YOLO(args.weights)

    print(f"\n=== Overall {args.split} performance ===")
    overall_metrics = model.val(data=args.data, split=args.split)
    overall_map50 = float(overall_metrics.box.map50)
    overall_map = float(overall_metrics.box.map)
    print(f"mAP50: {overall_map50:.4f}  |  mAP50-95: {overall_map:.4f}")

    rows = [{"condition": "overall", "n_images": len(df[df['split'] == args.split]), "mAP50": overall_map50, "mAP50-95": overall_map}]

    tmp_dir = Path("_tmp_condition_subset")
    for condition in available_conditions:
        n = build_condition_subset(dataset_root, conditions_csv, args.split, condition, tmp_dir)
        if n == 0:
            print(f"  [skip] no images found for condition '{condition}'")
            continue

        # Build a throwaway data yaml pointing at just this condition's images
        subset_yaml = tmp_dir / "data.yaml"
        subset_yaml.write_text(
            f"path: {tmp_dir.resolve()}\n"
            f"train: images\n"
            f"val: images\n"
            f"names: {data_cfg['names']}\n"
        )

        print(f"\n=== {condition} ({n} images) ===")
        metrics = model.val(data=str(subset_yaml), split="val")
        map50 = float(metrics.box.map50)
        map5095 = float(metrics.box.map)
        print(f"mAP50: {map50:.4f}  |  mAP50-95: {map5095:.4f}")

        rows.append({"condition": condition, "n_images": n, "mAP50": map50, "mAP50-95": map5095})

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    results_df = pd.DataFrame(rows)
    csv_path = out_dir / "per_condition_map.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\nSaved results table to {csv_path}")
    print(results_df.to_string(index=False))

    # Bar chart
    plot_df = results_df[results_df["condition"] != "overall"]
    if not plot_df.empty:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.bar(plot_df["condition"], plot_df["mAP50"], label="mAP50")
        ax.bar(plot_df["condition"], plot_df["mAP50-95"], alpha=0.6, label="mAP50-95")
        ax.axhline(overall_map50, color="gray", linestyle="--", linewidth=1, label="overall mAP50")
        ax.set_ylabel("mAP")
        ax.set_title("Detection performance by weather condition")
        ax.legend()
        fig.tight_layout()
        plot_path = out_dir / "per_condition_map.png"
        fig.savefig(plot_path, dpi=150)
        print(f"Saved chart to {plot_path}")


if __name__ == "__main__":
    main()
