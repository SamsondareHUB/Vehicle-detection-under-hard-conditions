"""
prepare_dawn.py

Converts the raw DAWN dataset (images + PASCAL VOC .xml annotations, split
across Fog/Rain/Snow/Sand folders) into a YOLO-format dataset with a
stratified train/val/test split by weather condition.

Usage:
    python data/prepare_dawn.py --raw_dir raw_data --out_dir dataset

Expected raw_dir layout (folder names are case-insensitive, order doesn't
matter, and it will recurse to find them):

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

Output:
    out_dir/
    ├── images/{train,val,test}/*.jpg
    ├── labels/{train,val,test}/*.txt   (YOLO format)
    └── conditions.csv                   (image_filename, weather_condition, split)
"""

import argparse
import csv
import random
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

from tqdm import tqdm

# The class list DAWN is commonly annotated with. If your copy of the
# dataset uses a subset of these, that's fine -- unseen classes are simply
# never written to any label file.
CLASSES = ["car", "bus", "truck", "motorcycle", "bicycle", "person"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

WEATHER_CONDITIONS = ["fog", "rain", "snow", "sand"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def find_weather_folders(raw_dir: Path):
    """Find the Fog/Rain/Snow/Sand folders under raw_dir, however nested."""
    found = {}
    for condition in WEATHER_CONDITIONS:
        matches = [
            p for p in raw_dir.rglob("*")
            if p.is_dir() and p.name.lower() == condition
        ]
        if matches:
            found[condition] = matches[0]
    return found


def find_image_xml_pairs(condition_dir: Path):
    """Within one weather folder, pair each image with its VOC .xml file."""
    xml_files = {p.stem: p for p in condition_dir.rglob("*.xml")}
    pairs = []
    for img_path in condition_dir.rglob("*"):
        if img_path.suffix.lower() in IMAGE_EXTENSIONS:
            xml_path = xml_files.get(img_path.stem)
            if xml_path is not None:
                pairs.append((img_path, xml_path))
    return pairs


def parse_voc_xml(xml_path: Path):
    """Parse a PASCAL VOC XML file -> (img_width, img_height, list of (class_name, xmin, ymin, xmax, ymax))."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    width = int(float(size.find("width").text))
    height = int(float(size.find("height").text))

    boxes = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip().lower()
        bnd = obj.find("bndbox")
        xmin = float(bnd.find("xmin").text)
        ymin = float(bnd.find("ymin").text)
        xmax = float(bnd.find("xmax").text)
        ymax = float(bnd.find("ymax").text)
        boxes.append((name, xmin, ymin, xmax, ymax))

    return width, height, boxes


def voc_box_to_yolo_line(class_name, xmin, ymin, xmax, ymax, img_w, img_h):
    if class_name not in CLASS_TO_ID:
        return None  # skip classes not in our target list

    x_center = ((xmin + xmax) / 2.0) / img_w
    y_center = ((ymin + ymax) / 2.0) / img_h
    w = (xmax - xmin) / img_w
    h = (ymax - ymin) / img_h

    # Clip to [0, 1] in case of slightly out-of-bounds annotations
    x_center, y_center = min(max(x_center, 0), 1), min(max(y_center, 0), 1)
    w, h = min(max(w, 0), 1), min(max(h, 0), 1)

    class_id = CLASS_TO_ID[class_name]
    return f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}"


def stratified_split(items_by_condition, val_ratio, test_ratio, seed):
    """Split each condition's items independently so every split gets a
    proportional mix of all four weather conditions."""
    rng = random.Random(seed)
    train_items, val_items, test_items = [], [], []

    for condition, items in items_by_condition.items():
        items = items[:]
        rng.shuffle(items)
        n = len(items)
        n_val = round(n * val_ratio)
        n_test = round(n * test_ratio)

        val_items.extend(items[:n_val])
        test_items.extend(items[n_val:n_val + n_test])
        train_items.extend(items[n_val + n_test:])

    return train_items, val_items, test_items


def write_split(split_name, items, out_dir: Path, conditions_csv_rows):
    img_out_dir = out_dir / "images" / split_name
    lbl_out_dir = out_dir / "labels" / split_name
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    for img_path, xml_path, condition in items:
        try:
            img_w, img_h, boxes = parse_voc_xml(xml_path)
        except Exception as e:
            print(f"  [skip] failed to parse {xml_path.name}: {e}")
            continue

        yolo_lines = []
        for class_name, xmin, ymin, xmax, ymax in boxes:
            line = voc_box_to_yolo_line(class_name, xmin, ymin, xmax, ymax, img_w, img_h)
            if line is not None:
                yolo_lines.append(line)

        if not yolo_lines:
            continue  # no annotated objects we care about -> skip image

        dest_img = img_out_dir / img_path.name
        dest_lbl = lbl_out_dir / (img_path.stem + ".txt")

        shutil.copyfile(img_path, dest_img)
        dest_lbl.write_text("\n".join(yolo_lines) + "\n")

        conditions_csv_rows.append((img_path.name, condition, split_name))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw_dir", type=Path, required=True, help="Path to the raw DAWN dataset folder")
    parser.add_argument("--out_dir", type=Path, required=True, help="Where to write the YOLO-format dataset")
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    weather_folders = find_weather_folders(args.raw_dir)
    if not weather_folders:
        raise SystemExit(
            f"Could not find any of {WEATHER_CONDITIONS} as folder names under {args.raw_dir}. "
            "Check that you've pointed --raw_dir at the extracted DAWN dataset."
        )
    print(f"Found weather folders: {list(weather_folders.keys())}")

    items_by_condition = {}
    for condition, folder in weather_folders.items():
        pairs = find_image_xml_pairs(folder)
        items_by_condition[condition] = [(img, xml, condition) for img, xml in pairs]
        print(f"  {condition}: {len(pairs)} image/annotation pairs found")

    total = sum(len(v) for v in items_by_condition.values())
    if total == 0:
        raise SystemExit("No image/annotation pairs found. Check the raw_dir structure against the README.")

    train_items, val_items, test_items = stratified_split(
        items_by_condition, args.val_ratio, args.test_ratio, args.seed
    )
    print(f"Split sizes -> train: {len(train_items)}, val: {len(val_items)}, test: {len(test_items)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    conditions_csv_rows = []

    for split_name, items in [("train", train_items), ("val", val_items), ("test", test_items)]:
        print(f"Writing {split_name} split...")
        write_split(split_name, tqdm(items), args.out_dir, conditions_csv_rows)

    csv_path = args.out_dir / "conditions.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "weather_condition", "split"])
        writer.writerows(conditions_csv_rows)

    print(f"\nDone. Dataset written to {args.out_dir}")
    print(f"Condition lookup written to {csv_path}")
    print("Next: update configs/dawn.yaml if your out_dir differs, then run src/train.py")


if __name__ == "__main__":
    main()
