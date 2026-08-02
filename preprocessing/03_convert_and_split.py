"""
Phase 4 - Data Preprocessing
Converts RDD2022 Czech Pascal-VOC XML annotations into YOLO .txt format,
and creates a real, reproducible train/val split.

IMPORTANT (transparency note):
The official RDD2022 "test" split ships WITHOUT ground-truth annotations
(it's the held-out set used for the ATR/CRDDC leaderboard). We do not
invent labels for it. Instead we split the 2,829 LABELED training images
ourselves into train/val so that real, honest metrics (mAP, precision,
recall, etc.) can be computed. The original unlabeled test/ folder is kept
separate and only used later for qualitative (no-metric) inference demos.
"""
import os, random, shutil, xml.etree.ElementTree as ET
import json

random.seed(42)

BASE = "datasets/Czech"
TRAIN_IMG_DIR = f"{BASE}/train/images"
TRAIN_ANN_DIR = f"{BASE}/train/annotations/xmls"
OUT_ROOT = "datasets/yolo_format"

CLASSES = ["D00", "D10", "D20", "D40"]  # longitudinal crack, transverse crack, alligator crack, pothole
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

VAL_FRACTION = 0.15

def voc_to_yolo_line(cls_id, xmin, ymin, xmax, ymax, img_w, img_h):
    x_center = ((xmin + xmax) / 2) / img_w
    y_center = ((ymin + ymax) / 2) / img_h
    w = (xmax - xmin) / img_w
    h = (ymax - ymin) / img_h
    return f"{cls_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}"

def main():
    ann_files = sorted(os.listdir(TRAIN_ANN_DIR))
    stems = [os.path.splitext(f)[0] for f in ann_files]
    random.shuffle(stems)

    n_val = int(len(stems) * VAL_FRACTION)
    val_stems = set(stems[:n_val])
    train_stems = set(stems[n_val:])

    stats = {"train": {}, "val": {}}
    dropped_boxes = 0
    kept_boxes = 0

    for split_name, split_stems in [("train", train_stems), ("val", val_stems)]:
        img_out = f"{OUT_ROOT}/images/{split_name}"
        lbl_out = f"{OUT_ROOT}/labels/{split_name}"
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)
        class_counter = {c: 0 for c in CLASSES}

        for stem in split_stems:
            xml_path = f"{TRAIN_ANN_DIR}/{stem}.xml"
            img_path_src = f"{TRAIN_IMG_DIR}/{stem}.jpg"
            if not os.path.exists(img_path_src):
                continue

            tree = ET.parse(xml_path)
            root = tree.getroot()
            size_el = root.find("size")
            img_w = int(size_el.find("width").text)
            img_h = int(size_el.find("height").text)

            lines = []
            for obj in root.findall("object"):
                name = obj.find("name").text.strip()
                if name not in CLASS_TO_ID:
                    dropped_boxes += 1  # class outside our 4 target classes (none expected in Czech subset)
                    continue
                bb = obj.find("bndbox")
                xmin, ymin = float(bb.find("xmin").text), float(bb.find("ymin").text)
                xmax, ymax = float(bb.find("xmax").text), float(bb.find("ymax").text)
                # sanity check the box
                if xmax <= xmin or ymax <= ymin or xmin < 0 or ymin < 0 or xmax > img_w or ymax > img_h:
                    dropped_boxes += 1
                    continue
                lines.append(voc_to_yolo_line(CLASS_TO_ID[name], xmin, ymin, xmax, ymax, img_w, img_h))
                class_counter[name] += 1
                kept_boxes += 1

            shutil.copyfile(img_path_src, f"{img_out}/{stem}.jpg")
            with open(f"{lbl_out}/{stem}.txt", "w") as f:
                f.write("\n".join(lines))  # empty file for background images -> valid YOLO negative sample

        stats[split_name] = {
            "num_images": len(split_stems),
            "class_counts": class_counter,
        }

    # data.yaml for YOLO training
    yaml_content = f"""# Auto-generated from real RDD2022 Czech data (preprocessing/03_convert_and_split.py)
path: {os.path.abspath(OUT_ROOT)}
train: images/train
val: images/val
nc: {len(CLASSES)}
names: {CLASSES}
"""
    with open(f"{OUT_ROOT}/data.yaml", "w") as f:
        f.write(yaml_content)

    summary = {
        "val_fraction": VAL_FRACTION,
        "seed": 42,
        "kept_boxes": kept_boxes,
        "dropped_boxes_out_of_scope_or_invalid": dropped_boxes,
        "splits": stats,
        "note": "Original RDD2022 test/ split (709 images) has NO ground truth and is NOT used for metrics.",
    }
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/preprocessing_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    from collections import Counter
    main()
