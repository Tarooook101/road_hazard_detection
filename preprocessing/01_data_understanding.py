import os, hashlib, xml.etree.ElementTree as ET
from PIL import Image
from collections import Counter

BASE = "datasets/Czech"
train_img_dir = f"{BASE}/train/images"
train_ann_dir = f"{BASE}/train/annotations/xmls"
test_img_dir = f"{BASE}/test/images"

train_imgs = sorted(os.listdir(train_img_dir))
train_anns = sorted(os.listdir(train_ann_dir))
test_imgs = sorted(os.listdir(test_img_dir))

print(f"Train images: {len(train_imgs)}")
print(f"Train annotations: {len(train_anns)}")
print(f"Test images (NO annotations provided - official RDD2022 test split is unlabeled): {len(test_imgs)}")

# Check image-annotation pairing
train_img_stems = {os.path.splitext(f)[0] for f in train_imgs}
train_ann_stems = {os.path.splitext(f)[0] for f in train_anns}
missing_ann = train_img_stems - train_ann_stems
missing_img = train_ann_stems - train_img_stems
print(f"Images missing annotation file: {len(missing_ann)}")
print(f"Annotations missing image file: {len(missing_img)}")

# Corrupted image check + resolution stats + duplicate hash check
corrupted = []
resolutions = Counter()
hashes = {}
duplicates = []
sizes_w, sizes_h = [], []

for f in train_imgs:
    path = os.path.join(train_img_dir, f)
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            w, h = im.size
            resolutions[(w,h)] += 1
            sizes_w.append(w); sizes_h.append(h)
        with open(path, 'rb') as fh:
            hv = hashlib.md5(fh.read()).hexdigest()
        if hv in hashes:
            duplicates.append((f, hashes[hv]))
        else:
            hashes[hv] = f
    except Exception as e:
        corrupted.append((f, str(e)))

print(f"Corrupted images: {len(corrupted)}")
for c in corrupted[:10]:
    print("  ", c)
print(f"Exact duplicate images (by MD5): {len(duplicates)}")
print(f"Unique resolutions found: {len(resolutions)}")
for res, cnt in resolutions.most_common(10):
    print(f"   {res}: {cnt} images")

# Annotation parsing: classes, boxes per image, box sizes
class_counts = Counter()
boxes_per_image = []
box_areas = []
box_w_list, box_h_list = [], []
parse_errors = []
images_with_no_objects = 0

for f in train_anns:
    path = os.path.join(train_ann_dir, f)
    try:
        tree = ET.parse(path)
        root = tree.getroot()
        size_el = root.find('size')
        objs = root.findall('object')
        boxes_per_image.append(len(objs))
        if len(objs) == 0:
            images_with_no_objects += 1
        for obj in objs:
            name = obj.find('name').text.strip()
            class_counts[name] += 1
            bb = obj.find('bndbox')
            xmin = float(bb.find('xmin').text); xmax = float(bb.find('xmax').text)
            ymin = float(bb.find('ymin').text); ymax = float(bb.find('ymax').text)
            bw, bh = xmax-xmin, ymax-ymin
            box_w_list.append(bw); box_h_list.append(bh)
            box_areas.append(bw*bh)
    except Exception as e:
        parse_errors.append((f, str(e)))

print(f"\nAnnotation parse errors: {len(parse_errors)}")
print(f"Images with zero labeled objects (background images): {images_with_no_objects}")
print(f"Total labeled objects: {sum(class_counts.values())}")
print("Class distribution:")
for cls, cnt in class_counts.most_common():
    print(f"   {cls}: {cnt}")

import statistics as st
print(f"\nBoxes per image - mean: {st.mean(boxes_per_image):.2f}, median: {st.median(boxes_per_image)}, max: {max(boxes_per_image)}")
print(f"Box width  - mean: {st.mean(box_w_list):.1f}px, median: {st.median(box_w_list):.1f}px, min:{min(box_w_list):.0f}, max:{max(box_w_list):.0f}")
print(f"Box height - mean: {st.mean(box_h_list):.1f}px, median: {st.median(box_h_list):.1f}px, min:{min(box_h_list):.0f}, max:{max(box_h_list):.0f}")
print(f"Image sizes - width mean:{st.mean(sizes_w):.0f} height mean:{st.mean(sizes_h):.0f}")

# Save machine-readable summary
import json
summary = {
    "train_images": len(train_imgs),
    "train_annotations": len(train_anns),
    "test_images_unlabeled": len(test_imgs),
    "missing_annotation_for_image": len(missing_ann),
    "missing_image_for_annotation": len(missing_img),
    "corrupted_images": len(corrupted),
    "duplicate_images": len(duplicates),
    "unique_resolutions": {f"{k[0]}x{k[1]}": v for k,v in resolutions.items()},
    "class_distribution": dict(class_counts),
    "images_with_no_objects": images_with_no_objects,
    "total_labeled_objects": sum(class_counts.values()),
    "boxes_per_image_mean": st.mean(boxes_per_image),
    "box_width_mean_px": st.mean(box_w_list),
    "box_height_mean_px": st.mean(box_h_list),
}
os.makedirs("outputs", exist_ok=True)
with open("outputs/dataset_summary.json","w") as f:
    json.dump(summary, f, indent=2)
print("\nSaved outputs/dataset_summary.json")
