import os, xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
from collections import Counter
import cv2
import random

BASE = "datasets/Czech"
train_img_dir = f"{BASE}/train/images"
train_ann_dir = f"{BASE}/train/annotations/xmls"
OUT = "outputs/eda"

CLASS_NAMES = {
    "D00": "Longitudinal Crack",
    "D10": "Transverse Crack",
    "D20": "Alligator Crack",
    "D40": "Pothole",
}
CLASS_COLORS = {
    "D00": (0, 255, 255),
    "D10": (255, 165, 0),
    "D20": (255, 0, 255),
    "D40": (0, 0, 255),
}

class_counts = Counter()
box_areas = []
box_w, box_h = [], []
per_image_objects = {}

for f in sorted(os.listdir(train_ann_dir)):
    tree = ET.parse(os.path.join(train_ann_dir, f))
    root = tree.getroot()
    fname = root.find('filename').text
    objs = []
    for obj in root.findall('object'):
        name = obj.find('name').text.strip()
        bb = obj.find('bndbox')
        xmin, ymin = float(bb.find('xmin').text), float(bb.find('ymin').text)
        xmax, ymax = float(bb.find('xmax').text), float(bb.find('ymax').text)
        class_counts[name] += 1
        box_areas.append((xmax-xmin)*(ymax-ymin))
        box_w.append(xmax-xmin); box_h.append(ymax-ymin)
        objs.append((name, xmin, ymin, xmax, ymax))
    if objs:
        per_image_objects[fname] = objs

# 1. Class distribution bar chart
plt.figure(figsize=(7,5))
labels = [f"{k}\n({CLASS_NAMES[k]})" for k in class_counts.keys()]
plt.bar(labels, class_counts.values(), color=['#3b82f6','#f59e0b','#ef4444','#10b981'])
plt.title("Class Distribution — RDD2022 Czech (train split)")
plt.ylabel("Number of labeled instances")
for i,(k,v) in enumerate(class_counts.items()):
    plt.text(i, v+10, str(v), ha='center')
plt.tight_layout()
plt.savefig(f"{OUT}/class_distribution.png", dpi=150)
plt.close()

# 2. Box area histogram
plt.figure(figsize=(7,5))
plt.hist(box_areas, bins=40, color='#3b82f6', edgecolor='white')
plt.title("Bounding Box Area Distribution (pixels²)")
plt.xlabel("Box area (px²)"); plt.ylabel("Count")
plt.tight_layout()
plt.savefig(f"{OUT}/bbox_area_distribution.png", dpi=150)
plt.close()

# 3. Box width vs height scatter
plt.figure(figsize=(6,6))
plt.scatter(box_w, box_h, s=8, alpha=0.4, color='#ef4444')
plt.title("Bounding Box Width vs Height")
plt.xlabel("Width (px)"); plt.ylabel("Height (px)")
plt.tight_layout()
plt.savefig(f"{OUT}/bbox_width_vs_height.png", dpi=150)
plt.close()

# 4. Objects-per-image distribution
tree_counts = Counter()
for f in sorted(os.listdir(train_ann_dir)):
    tree = ET.parse(os.path.join(train_ann_dir, f))
    n = len(tree.getroot().findall('object'))
    tree_counts[n]+=1
plt.figure(figsize=(7,5))
xs = sorted(tree_counts.keys())
plt.bar([str(x) for x in xs], [tree_counts[x] for x in xs], color='#10b981')
plt.title("Objects per Image")
plt.xlabel("Number of damage instances in image"); plt.ylabel("Number of images")
plt.tight_layout()
plt.savefig(f"{OUT}/objects_per_image.png", dpi=150)
plt.close()

# 5. Sample annotated images grid (real images, real boxes)
random.seed(42)
sample_files = random.sample(list(per_image_objects.keys()), 9)
fig, axes = plt.subplots(3,3, figsize=(12,12))
for ax, fname in zip(axes.flat, sample_files):
    img = cv2.imread(os.path.join(train_img_dir, fname))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    for (cls, xmin, ymin, xmax, ymax) in per_image_objects[fname]:
        color = CLASS_COLORS[cls]
        cv2.rectangle(img, (int(xmin),int(ymin)), (int(xmax),int(ymax)), color, 2)
        cv2.putText(img, cls, (int(xmin), max(int(ymin)-5,10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    ax.imshow(img)
    ax.set_title(fname, fontsize=8)
    ax.axis('off')
plt.suptitle("Sample Annotated Training Images — RDD2022 Czech (real data, real labels)")
plt.tight_layout()
plt.savefig(f"{OUT}/sample_annotations_grid.png", dpi=150)
plt.close()

print("Saved 5 EDA figures to", OUT)
print(os.listdir(OUT))
