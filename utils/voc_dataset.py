"""
Shared PyTorch Dataset for the RDD2022 Czech VOC-XML annotations.
Used by the Faster R-CNN and SSD-MobileNet training scripts (both are
torchvision detection models and expect the same target dict format:
{"boxes": FloatTensor[N,4], "labels": Int64Tensor[N]}).
"""
import os
import xml.etree.ElementTree as ET
import torch
from PIL import Image
from torch.utils.data import Dataset

CLASSES = ["__background__", "D00", "D10", "D20", "D40"]  # index 0 reserved for background (torchvision convention)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


class RDDVocDataset(Dataset):
    def __init__(self, images_dir, annotations_dir, stems, transforms=None):
        self.images_dir = images_dir
        self.annotations_dir = annotations_dir
        self.stems = stems
        self.transforms = transforms

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        stem = self.stems[idx]
        img_path = os.path.join(self.images_dir, f"{stem}.jpg")
        ann_path = os.path.join(self.annotations_dir, f"{stem}.xml")

        img = Image.open(img_path).convert("RGB")
        tree = ET.parse(ann_path)
        root = tree.getroot()

        boxes, labels = [], []
        for obj in root.findall("object"):
            name = obj.find("name").text.strip()
            if name not in CLASS_TO_IDX:
                continue
            bb = obj.find("bndbox")
            xmin, ymin = float(bb.find("xmin").text), float(bb.find("ymin").text)
            xmax, ymax = float(bb.find("xmax").text), float(bb.find("ymax").text)
            if xmax <= xmin or ymax <= ymin:
                continue
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(CLASS_TO_IDX[name])

        if len(boxes) == 0:
            # torchvision detection models require at least an empty tensor of correct shape
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
            labels_t = torch.as_tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([idx]),
        }

        if self.transforms:
            img, target = self.transforms(img, target)
        return img, target


def collate_fn(batch):
    return tuple(zip(*batch))


def load_split_stems(split_txt_or_dir):
    """Helper: given a directory of YOLO-format label files (already split
    into train/val by preprocessing/03_convert_and_split.py), return the
    list of file stems for that split."""
    return [os.path.splitext(f)[0] for f in os.listdir(split_txt_or_dir) if f.endswith(".txt")]
