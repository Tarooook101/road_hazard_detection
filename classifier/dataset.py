"""
Builds the SAFE/UNSAFE dataset from data that already exists in this
project -- there is no separate hand-labeled safe/unsafe dataset anywhere,
so labels are derived automatically from the existing YOLO damage
annotations (per the user's choice):

    image has 0 damage boxes annotated  -> label 0 (SAFE)
    image has >=1 damage box annotated  -> label 1 (UNSAFE)

This means classifier quality is bounded by how representative "zero
annotated boxes" actually is of a genuinely safe road (an unlabeled or
under-annotated image would look identical to a truly safe one) -- see
docs/CLASSIFIER.md for that caveat. It also means this dataset can only be
built once real images exist alongside the YOLO label .txt files (this
project's bundled datasets/yolo_format/ has label files but no images yet
-- point --images-dir at wherever the actual RDD2022 (or other) images
live on your machine).
"""
import os
import random
from dataclasses import dataclass
from typing import List, Tuple

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class Sample:
    image_path: str
    label: int  # 0 = SAFE, 1 = UNSAFE


def _label_from_annotation(label_path: str) -> int:
    """A YOLO label file with no lines (or that doesn't exist) means no
    damage was annotated in that image -> SAFE. Any non-empty label file
    -> UNSAFE. Blank lines/whitespace-only files count as SAFE too."""
    if not os.path.exists(label_path):
        return 0
    with open(label_path, "r") as f:
        for line in f:
            if line.strip():
                return 1
    return 0


def scan_samples(images_dir: str, labels_dir: str) -> List[Sample]:
    """Walks images_dir, matches each image to labels_dir/<stem>.txt by
    filename stem, and derives its SAFE/UNSAFE label."""
    samples = []
    for fname in sorted(os.listdir(images_dir)):
        stem, ext = os.path.splitext(fname)
        if ext.lower() not in IMAGE_EXTENSIONS:
            continue
        image_path = os.path.join(images_dir, fname)
        label_path = os.path.join(labels_dir, f"{stem}.txt")
        label = _label_from_annotation(label_path)
        samples.append(Sample(image_path=image_path, label=label))

    if not samples:
        raise FileNotFoundError(
            f"No images found in '{images_dir}'. This module needs real image "
            f"files (.jpg/.jpeg/.png/.bmp) alongside the YOLO label .txt files "
            f"in '{labels_dir}' -- it cannot train on labels alone."
        )
    return samples


def stratified_split(samples: List[Sample], val_frac: float = 0.15, test_frac: float = 0.15,
                      seed: int = 42) -> Tuple[List[Sample], List[Sample], List[Sample]]:
    """Splits samples into train/val/test, preserving the SAFE:UNSAFE ratio
    in each split (stratified) so a small dataset doesn't end up with e.g.
    zero UNSAFE examples in the validation set by chance."""
    rng = random.Random(seed)
    by_label = {0: [], 1: []}
    for s in samples:
        by_label[s.label].append(s)

    train, val, test = [], [], []
    for label, group in by_label.items():
        group = group[:]
        rng.shuffle(group)
        n = len(group)
        n_val = max(1, int(n * val_frac)) if n > 1 else 0
        n_test = max(1, int(n * test_frac)) if n > 1 else 0
        n_val = min(n_val, n - 1) if n > 1 else 0
        n_test = min(n_test, n - n_val - 1) if n - n_val > 1 else 0

        test.extend(group[:n_test])
        val.extend(group[n_test:n_test + n_val])
        train.extend(group[n_test + n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def class_weights(samples: List[Sample]) -> Tuple[float, float]:
    """Inverse-frequency weights for CrossEntropyLoss(weight=...), so a
    dataset skewed toward mostly-SAFE (or mostly-UNSAFE) images doesn't
    just make the model learn to predict the majority class."""
    n_safe = sum(1 for s in samples if s.label == 0)
    n_unsafe = sum(1 for s in samples if s.label == 1)
    total = n_safe + n_unsafe
    if n_safe == 0 or n_unsafe == 0:
        # Degenerate split -- can't compute a meaningful ratio, weight evenly
        # and let the caller know via the returned counts being unbalanced.
        return (1.0, 1.0)
    w_safe = total / (2.0 * n_safe)
    w_unsafe = total / (2.0 * n_unsafe)
    return (w_safe, w_unsafe)


def build_transforms(image_size: int, train: bool):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
            transforms.RandomRotation(degrees=7),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class RoadSafetyDataset(Dataset):
    """Standard torch Dataset over a list of Sample. Augmentation is only
    ever applied when `train=True` -- val/test always see the same
    deterministic center-crop preprocessing so metrics are reproducible."""

    def __init__(self, samples: List[Sample], image_size: int = 224, train: bool = False):
        self.samples = samples
        self.transform = build_transforms(image_size, train=train)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample.image_path).convert("RGB")
        image = self.transform(image)
        return image, sample.label
