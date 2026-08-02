"""
Train an SSDLite (MobileNetV3-Large backbone, torchvision) on RDD2022 Czech.
This is the lightweight model, well suited for edge/embedded deployment
in a real ADAS box (matches the "Embedded Systems Engineer" requirement).

Requires: pip install torch torchvision (could NOT be executed in the
build sandbox -- see docs/LIMITATIONS.md)

Usage:
    python training/train_ssd_mobilenet.py --epochs 30 --batch 8
"""
import argparse
import os
import sys
import time
import torch
import torchvision
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.voc_dataset import RDDVocDataset, CLASSES, collate_fn, load_split_stems


def get_model(num_classes):
    model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(
        weights=None, weights_backbone="DEFAULT", num_classes=num_classes
    )
    return model


def simple_transform(img, target):
    img = torchvision.transforms.functional.to_tensor(img)
    return img, target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", default="datasets/Czech/train/images")
    parser.add_argument("--ann-dir", default="datasets/Czech/train/annotations/xmls")
    parser.add_argument("--yolo-labels-root", default="datasets/yolo_format/labels")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    train_stems = load_split_stems(os.path.join(args.yolo_labels_root, "train"))
    val_stems = load_split_stems(os.path.join(args.yolo_labels_root, "val"))

    train_ds = RDDVocDataset(args.images_dir, args.ann_dir, train_stems, transforms=simple_transform)
    val_ds = RDDVocDataset(args.images_dir, args.ann_dir, val_stems, transforms=simple_transform)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                               collate_fn=collate_fn, num_workers=2)

    device = torch.device(args.device)
    model = get_model(num_classes=len(CLASSES)).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs("outputs/runs/ssd_mobilenet", exist_ok=True)
    log_path = "outputs/runs/ssd_mobilenet/training_metrics.csv"
    with open(log_path, "w") as f:
        f.write("epoch,train_loss,epoch_time_sec\n")

    best_loss = float("inf")
    os.makedirs("weights", exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        epoch_loss = 0.0
        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            epoch_loss += losses.item()

        lr_scheduler.step()
        avg_loss = epoch_loss / max(len(train_loader), 1)
        elapsed = time.time() - t0
        print(f"Epoch {epoch+1}/{args.epochs}  loss={avg_loss:.4f}  time={elapsed:.1f}s")

        with open(log_path, "a") as f:
            f.write(f"{epoch+1},{avg_loss:.4f},{elapsed:.1f}\n")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), "weights/ssd_mobilenet_best.pt")

    print(f"Training complete. Best weights saved to weights/ssd_mobilenet_best.pt (loss={best_loss:.4f})")


if __name__ == "__main__":
    main()
