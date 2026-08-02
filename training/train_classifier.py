"""
Train the Road Safety (SAFE/UNSAFE) classifier.

This is a genuine training run, not a stub -- it downloads/loads real
pretrained torchvision weights, trains on your real images, and reports
whatever metrics that run actually produces. If your dataset is small,
expect modest numbers; this script does not fabricate or round up
anything (same rule as the rest of this project -- see docs/LIMITATIONS.md
and docs/CLASSIFIER.md).

Usage:
    python training/train_classifier.py \\
        --images-dir /path/to/rdd2022/images \\
        --labels-dir /path/to/rdd2022/yolo_labels \\
        --arch mobilenet_v3_small \\
        --epochs 30

    # Or sweep all 5 supported architectures and keep whichever gets the
    # best validation accuracy (spec: "Choose the architecture that gives
    # the best validation accuracy"). Much slower -- trains every arch.
    python training/train_classifier.py --images-dir ... --labels-dir ... --arch auto

Labels are derived automatically from your existing YOLO annotation .txt
files (image with 0 boxes -> SAFE, >=1 box -> UNSAFE) -- see
classifier/dataset.py for exactly how, and its docstring for the caveat
that this ties classifier quality to annotation completeness.

Outputs (auto-created if missing):
    models/road_safety_classifier.pt   -- primary artifact, load this one
    models/road_safety_classifier.h5   -- see classifier/h5_io.py docstring
    history/history.json
    metrics/metrics.json
    metrics/classification_report.txt
    plots/confusion_matrix.png
    plots/training_plot.png
    plots/roc_curve.png
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from classifier.architectures import SUPPORTED_ARCHS, DEFAULT_ARCH, build_model, set_backbone_frozen
from classifier.dataset import scan_samples, stratified_split, class_weights, RoadSafetyDataset
from classifier.early_stopping import EarlyStopping
from classifier.h5_io import save_state_dict_as_h5
from classifier import metrics_utils


def parse_args():
    p = argparse.ArgumentParser(description="Train the Road Safety SAFE/UNSAFE classifier.")
    p.add_argument("--images-dir", required=True, help="Directory of road images.")
    p.add_argument("--labels-dir", required=True, help="Directory of matching YOLO label .txt files.")
    p.add_argument("--arch", default=DEFAULT_ARCH, choices=list(SUPPORTED_ARCHS) + ["auto"],
                    help="Architecture to train, or 'auto' to sweep all supported ones "
                         "and keep whichever gets the best validation accuracy.")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--freeze-epochs", type=int, default=5,
                    help="Train only the classification head for this many epochs "
                         "before unfreezing the backbone for fine-tuning.")
    p.add_argument("--patience", type=int, default=7, help="Early stopping patience (epochs).")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true",
                    help="Train from random init instead of ImageNet weights "
                         "(use this if there's no internet access for the weight download).")
    p.add_argument("--output-root", default=".", help="Project root -- models/, history/, "
                                                        "metrics/, plots/ are created under here.")
    return p.parse_args()


def _run_one_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, total_correct, total_n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            total_correct += (outputs.argmax(dim=1) == labels).sum().item()
            total_n += images.size(0)
    return total_loss / max(total_n, 1), total_correct / max(total_n, 1)


def train_one_architecture(arch: str, args, train_ds, val_ds, class_w, device):
    """Full train+fine-tune+early-stopping run for a single architecture.
    Returns (model, history, best_val_acc)."""
    pretrained = not args.no_pretrained
    try:
        model = build_model(arch, num_classes=2, pretrained=pretrained).to(device)
    except Exception as e:
        if pretrained:
            print(f"[{arch}] Pretrained weight download failed ({e}); "
                  f"falling back to random initialization instead of crashing.")
            model = build_model(arch, num_classes=2, pretrained=False).to(device)
        else:
            raise

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    weight_tensor = torch.tensor(class_w, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                                            patience=max(2, args.patience // 2))
    early_stopping = EarlyStopping(patience=args.patience)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}

    set_backbone_frozen(model, arch, frozen=True)
    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_epochs + 1:
            set_backbone_frozen(model, arch, frozen=False)
            print(f"[{arch}] Epoch {epoch}: unfreezing backbone for fine-tuning.")

        train_loss, train_acc = _run_one_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = _run_one_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        print(f"[{arch}] epoch {epoch}/{args.epochs} "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if early_stopping.step(val_loss, epoch, model):
            print(f"[{arch}] Early stopping at epoch {epoch} "
                  f"(best val_loss={early_stopping.best_loss:.4f} at epoch {early_stopping.best_epoch}).")
            break

    early_stopping.restore_best(model)
    best_val_acc = history["val_acc"][early_stopping.best_epoch - 1] if early_stopping.best_epoch > 0 else val_acc
    return model, history, best_val_acc


def evaluate_on_test(model, test_ds, device, batch_size):
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    model.eval()
    y_true, y_pred, y_prob_unsafe = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1).cpu().tolist()
            y_true.extend(labels.tolist())
            y_pred.extend(preds)
            y_prob_unsafe.extend(probs[:, 1].cpu().tolist())
    return y_true, y_pred, y_prob_unsafe


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    samples = scan_samples(args.images_dir, args.labels_dir)
    n_safe = sum(1 for s in samples if s.label == 0)
    n_unsafe = sum(1 for s in samples if s.label == 1)
    print(f"Found {len(samples)} images -- {n_safe} SAFE, {n_unsafe} UNSAFE "
          f"(labels derived from YOLO annotations, see classifier/dataset.py).")

    train_samples, val_samples, test_samples = stratified_split(
        samples, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed)
    print(f"Split: {len(train_samples)} train / {len(val_samples)} val / {len(test_samples)} test.")

    class_w = class_weights(train_samples)

    train_ds = RoadSafetyDataset(train_samples, image_size=args.image_size, train=True)
    val_ds = RoadSafetyDataset(val_samples, image_size=args.image_size, train=False)
    test_ds = RoadSafetyDataset(test_samples, image_size=args.image_size, train=False)

    archs_to_try = list(SUPPORTED_ARCHS) if args.arch == "auto" else [args.arch]

    best_result = None  # (arch, model, history, best_val_acc)
    for arch in archs_to_try:
        t0 = time.time()
        model, history, best_val_acc = train_one_architecture(arch, args, train_ds, val_ds, class_w, device)
        elapsed = time.time() - t0
        print(f"[{arch}] finished in {elapsed:.1f}s, best val_acc={best_val_acc:.4f}")
        if best_result is None or best_val_acc > best_result[3]:
            best_result = (arch, model, history, best_val_acc)

    best_arch, best_model, best_history, best_val_acc = best_result
    print(f"\nSelected architecture: {best_arch} (val_acc={best_val_acc:.4f})")

    y_true, y_pred, y_prob_unsafe = evaluate_on_test(best_model, test_ds, device, args.batch_size)
    metrics, (fpr, tpr) = metrics_utils.compute_classification_metrics(y_true, y_pred, y_prob_unsafe)
    metrics["architecture"] = best_arch
    metrics["best_val_accuracy"] = best_val_acc
    metrics["num_train"] = len(train_samples)
    metrics["num_val"] = len(val_samples)
    metrics["num_test"] = len(test_samples)
    metrics["trained_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")

    root = args.output_root
    models_dir = os.path.join(root, "models")
    history_dir = os.path.join(root, "history")
    metrics_dir = os.path.join(root, "metrics")
    plots_dir = os.path.join(root, "plots")
    for d in (models_dir, history_dir, metrics_dir, plots_dir):
        os.makedirs(d, exist_ok=True)

    checkpoint_path = os.path.join(models_dir, "road_safety_classifier.pt")
    torch.save({"architecture": best_arch, "state_dict": best_model.state_dict()}, checkpoint_path)
    save_state_dict_as_h5(best_model.state_dict(), best_arch,
                           os.path.join(models_dir, "road_safety_classifier.h5"))

    metrics_utils.save_json(best_history, os.path.join(history_dir, "history.json"))
    metrics_utils.save_json(metrics, os.path.join(metrics_dir, "metrics.json"))
    metrics_utils.save_classification_report_txt(y_true, y_pred, os.path.join(metrics_dir, "classification_report.txt"))
    metrics_utils.save_confusion_matrix_plot(y_true, y_pred, os.path.join(plots_dir, "confusion_matrix.png"))
    metrics_utils.save_roc_curve_plot(fpr, tpr, metrics["roc_auc"], os.path.join(plots_dir, "roc_curve.png"))
    metrics_utils.save_training_plot(best_history, os.path.join(plots_dir, "training_plot.png"))

    print("\nDone. Test-set metrics from this run:")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved: {checkpoint_path}")


if __name__ == "__main__":
    main()
