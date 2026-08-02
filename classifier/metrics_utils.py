"""
Metrics computation + plot generation for the Road Safety Classifier.
Every number here comes from sklearn on real predictions vs real labels --
nothing is hand-picked or invented. If a run produces mediocre metrics
(e.g. a tiny dataset), that's what gets written to metrics.json; this
module has no notion of a "target" score to hit.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")  # headless-safe: no display needed to save PNGs
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
)

CLASS_NAMES = ["SAFE", "UNSAFE"]


def compute_classification_metrics(y_true, y_pred, y_prob_unsafe) -> dict:
    """y_prob_unsafe: predicted probability of the UNSAFE (positive) class,
    used for the ROC curve/AUC."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }
    fpr, tpr, _ = roc_curve(y_true, y_prob_unsafe)
    metrics["roc_auc"] = float(auc(fpr, tpr))
    return metrics, (fpr, tpr)


def save_confusion_matrix_plot(y_true, y_pred, out_path: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticks([0, 1]); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Road Safety Classifier -- Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_roc_curve_plot(fpr, tpr, roc_auc: float, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Road Safety Classifier -- ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_training_plot(history: dict, out_path: str) -> None:
    """history: dict with lists 'train_loss','val_loss','train_acc','val_acc'."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss"); axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train Acc")
    axes[1].plot(epochs, history["val_acc"], label="Val Acc")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy"); axes[1].legend()

    fig.suptitle("Road Safety Classifier -- Training Curves")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_classification_report_txt(y_true, y_pred, out_path: str) -> None:
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0)
    with open(out_path, "w") as f:
        f.write(report)


def save_json(data: dict, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2, default=float)
