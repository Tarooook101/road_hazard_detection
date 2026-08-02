"""
Transfer-learning architectures for the Road Safety Classifier.

All five architectures the spec asked for are supported via
torchvision.models, each with its final classification head replaced for
2-class (SAFE/UNSAFE) output. Pretrained ImageNet weights are downloaded
by torchvision on first use of a given architecture -- this requires
internet access once; if it's unavailable, pass pretrained=False to train
from random initialization instead of crashing (see train_one_architecture
in training/train_classifier.py for how that fallback is handled).
"""
import torch.nn as nn
from torchvision import models

SUPPORTED_ARCHS = (
    "mobilenet_v3_small",
    "mobilenet_v3_large",
    "efficientnet_b0",
    "efficientnet_b3",
    "resnet18",
    "resnet50",
)

# Recommended default: MobileNetV3-Small is the lightest of the five, which
# matters both because the spec says "should work even if the available
# dataset is small" (fewer params -> less prone to overfitting a small
# dataset) and because it needs to run fast enough for the live-camera
# path later.
DEFAULT_ARCH = "mobilenet_v3_small"


def build_model(arch: str, num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"Unknown architecture '{arch}'. Choose one of {SUPPORTED_ARCHS}.")

    weights_arg = "DEFAULT" if pretrained else None

    if arch == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=weights_arg)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif arch == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=weights_arg)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights_arg)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif arch == "efficientnet_b3":
        model = models.efficientnet_b3(weights=weights_arg)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif arch == "resnet18":
        model = models.resnet18(weights=weights_arg)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "resnet50":
        model = models.resnet50(weights=weights_arg)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model


def head_param_names(arch: str):
    """Names of the final classification-head parameters for a given arch
    -- these stay trainable even while the backbone is frozen (see
    set_backbone_frozen). torchvision consistently names these
    'classifier.*' (MobileNet/EfficientNet) or 'fc.*' (ResNet)."""
    if arch.startswith("resnet"):
        return ("fc",)
    return ("classifier",)


def set_backbone_frozen(model: nn.Module, arch: str, frozen: bool) -> None:
    """Freeze/unfreeze every parameter except the classification head.

    Used for the two-stage fine-tuning schedule: train only the new head
    for the first `--freeze-epochs` epochs (fast, avoids destroying
    pretrained features on a small dataset), then unfreeze everything and
    fine-tune end-to-end at a low learning rate for the remaining epochs.
    """
    head_prefixes = head_param_names(arch)
    for name, param in model.named_parameters():
        is_head = any(name.startswith(prefix) for prefix in head_prefixes)
        param.requires_grad = True if is_head else (not frozen)
