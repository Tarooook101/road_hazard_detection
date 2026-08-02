"""
MiDaS monocular depth estimation wrapper.

IMPORTANT — read this before trusting a distance number:
MiDaS predicts *relative inverse depth* per pixel (larger value = closer),
not metres. There is no metric scale in a single MiDaS output, and RDD2022
provides no LiDAR/stereo ground truth to learn one. This module is
therefore used only as a *correction signal* on top of the existing
pinhole-geometry distance estimate in utils/severity.py, never as a
standalone metric distance source. See docs/PREDICTION.md for exactly how
the two are fused.

First run requires internet access: torch.hub.load("intel-isl/MiDaS", ...)
downloads pretrained weights (~80MB for MiDaS_small, ~350MB for the
default DPT_Hybrid model) the first time it's called, then caches them in
~/.cache/torch/hub. If the machine running this has no internet on first
use, construction will fail loudly (see below) rather than silently
returning fake depth maps.
"""
import numpy as np


class DepthEstimator:
    """Lazy-loading MiDaS wrapper. Call .estimate(bgr_image) to get a
    per-pixel relative depth map the same H×W as the input image."""

    SUPPORTED_MODELS = ("MiDaS_small", "DPT_Hybrid", "DPT_Large")

    def __init__(self, model_type: str = "MiDaS_small", device: str = None):
        if model_type not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"Unknown MiDaS model_type '{model_type}'. "
                f"Choose one of {self.SUPPORTED_MODELS} "
                f"(MiDaS_small is fastest / recommended for CPU or live video)."
            )
        self.model_type = model_type
        self._model = None
        self._transform = None
        self._device = device
        self.load_error = None  # set if construction fails; caller can check this

        try:
            self._load()
        except Exception as e:  # noqa: BLE001 - we want to catch *any* load failure
            # Fail loudly to the caller via load_error rather than crashing the
            # whole detection pipeline -- callers should check `.is_available`
            # and fall back to pinhole-only distance if depth isn't available,
            # exactly like inference/detector.py does when weights are missing.
            self.load_error = str(e)

    def _load(self):
        import torch

        self._device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = torch.hub.load("intel-isl/MiDaS", self.model_type)
        self._model.to(self._device)
        self._model.eval()

        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        if self.model_type == "MiDaS_small":
            self._transform = midas_transforms.small_transform
        else:
            self._transform = midas_transforms.dpt_transform

    @property
    def is_available(self) -> bool:
        return self._model is not None

    def estimate(self, bgr_image: np.ndarray) -> np.ndarray:
        """bgr_image: HxWx3 BGR array (as read by cv2). Returns an HxW
        float32 array of relative inverse depth (larger = closer). Raises
        RuntimeError if the model failed to load -- callers must check
        `.is_available` first if they want to fall back gracefully instead."""
        if not self.is_available:
            raise RuntimeError(
                f"MiDaS model '{self.model_type}' is not loaded "
                f"(load_error: {self.load_error}). Check internet access for "
                f"the first-run weight download, or construct the detector "
                f"with use_depth=False to skip depth estimation entirely."
            )
        import torch
        import cv2

        h, w = bgr_image.shape[:2]
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        input_batch = self._transform(rgb).to(self._device)

        with torch.no_grad():
            prediction = self._model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        return prediction.cpu().numpy().astype(np.float32)
