"""Shared full-field-of-view image canvas and dense-prediction coordinates."""

from dataclasses import dataclass
from typing import Sequence

from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import pil_to_tensor


@dataclass(frozen=True)
class LetterboxTransform:
    original_hw: tuple[int, int]
    canvas_hw: tuple[int, int]
    resized_hw: tuple[int, int]
    top: int
    left: int

    @classmethod
    def from_size(cls, original_hw, canvas_hw=(336, 448)):
        height, width = original_hw
        canvas_h, canvas_w = canvas_hw
        if min(height, width, canvas_h, canvas_w) <= 0:
            raise ValueError("Image and canvas dimensions must be positive")
        scale = min(canvas_h / height, canvas_w / width)
        resized_h = max(1, min(canvas_h, round(height * scale)))
        resized_w = max(1, min(canvas_w, round(width * scale)))
        return cls(
            tuple(original_hw), tuple(canvas_hw), (resized_h, resized_w),
            (canvas_h - resized_h) // 2, (canvas_w - resized_w) // 2,
        )

    def crop(self, prediction: torch.Tensor) -> torch.Tensor:
        if tuple(prediction.shape[-2:]) != self.canvas_hw:
            raise ValueError(
                f"Prediction grid {tuple(prediction.shape[-2:])} differs from "
                f"image canvas {self.canvas_hw}"
            )
        height, width = self.resized_hw
        return prediction[..., self.top:self.top + height, self.left:self.left + width]


def load_letterboxed_images(filelist, *, canvas_hw=(336, 448), device="cpu"):
    """Return [1,N,3,H,W] RGB and one exact content rectangle per frame."""
    if not filelist:
        raise ValueError("Cannot letterbox an empty image sequence")
    tensors, transforms = [], []
    for filename in filelist:
        with Image.open(filename) as image:
            transform = LetterboxTransform.from_size(
                (image.height, image.width), canvas_hw
            )
            height, width = transform.resized_hw
            image = image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            rgb = pil_to_tensor(image).float().div_(255.0)
        canvas_h, canvas_w = transform.canvas_hw
        tensors.append(F.pad(rgb, (
            transform.left, canvas_w - width - transform.left,
            transform.top, canvas_h - height - transform.top,
        )))
        transforms.append(transform)
    return torch.stack(tensors).unsqueeze(0).to(device), transforms


def restore_dense_predictions(
    predictions: torch.Tensor,
    transforms: Sequence[LetterboxTransform],
    output_size: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Remove padding from [N,C,H,W] maps before any GT-grid interpolation.

    Values (depth, confidence or world XYZ) are not scaled: only their pixel
    grid changes. The depth evaluator subsequently resizes to its GT grid.
    """
    if predictions.ndim != 4 or predictions.shape[0] != len(transforms) or not transforms:
        raise ValueError("Expected [N,C,H,W] predictions and N image transforms")
    if output_size is None:
        output_size = transforms[0].resized_hw
    restored = []
    for frame, transform in zip(predictions, transforms):
        content = transform.crop(frame).unsqueeze(0)
        if tuple(content.shape[-2:]) != tuple(output_size):
            content = F.interpolate(
                content, output_size, mode="bilinear", align_corners=False, antialias=True
            )
        restored.append(content)
    return torch.cat(restored, dim=0)
