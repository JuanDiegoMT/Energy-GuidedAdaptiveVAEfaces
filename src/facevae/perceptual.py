"""Perceptual distance on frozen CNN features (LPIPS-style, without learned channel weights).

For each feature level l: unit-normalise every feature vector over channels, take the squared difference,
sum over channels, mean over positions. The distance is the mean over levels. Shapes: [B,3,H,W] x2 -> [B].
This is a training regulariser, not a likelihood: the fine-tuned decoder is no longer a pure ELBO model.
"""
from __future__ import annotations

import torch
from torch import nn


def vgg16_features() -> list[nn.Sequential]:
    """relu1_2, relu2_2 and relu3_3 stages of torchvision VGG16 (ImageNet weights, 528 MB, hash-checked)."""
    from torchvision.models import VGG16_Weights, vgg16
    f = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
    return [f[:4], f[4:9], f[9:16]]


class PerceptualLoss(nn.Module):
    def __init__(self, stages: list[nn.Module]):
        super().__init__()
        self.stages = nn.ModuleList(stages).eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _features(self, x):
        h, out = (x - self.mean) / self.std, []
        for s in self.stages:
            h = s(h)
            out.append(h / (h.pow(2).sum(1, keepdim=True) + 1e-8).sqrt())
        return out

    def forward(self, target: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            ft = self._features(target)
        return torch.stack([(a - b).pow(2).sum(1).mean((1, 2)) for a, b in zip(ft, self._features(pred))]).mean(0)
