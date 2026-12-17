"""FID with the pytorch-fid implementation (InceptionV3 pool3, 2048-d, FID weights pt_inception-2015-12-05).

Protocol: images float in [0,1], 64x64 -> bilinear resize to 299x299 (align_corners=False, done inside
pytorch-fid's InceptionV3 with resize_input=True) -> scaled to [-1,1]. FID from sample mean/covariance.
FID with few samples (here 2,000-3,000) is biased upward; compare only numbers from the same protocol.
"""
from __future__ import annotations

import numpy as np
import torch


def frechet_distance(mu1, s1, mu2, s2, eps: float = 1e-6) -> float:
    """||mu1-mu2||^2 + Tr(S1 + S2 - 2 (S1 S2)^{1/2}). Same steps as pytorch-fid's
    calculate_frechet_distance (its copy calls scipy.sqrtm(disp=False), removed in new SciPy)."""
    from scipy import linalg
    diff = mu1 - mu2
    covmean = linalg.sqrtm(s1.dot(s2))
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * eps
        covmean = linalg.sqrtm((s1 + off).dot(s2 + off))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f"imaginary component {np.max(np.abs(covmean.imag))}")
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def fid_from_features(a: np.ndarray, b: np.ndarray) -> float:
    return frechet_distance(a.mean(0), np.cov(a, rowvar=False), b.mean(0), np.cov(b, rowvar=False))


_MODEL = None


@torch.no_grad()
def inception_features(images: torch.Tensor, batch: int = 100) -> np.ndarray:
    global _MODEL
    if _MODEL is None:
        from pytorch_fid.inception import InceptionV3
        _MODEL = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]], resize_input=True, normalize_input=True).eval()
    feats = [_MODEL(images[i:i + batch].float())[0].squeeze(-1).squeeze(-1) for i in range(0, len(images), batch)]
    return torch.cat(feats).numpy().astype(np.float64)
