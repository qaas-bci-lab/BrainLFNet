"""Explicit model/SPM/BrainLFNet label conventions and compatible cleanup."""

from __future__ import annotations

import numpy as np


from .roast_touchup import touchup_probability_maps

METADATA_LABELS = {
    "background": 0,
    "gray matter": 1,
    "white matter": 2,
    "CSF": 3,
    "bone": 4,
    "skin/non-brain soft tissue": 5,
    "air cavity": 6,
}


def validate_labels(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.ndim != 3 or not np.all(np.isfinite(labels)):
        raise ValueError("Expected a finite 3D label volume")
    if np.any(labels != np.rint(labels)) or np.any((labels < 0) | (labels > 6)):
        raise ValueError("Expected integer labels 0 through 6")
    return labels.astype(np.uint8)


def probabilities_to_spm(probabilities: np.ndarray) -> list[np.ndarray]:
    """Convert [7,x,y,z] model probabilities to six uint8 SPM channels.

    SPM c1=GM,c2=WM (NOT final ROAST order). Its last class also represents
    exterior air; merge model background with cavity air for ROAST cleanup.
    """
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 4 or probabilities.shape[0] != 7:
        raise ValueError("Expected probabilities with shape [7,x,y,z]")
    if (
        not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0)
        or np.any(probabilities > 1.001)
    ):
        raise ValueError("Invalid probabilities")
    if not np.allclose(probabilities.sum(axis=0), 1, atol=0.01):
        raise ValueError("Class probabilities must sum to one")
    indices = (2, 1, 3, 4, 5)
    channels = [probabilities[i] for i in indices]
    channels.append(probabilities[0] + probabilities[6])
    return [np.clip(np.rint(channel * 255), 0, 255).astype(np.uint8) for channel in channels]


def roast_postprocess(probabilities: np.ndarray) -> np.ndarray:
    return touchup_probability_maps(probabilities_to_spm(probabilities))


def extend_inferior_padding(labels: np.ndarray, padding: int) -> np.ndarray:
    """Continue the inferior head cross-section into zero-valued neck padding.

    SPM/ROAST grows neck soft tissue into inferior padding. nnU-Net predicts
    exterior background there. Use the first native slice without dilating it;
    skip cropped-brain scans whose inferior section contains substantial brain.
    """
    result = validate_labels(labels).copy()
    if padding < 0 or padding >= result.shape[2]:
        raise ValueError("Invalid inferior padding")
    if padding == 0:
        return result
    section = result[:, :, padding]
    head = (section > 0) & (section < 6)
    if not head.any() or np.count_nonzero(np.isin(section, [1, 2])) > 0.02 * head.sum():
        return result
    padded = result[:, :, :padding]
    padded[(padded == 0) & np.broadcast_to(head[:, :, None], padded.shape)] = 5
    return result


def apply_probability_bias(probabilities: np.ndarray, bias: list[float]) -> np.ndarray:
    """Apply explicit, bounded class log-probability offsets in raw model order."""
    offset = np.asarray(bias, dtype=np.float32)
    if offset.shape != (7,) or not np.all(np.isfinite(offset)) or np.max(np.abs(offset)) > 10:
        raise ValueError("Expected seven finite class offsets with absolute value <=10")
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if probabilities.ndim != 4 or probabilities.shape[0] != 7:
        raise ValueError("Expected probabilities with shape [7,x,y,z]")
    adjusted = probabilities * np.exp(offset[:, None, None, None])
    denominator = adjusted.sum(axis=0, keepdims=True)
    if not np.all(np.isfinite(adjusted)) or np.any(adjusted < 0) or np.any(denominator <= 0):
        raise ValueError("Invalid class probabilities")
    return adjusted / denominator


def preserve_intracranial_labels(calibrated: np.ndarray, uncalibrated: np.ndarray) -> np.ndarray:
    """Calibrate outside the raw ROAST WM/GM/CSF masks without moving them.

    Restore both removed and newly introduced intracranial voxels. This keeps
    the three original class masks exactly identical, not merely their union.
    Both inputs use final SegandElec labels (WM=1, GM=2, CSF=3).
    """
    result = validate_labels(calibrated).copy()
    original = validate_labels(uncalibrated)
    if result.shape != original.shape:
        raise ValueError("Calibrated and uncalibrated labels must share a shape")
    restore = np.isin(result, [1, 2, 3]) | np.isin(original, [1, 2, 3])
    result[restore] = original[restore]
    return result
