# SPDX-License-Identifier: GPL-3.0-or-later
# BrainLFNet contributors, 2026-12-31. Python adaptation of ROAST
# (Yu Huang and the Parra Lab, CCNY). See THIRD_PARTY_NOTICES.md.
# segTouchup.m credits
# (c) Yu Huang (Andy), Chris Thomas, Soterix Medical Inc., June 2017
# (c) Yu Huang (Andy), Lucas C. Parra, Neural Engineering Lab, City College of New York, August 2011
# (c) Zhewei Jiang, Jacek Dmochowski, Neural Engineering Lab, City College of New York, July 2010
"""Python port of the bulk operations in ROAST segTouchup.m."""

from __future__ import annotations


import numpy as np
from scipy import ndimage


CONN18 = ndimage.generate_binary_structure(3, 2)
CONN26 = ndimage.generate_binary_structure(3, 3)


def _gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    radius = (size - 1) / 2
    coordinate = np.arange(size, dtype=np.float32) - radius
    kernel = np.exp(-(coordinate * coordinate) / (2 * sigma * sigma))
    return kernel / kernel.sum()


def _matlab_imfilter_uint8_slices(volume: np.ndarray, sigma: float) -> np.ndarray:
    """Approximate imfilter(uint8, fspecial('gaussian', 5, sigma))."""
    kernel = _gaussian_kernel(5, sigma)
    filtered = ndimage.convolve1d(volume.astype(np.float32), kernel, axis=0, mode="constant")
    filtered = ndimage.convolve1d(filtered, kernel, axis=1, mode="constant")
    return np.clip(np.rint(filtered), 0, 255).astype(np.uint8)


def _winner_masks(volumes: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    stack = np.stack([np.zeros_like(volumes[0])] + volumes, axis=0)
    winner = np.argmax(stack, axis=0)
    return winner == 0, [winner == index for index in range(1, len(volumes) + 1)]


def _keep_largest_components(mask: np.ndarray, count: int, structure: np.ndarray) -> np.ndarray:
    labelled, components = ndimage.label(mask, structure=structure)
    if components <= count:
        return mask
    sizes = np.bincount(labelled.ravel())
    sizes[0] = 0
    selected = np.argpartition(sizes, -count)[-count:]
    return np.isin(labelled, selected)


def touchup_probability_maps(probabilities: list[np.ndarray], *, smooth: bool = True) -> np.ndarray:
    """Return ROAST-order labels: 1 WM, 2 GM, 3 CSF, 4 bone, 5 skin, 6 air.

    This ports the topology-changing bulk of ROAST's touch-up. The three
    nonlinear-warped exception maps (eyes, skull holes, protected WM) are not
    available from nnU-Net and are omitted here.
    """
    if len(probabilities) != 6:
        raise ValueError("Expected six SPM probability maps")
    data = [np.asarray(volume, dtype=np.uint8) for volume in probabilities]
    if smooth:
        data = [
            _matlab_imfilter_uint8_slices(volume, sigma)
            for volume, sigma in zip(data, (0.2, 0.1, 0.1, 0.4, 1.0, 1.0))
        ]
    empty, masks = _winner_masks(data)
    gray, white, csf, bone, skin, air = masks

    # Fix CSF continuity, preserving the priority order in binaryMaskGenerate.
    continuity = (empty & ndimage.binary_dilation(csf, structure=CONN26)) | (
        ndimage.binary_dilation(bone, structure=CONN26) & gray
    )
    csf |= continuity
    _, (csf, bone, gray) = _winner_masks([csf, bone, gray])

    gray = _keep_largest_components(gray, 1, CONN18)
    white = _keep_largest_components(white, 1, CONN18)
    csf = _keep_largest_components(csf, 3, CONN18)
    bone = _keep_largest_components(bone, 1, CONN18)
    skin = _keep_largest_components(skin, 1, CONN18)
    labelled_air, _ = ndimage.label(air, structure=CONN26)
    air_sizes = np.bincount(labelled_air.ravel())
    air = air_sizes[labelled_air] >= 20

    empty, masks = _winner_masks([gray, white, csf, bone, skin, air])
    # ROAST grows all masks using a 5x5 Gaussian vote until no holes remain.
    iterations = 0
    while np.any(empty):
        votes = [_matlab_imfilter_uint8_slices(mask.astype(np.uint8) * 255, 1.0) for mask in masks]
        _, growth = _winner_masks(votes)
        newly_filled = np.zeros_like(empty)
        for index in range(6):
            assignment = empty & growth[index]
            masks[index] |= assignment
            newly_filled |= assignment
        if not np.any(newly_filled):
            raise RuntimeError("ROAST touch-up could not fill all empty voxels")
        empty &= ~newly_filled
        iterations += 1
        if iterations > max(empty.shape):
            raise RuntimeError("ROAST touch-up exceeded the expected fill iterations")
    gray, white, csf, bone, skin, air = masks

    inside = ~air
    inside = ndimage.binary_closing(inside, structure=np.ones((10, 10, 10), dtype=bool))
    inside = ndimage.binary_fill_holes(inside)
    inside = ndimage.binary_erosion(inside, structure=np.ones((12, 12, 12), dtype=bool))
    air &= inside

    labels = np.zeros(gray.shape, dtype=np.uint8)
    labels[white] = 1
    labels[gray] = 2
    labels[csf] = 3
    labels[bone] = 4
    labels[skin] = 5
    labels[air] = 6

    # GM patch: WM touching CSF/bone/skin/air becomes GM. WMexclude is absent.
    wrong = np.isin(labels, (3, 4, 5, 6))
    labels[(labels == 1) & ndimage.binary_dilation(wrong, structure=CONN18)] = 2
    # CSF patch around GM/WM.
    brain = np.isin(labels, (1, 2))
    labels[np.isin(labels, (4, 5, 6)) & ndimage.binary_dilation(brain, structure=CONN18)] = 3
    # Bone patch around CSF. Eye and skull-hole exceptions are absent.
    labels[np.isin(labels, (5, 6)) & ndimage.binary_dilation(labels == 3, structure=CONN18)] = 4
    return labels
