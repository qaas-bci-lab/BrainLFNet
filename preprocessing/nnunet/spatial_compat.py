# SPDX-License-Identifier: GPL-3.0-or-later
# BrainLFNet contributors, 2026-12-31. Python adaptation of ROAST
# (Yu Huang and the Parra Lab, CCNY). See THIRD_PARTY_NOTICES.md.
"""Reorient and pad in the historical ROAST modeling grid."""

from __future__ import annotations

from dataclasses import dataclass

import nibabel as nib
import numpy as np


@dataclass(frozen=True)
class SpatialPreparation:
    data: np.ndarray
    affine: np.ndarray
    header: nib.Nifti1Header
    permutation: tuple[int, int, int]
    flipped_input_axes: tuple[bool, bool, bool]


def _matlab_round(values: np.ndarray) -> np.ndarray:
    """Round halves away from zero, matching MATLAB rather than NumPy."""
    values = np.asarray(values, dtype=float)
    return np.sign(values) * np.floor(np.abs(values) + 0.5)


def _source_transform(image: nib.spatialimages.SpatialImage) -> tuple[np.ndarray, int]:
    sform, sform_code = image.get_sform(coded=True)
    if sform is not None and int(sform_code or 0) > 0:
        return np.asarray(sform, dtype=float), int(sform_code)
    qform, qform_code = image.get_qform(coded=True)
    if qform is not None and int(qform_code or 0) > 0:
        return np.asarray(qform, dtype=float), int(qform_code)
    raise ValueError("Input NIfTI must contain a valid sform or qform")


def prepare_legacy_ras(image: nib.spatialimages.SpatialImage, padding: int) -> SpatialPreparation:
    """Reorient and pad with the historical MATLAB header convention."""
    if len(image.shape) != 3:
        raise ValueError("MRI must be a 3-D NIfTI image")
    if padding < 0 or int(padding) != padding:
        raise ValueError("padding must be a non-negative integer")

    source_affine, transform_code = _source_transform(image)
    orientation = source_affine[:3, :3].copy()
    dominant_world_axes = np.argmax(np.abs(orientation), axis=0)
    permutation = tuple(int(value) for value in np.argsort(dominant_world_axes))
    dominant_values = orientation[dominant_world_axes, np.arange(3)]
    flipped = tuple(bool(value < 0) for value in dominant_values)

    data = np.asanyarray(image.dataobj)
    source_shape = np.asarray(data.shape, dtype=int)
    one_based_origin = _matlab_round(
        np.linalg.inv(source_affine) @ np.asarray([0.0, 0.0, 0.0, 1.0]) + 1.0
    )[:3]

    for axis, needs_flip in enumerate(flipped):
        if needs_flip:
            data = np.flip(data, axis=axis)
            one_based_origin[axis] = source_shape[axis] - one_based_origin[axis] + 1.0
            world_axis = dominant_world_axes[axis]
            orientation[world_axis, axis] = abs(orientation[world_axis, axis])

    data = np.transpose(data, axes=permutation)
    orientation = orientation[:, permutation]
    one_based_origin = one_based_origin[list(permutation)]
    legacy_affine = np.eye(4, dtype=float)
    legacy_affine[:3, :3] = orientation
    legacy_affine[:3, 3] = -(orientation @ one_based_origin)

    if padding:
        data = np.pad(data, ((padding, padding),) * 3, mode="constant")
        padded_origin = np.linalg.solve(legacy_affine[:3, :3], -legacy_affine[:3, 3])
        padded_origin += float(padding)
        legacy_affine[:3, 3] = -(legacy_affine[:3, :3] @ padded_origin)

    header = image.header.copy()
    header.set_data_shape(data.shape)
    source_zooms = np.asarray(image.header.get_zooms()[:3], dtype=float)
    output_zooms = source_zooms[list(permutation)]
    header.set_zooms(tuple(float(value) for value in output_zooms))
    header.set_sform(legacy_affine, code=transform_code)
    header.set_qform(None, code=0)
    return SpatialPreparation(data, legacy_affine, header, permutation, flipped)
