# SPDX-License-Identifier: GPL-3.0-or-later
# BrainLFNet contributors, 2026-12-31. Python adaptation of ROAST
# (Yu Huang and the Parra Lab, CCNY). See THIRD_PARTY_NOTICES.md.
"""Model-independent spatial preparation and electrode placement."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np


from .electrodes import (
    STANDARD_1010,
    build_electrode_and_gel_masks,
    clean_head_mask,
    fit_1010_electrodes,
    validate_landmarks,
)
from .spatial_compat import prepare_legacy_ras


SPM_TEMPLATE_LANDMARKS_ONE_BASED = {
    "nasion": np.asarray([61.0, 139.0, 98.0]),
    "inion": np.asarray([61.0, 9.0, 100.0]),
    "right": np.asarray([11.0, 62.0, 93.0]),
    "left": np.asarray([111.0, 63.0, 93.0]),
}


def write_ras_padded(source: Path, destination: Path, padding: int) -> nib.Nifti1Image:
    image = nib.load(str(source))
    prepared = prepare_legacy_ras(image, padding)
    result = nib.Nifti1Image(prepared.data, prepared.affine, prepared.header)
    result.set_sform(prepared.affine, code=int(prepared.header["sform_code"]))
    result.set_qform(None, code=0)
    destination.parent.mkdir(parents=True, exist_ok=True)
    nib.save(result, str(destination))
    return result


def map_one_based_landmarks(template_to_subject_ras, subject_affine, template_affine):
    """Convert SPM one-based template indices to zero-based subject indices.

    NIfTI affines operate on zero-based indices. Convert before applying them,
    and round in SPM one-based coordinates only at the very end.
    """
    matrices = [
        np.asarray(x, dtype=float)
        for x in (template_to_subject_ras, subject_affine, template_affine)
    ]
    if any(x.shape != (4, 4) or not np.isfinite(x).all() for x in matrices):
        raise ValueError("Landmark mapping requires finite 4x4 affines")
    matrix = np.linalg.inv(matrices[1]) @ matrices[0] @ matrices[2]
    values = {}
    for name, point in SPM_TEMPLATE_LANDMARKS_ONE_BASED.items():
        one_based = nib.affines.apply_affine(matrix, point - 1) + 1
        values[name] = np.sign(one_based) * np.floor(np.abs(one_based) + 0.5) - 1
    return values


def place_electrodes(
    tissue_path: Path,
    landmarks: dict,
    cap_info: Path,
    output_dir: Path,
    extras=(),
) -> Path:
    """Fit the default cap and requested 10-05 sites in one projection."""
    subject = "head"
    electrode_path = output_dir / f"{subject}_LF_mask_elec.nii"
    gel_path = output_dir / f"{subject}_LF_mask_gel.nii"
    tissue_image = nib.load(str(tissue_path), mmap=False)
    labels = np.asarray(tissue_image.dataobj, dtype=np.uint8)
    unexpected = sorted(set(np.unique(labels).tolist()) - set(range(7)))
    if unexpected:
        raise RuntimeError(f"Unexpected tissue labels: {unexpected}")
    raw_head = labels > 0
    head = clean_head_mask(labels)
    validate_landmarks(landmarks, tissue_image.affine)
    fitted = fit_1010_electrodes(
        head,
        tissue_image.affine,
        landmarks,
        cap_info,
        (*STANDARD_1010, *extras),
        voxel_sizes=tissue_image.header.get_zooms()[:3],
    )
    build_electrode_and_gel_masks(
        fitted,
        tissue_image,
        raw_head,
        electrode_path,
        gel_path,
        electrode_diameter_mm=16.0,
        electrode_thickness_mm=3.0,
        gel_diameter_mm=16.0,
        gel_thickness_mm=3.0,
        cap_size=len(STANDARD_1010),
    )
    electrode = np.asarray(nib.load(str(electrode_path), mmap=False).dataobj, dtype=np.uint8)
    gel = np.asarray(nib.load(str(gel_path), mmap=False).dataobj, dtype=np.uint8)
    expected = set(range(1, len(STANDARD_1010) + 1))
    if (
        set(np.unique(electrode).tolist()) - {0} != expected
        or set(np.unique(gel).tolist()) - {0} != expected
    ):
        raise RuntimeError("Electrode or gel mask is missing channel labels")
    overlaps = {
        "tissue_electrode": int(np.count_nonzero(raw_head & (electrode > 0))),
        "tissue_gel": int(np.count_nonzero(raw_head & (gel > 0))),
        "electrode_gel": int(np.count_nonzero((electrode > 0) & (gel > 0))),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Output masks overlap: {overlaps}")
    return electrode_path
