# SPDX-License-Identifier: GPL-3.0-or-later
# BrainLFNet contributors, 2026-12-31. Python adaptation of ROAST
# (Yu Huang and the Parra Lab, CCNY). See THIRD_PARTY_NOTICES.md.
"""Python implementation of 10-10 cap fitting.

The geometric construction follows ``fitCap2individual.m``: transform the
unit-sphere cap template using nasion/inion/preauricular landmarks, project
radially to the scalp, and optimise cap height against ten equal sagittal arcs.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import nibabel as nib
import numpy as np
from openpyxl import load_workbook
from scipy import ndimage
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree


CENTRAL_ELECTRODES = ("Oz", "POz", "Pz", "CPz", "Cz", "FCz", "Fz", "AFz", "Fpz")

# Standard 72-position 10-10 layout.
STANDARD_1010 = (
    "Fp1",
    "Fpz",
    "Fp2",
    "AF7",
    "AF3",
    "AFz",
    "AF4",
    "AF8",
    "F9",
    "F7",
    "F5",
    "F3",
    "F1",
    "Fz",
    "F2",
    "F4",
    "F6",
    "F8",
    "F10",
    "FT9",
    "FT7",
    "FC5",
    "FC3",
    "FC1",
    "FCz",
    "FC2",
    "FC4",
    "FC6",
    "FT8",
    "FT10",
    "T7",
    "C5",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "C6",
    "T8",
    "TP7",
    "CP5",
    "CP3",
    "CP1",
    "CPz",
    "CP2",
    "CP4",
    "CP6",
    "TP8",
    "P9",
    "P7",
    "P5",
    "P3",
    "P1",
    "Pz",
    "P2",
    "P4",
    "P6",
    "P8",
    "P10",
    "PO9",
    "PO7",
    "PO3",
    "POz",
    "PO4",
    "PO8",
    "PO10",
    "O1",
    "Oz",
    "O2",
    "O9",
    "O10",
    "Iz",
)

LANDMARK_ALIASES = {
    "nasion": "nasion",
    "nz": "nasion",
    "inion": "inion",
    "iz": "inion",
    "rpa": "right",
    "right": "right",
    "rightpreauricular": "right",
    "lpa": "left",
    "left": "left",
    "leftpreauricular": "left",
}


@dataclass(frozen=True)
class CapFitResult:
    names: tuple[str, ...]
    voxel_coordinates: np.ndarray
    ras_coordinates: np.ndarray
    cap_center_voxel: np.ndarray
    height_factor: float
    objective: float


def _unit(vector: np.ndarray, description: str) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if not np.isfinite(length) or length < 1e-8:
        raise ValueError(f"Degenerate {description} vector")
    return vector / length


def _matlab_round(values: np.ndarray | float) -> np.ndarray:
    """Round halves away from zero, matching MATLAB rather than NumPy."""
    array = np.asarray(values, dtype=float)
    return np.sign(array) * np.floor(np.abs(array) + 0.5)


def _box_morphology(mask: np.ndarray, size: int, operation: str) -> np.ndarray:
    """Apply a memory-efficient cubic binary dilation or erosion."""
    result = np.asarray(mask, dtype=np.uint8)
    filter_function = (
        ndimage.maximum_filter1d if operation == "dilate" else ndimage.minimum_filter1d
    )
    for axis in range(3):
        result = filter_function(result, size=size, axis=axis, mode="constant", cval=0)
    return result.astype(bool)


def _box_closing(mask: np.ndarray, size: int) -> np.ndarray:
    return _box_morphology(_box_morphology(mask, size, "dilate"), size, "erode")


def _box_opening(mask: np.ndarray, size: int) -> np.ndarray:
    return _box_morphology(_box_morphology(mask, size, "erode"), size, "dilate")


def load_cap_template(cap_info: str | Path) -> tuple[list[str], np.ndarray]:
    """Load the 10-05 unit-sphere template (the superset of 10-10)."""
    workbook = load_workbook(Path(cap_info), read_only=True, data_only=True)
    sheet = workbook["10-05"]
    names: list[str] = []
    coordinates: list[tuple[float, float, float]] = []
    for row in sheet.iter_rows(values_only=True):
        if row[0] is None:
            continue
        names.append(str(row[0]))
        coordinates.append((float(row[1]), float(row[2]), float(row[3])))
    workbook.close()
    return names, np.asarray(coordinates, dtype=float)


def scalp_surface(mask: np.ndarray, *, matlab_order: bool = False) -> np.ndarray:
    """Return zero-based voxel coordinates on the inner erosion boundary."""
    mask = np.asarray(mask, dtype=bool)
    eroded = ndimage.binary_erosion(mask, structure=np.ones((3, 3, 3)), border_value=0)
    points = np.argwhere(mask & ~eroded)
    if matlab_order and len(points):
        # MATLAB find/ind2sub enumerates the first dimension fastest.
        points = points[np.lexsort((points[:, 0], points[:, 1], points[:, 2]))]
    return points.astype(float)


def clean_head_mask(labels: np.ndarray) -> np.ndarray:
    """Build a closed, single-component head volume from tissue labels."""
    mask = np.asarray(labels) > 0
    if mask.ndim != 3 or not mask.any():
        raise ValueError("Tissue labels do not contain a non-empty 3-D head")
    components, count = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    if count > 1:
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        mask = components == int(np.argmax(sizes))
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3, 3)), iterations=2)
    return ndimage.binary_fill_holes(mask)


def _legacy_clean_scalp(
    scalp: np.ndarray, scalp_surface_points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Port cleanScalp.m and return its cleaned and filled scalp masks."""
    scalp = np.asarray(scalp, dtype=bool).copy()
    surface = np.asarray(scalp_surface_points, dtype=int)
    if not scalp.any() or surface.size == 0:
        raise ValueError("Cannot clean an empty scalp mask")

    low = surface.min(axis=0)
    high = surface.max(axis=0)
    scalp[
        low[0] : high[0] + 1,
        low[1] : high[1] + 1,
        low[2],
    ] = True
    centroid = _matlab_round(np.argwhere(scalp).mean(axis=0)).astype(int)

    size = 0
    while True:
        size += 10
        if size > max(scalp.shape) + 20:
            raise RuntimeError("Legacy scalp closing did not enclose the centroid")
        filled = ndimage.binary_fill_holes(_box_closing(scalp, size))
        if bool(filled[tuple(centroid)]):
            break

    cleaned = filled
    size = 0
    while True:
        size += 10
        if size > 30:
            filled = filled.copy()
            filled[[0, -1], :, :] = False
            filled[:, [0, -1], :] = False
            filled[:, :, [0, -1]] = False
        cleaned = _box_opening(filled, size)
        boundary_open = bool(
            cleaned[:, :, -1].any()
            or cleaned[:, 0, :].any()
            or cleaned[0, :, :].any()
            or cleaned[-1, :, :].any()
        )
        if not boundary_open:
            return cleaned, filled
        if size > max(scalp.shape) + 20:
            raise RuntimeError("Legacy scalp opening did not clear the image boundary")


def _orient_normal_outward(
    normal: np.ndarray,
    location: np.ndarray,
    filled_scalp: np.ndarray,
    fallback_center: np.ndarray,
) -> np.ndarray:
    """Use placeAndModelElectrodes.m's inside/outside probing rule."""
    normal = _unit(np.asarray(normal, dtype=float), "local scalp normal")
    shape = np.asarray(filled_scalp.shape, dtype=int)
    length = 1
    while True:
        inside = _matlab_round(location - length * normal).astype(int)
        outside = _matlab_round(location + length * normal).astype(int)
        valid = bool(
            np.all(inside >= 0)
            and np.all(outside >= 0)
            and np.all(inside < shape)
            and np.all(outside < shape)
        )
        if not valid:
            break
        if bool(filled_scalp[tuple(inside)]) != bool(filled_scalp[tuple(outside)]):
            if not bool(filled_scalp[tuple(inside)]):
                normal = -normal
            return normal
        length += 1
        if length > int(max(shape)):
            break
    if np.dot(normal, location - fallback_center) < 0:
        normal = -normal
    return normal


def _orthogonal_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Choose a deterministic basis perpendicular to a cylinder axis."""
    axis = _unit(np.asarray(axis, dtype=float), "cylinder axis")
    seed = np.eye(3)[int(np.argmin(np.abs(axis)))]
    first = _unit(seed - axis * np.dot(seed, axis), "cylinder radial basis")
    second = _unit(np.cross(axis, first), "cylinder radial basis")
    return first, second


def _draw_legacy_cylinder(
    inner_radius: float,
    outer_radius: float,
    top: np.ndarray,
    bottom: np.ndarray,
    density: float = 2.0,
) -> np.ndarray:
    """Port drawCylinder/cylinder2P through the final rounded point cloud."""
    radii = np.arange(
        inner_radius + 1.0 / density,
        outer_radius + np.finfo(float).eps * max(1.0, abs(outer_radius)),
        1.0 / density,
        dtype=float,
    )
    axis_vector = np.asarray(bottom, dtype=float) - np.asarray(top, dtype=float)
    height = float(np.linalg.norm(axis_vector))
    axis = _unit(axis_vector, "cylinder axis")
    base_x, base_y = _orthogonal_basis(axis)
    layers = max(1, int(_matlab_round(height * density)))
    axial_positions = np.linspace(0.0, 1.0, layers)
    clouds: list[np.ndarray] = []
    # cylinder2P draws a new random transverse basis for every radius. That
    # radius-wise rotation is important after voxel rounding, but retaining
    # randomness would make inference irreproducible. A golden-angle rotation
    # preserves the same de-aliasing/coverage deterministically.
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    for radius_index, radius in enumerate(radii):
        angle = radius_index * golden_angle
        radial_x = np.cos(angle) * base_x + np.sin(angle) * base_y
        radial_y = -np.sin(angle) * base_x + np.cos(angle) * base_y
        circumference = max(1, int(_matlab_round(2.0 * np.pi * radius * density)))
        theta = np.linspace(0.0, 2.0 * np.pi, circumference)
        centers = (
            np.asarray(top, dtype=float)[None, :] + axial_positions[:, None] * axis_vector[None, :]
        )
        ring = (
            np.cos(theta)[:, None] * radial_x[None, :] + np.sin(theta)[:, None] * radial_y[None, :]
        )
        cloud = centers[:, None, :] + radius * ring[None, :, :]
        clouds.append(cloud.astype(np.float32).reshape(-1, 3))
    if not clouds:
        return np.empty((0, 3), dtype=int)
    rounded = _matlab_round(np.concatenate(clouds, axis=0)).astype(int)
    return np.unique(rounded, axis=0)


def validate_landmarks(
    landmarks_voxel: Mapping[str, Sequence[float]], affine: np.ndarray
) -> dict[str, float]:
    """Validate RAS orientation and return key landmark distances in mm."""
    points = {
        name: nib.affines.apply_affine(affine, np.asarray(value, dtype=float))
        for name, value in landmarks_voxel.items()
    }
    required = {"nasion", "inion", "right", "left"}
    missing = required - points.keys()
    if missing:
        raise ValueError("Missing landmarks: " + ", ".join(sorted(missing)))
    if points["nasion"][1] <= points["inion"][1]:
        raise ValueError("Nasion is not anterior to inion in RAS+ space")
    if points["right"][0] <= points["left"][0]:
        raise ValueError("RPA is not right of LPA in RAS+ space")

    ap = float(np.linalg.norm(points["nasion"] - points["inion"]))
    lr = float(np.linalg.norm(points["right"] - points["left"]))
    if not 80.0 <= ap <= 300.0:
        raise ValueError(f"Implausible nasion-inion distance: {ap:.1f} mm")
    if not 80.0 <= lr <= 260.0:
        raise ValueError(f"Implausible RPA-LPA distance: {lr:.1f} mm")

    lateral = _unit(points["right"] - points["left"], "left-right")
    anterior = _unit(points["nasion"] - points["inion"], "inion-nasion")
    superior = np.cross(lateral, anterior)
    if superior[2] < 0.5:
        raise ValueError("Landmark axes do not define a superior RAS+ direction")
    return {
        "nasion_inion_mm": ap,
        "rpa_lpa_mm": lr,
        "axis_superior_z": float(superior[2]),
    }


def _project_radially(points: np.ndarray, surface: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Project cap points radially and select the outer scalp surface."""
    surface_vectors = surface - center
    surface_norms = np.linalg.norm(surface_vectors, axis=1)
    valid = surface_norms > 0
    if not np.any(valid):
        raise ValueError("The scalp surface is empty or degenerate")
    surface = surface[valid]
    surface_vectors = surface_vectors[valid]
    surface_norms = surface_norms[valid]
    surface_unit = (surface_vectors / surface_norms[:, None]).astype(np.float32)

    projected = np.empty_like(points, dtype=float)
    for index, point in enumerate(points):
        direction = _unit(point - center, "cap projection").astype(np.float32)
        cosine = surface_unit @ direction
        maximum = float(np.max(cosine))
        # project2ClosestSurfacePoints converts both unit vectors to single and
        # fitCap2individual keeps only values exactly equal to the maximum.
        candidates = np.flatnonzero(cosine == maximum)
        outer = candidates[np.argmax(surface_norms[candidates])]
        projected[index] = surface[outer]
    return projected


def _projected_surface_neighbours(
    points: np.ndarray,
    surface: np.ndarray,
    center: np.ndarray,
    count: int,
) -> np.ndarray:
    """Return legacy radial surface rankings for each requested point."""
    point_vectors = np.asarray(points, dtype=float) - np.asarray(center, dtype=float)
    point_vectors /= np.linalg.norm(point_vectors, axis=1, keepdims=True)
    surface_vectors = np.asarray(surface, dtype=float) - np.asarray(center, dtype=float)
    surface_vectors /= np.linalg.norm(surface_vectors, axis=1, keepdims=True)
    point_vectors = point_vectors.astype(np.float32)
    surface_vectors = surface_vectors.astype(np.float32)
    count = min(int(count), len(surface_vectors))
    rankings = np.empty((len(points), count), dtype=np.int64)
    for index, direction in enumerate(point_vectors):
        cosine = surface_vectors @ direction
        # MATLAB sort is descending. A stable sort also preserves surface
        # point order for exact ties, which follows MATLAB's column-major find.
        rankings[index] = np.argsort(-cosine, kind="stable")[:count]
    return rankings


def _adaptive_natural_curve(points: np.ndarray, maximum_squared_error: float = 1.0) -> np.ndarray:
    """Port the adaptive ncs2dapprox spline used by fitCap2individual.m."""
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        raise ValueError("At least two sagittal points are required")
    breaks = [0, len(points) - 1]
    sample = np.arange(len(points), dtype=float)
    while True:
        breaks = sorted(set(breaks))
        values = points[np.asarray(breaks, dtype=int)]
        if len(breaks) == 2:
            curve = np.column_stack(
                [np.interp(sample, breaks, values[:, axis]) for axis in range(2)]
            )
        else:
            spline = CubicSpline(np.asarray(breaks, dtype=float), values, axis=0)
            curve = spline(sample)
        squared_error = np.sum((points - curve) ** 2, axis=1)
        worst = int(np.argmax(squared_error))
        if float(squared_error[worst]) <= maximum_squared_error or worst in breaks:
            return curve
        breaks.append(worst)


def _superior_sagittal_arc(
    head_mask: np.ndarray,
    nasion: np.ndarray,
    inion: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the posterior-to-anterior scalp arc in a central sagittal slice."""
    center_value = (nasion[0] + inion[0]) / 2
    rounded_center = np.sign(center_value) * np.floor(abs(center_value) + 0.5)
    central_x = int(np.clip(rounded_center, 0, head_mask.shape[0] - 1))
    sagittal = np.asarray(head_mask[central_x], dtype=bool)
    if not sagittal.any():
        raise ValueError(f"Central sagittal slice x={central_x} does not intersect the head")

    occupied_columns = np.flatnonzero(np.any(sagittal, axis=0))
    if occupied_columns.size:
        column = int(occupied_columns[0])
        occupied_rows = np.flatnonzero(sagittal[:, column])
        if occupied_rows.size:
            sagittal[occupied_rows[0] : occupied_rows[-1] + 1, column] = True
    points = np.argwhere(sagittal)
    centroid = np.floor(points.mean(axis=0) + 0.5).astype(int)
    filled = False
    kernel_size = 0
    while not filled and kernel_size < max(sagittal.shape):
        kernel_size += 8
        closed = ndimage.binary_closing(
            sagittal, structure=np.ones((kernel_size, kernel_size), dtype=bool)
        )
        candidate = ndimage.binary_fill_holes(closed)
        filled = bool(candidate[tuple(centroid)])
    sagittal = candidate
    sagittal = ndimage.binary_opening(sagittal, structure=np.ones((3, 3)))
    # MATLAB ``edge`` followed by column-major ``find`` is not equivalent
    # to walking a skimage contour. Reproduce fitCap2individual.m's two
    # sorted superior-boundary branches; the ordering changes the spline
    # arc length and therefore the selected cap-height factor.
    boundary = sagittal & ~ndimage.binary_erosion(
        sagittal, structure=ndimage.generate_binary_structure(2, 1)
    )
    points = np.argwhere(boundary)
    points = points[np.lexsort((points[:, 0], points[:, 1]))]
    rows, columns = points[:, 0], points[:, 1]
    inion_z = int(_matlab_round(inion[2]))
    nasion_z = int(_matlab_round(nasion[2]))
    at_inion = np.flatnonzero(columns == inion_z)
    at_nasion = np.flatnonzero(columns == nasion_z)
    if not len(at_inion) or not len(at_nasion):
        raise ValueError("Sagittal edge does not cross the landmark z coordinates")
    index_inion = int(at_inion[0])
    index_nasion = int(at_nasion[-1])
    index_top = int(np.argmax(columns))
    upper = np.flatnonzero((columns >= columns[index_inion]) & (rows < rows[index_top]))
    upper = upper[np.argsort(columns[upper], kind="stable")]
    lower = np.flatnonzero((columns >= columns[index_nasion]) & (rows >= rows[index_top]))
    lower = lower[np.argsort(-columns[lower], kind="stable")]
    path = points[np.r_[upper, lower]].astype(float)
    path = _adaptive_natural_curve(path)
    segment_lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(segment_lengths)]
    if cumulative[-1] <= 0:
        raise ValueError("Degenerate nasion-inion scalp arc")
    return path, cumulative


def _arc_objective(
    central_points: np.ndarray,
    arc_yz: np.ndarray,
    cumulative: np.ndarray,
) -> float:
    tree = cKDTree(arc_yz)
    indices = tree.query(central_points[:, 1:3], k=1)[1]
    positions = cumulative[np.asarray(indices, dtype=int)]
    positions = np.maximum.accumulate(positions)
    distances = np.diff(np.r_[0.0, positions, cumulative[-1]])
    return float(np.abs(distances - cumulative[-1] / 10.0).sum())


def fit_1010_electrodes(
    head_mask: np.ndarray,
    affine: np.ndarray,
    landmarks_voxel: Mapping[str, Sequence[float]],
    cap_info: str | Path,
    electrode_names: Iterable[str] = STANDARD_1010,
    *,
    voxel_sizes: Sequence[float] | None = None,
) -> CapFitResult:
    """Fit requested 10-10 electrodes to a segmented head mask.

    ``landmarks_voxel`` must contain nasion, inion, right/RPA, and left/LPA
    in zero-based NIfTI voxel coordinates. The method expects an axis-aligned,
    approximately isotropic RAS image; the same constraint applies here.
    """
    head_mask = np.asarray(head_mask, dtype=bool)
    if head_mask.ndim != 3 or not head_mask.any():
        raise ValueError("head_mask must be a non-empty 3-D array")
    affine = np.asarray(affine, dtype=float)
    if affine.shape != (4, 4):
        raise ValueError("affine must have shape (4, 4)")

    normalised_landmarks: dict[str, np.ndarray] = {}
    for raw_name, coordinate in landmarks_voxel.items():
        key = LANDMARK_ALIASES.get("".join(ch for ch in raw_name.lower() if ch.isalnum()))
        if key:
            normalised_landmarks[key] = np.asarray(coordinate, dtype=float)
    missing = {"nasion", "inion", "right", "left"} - normalised_landmarks.keys()
    if missing:
        raise ValueError(f"Missing landmarks: {', '.join(sorted(missing))}")
    nasion = normalised_landmarks["nasion"]
    inion = normalised_landmarks["inion"]
    right = normalised_landmarks["right"]
    left = normalised_landmarks["left"]

    zooms = np.asarray(
        voxel_sizes if voxel_sizes is not None else nib.affines.voxel_sizes(affine), dtype=float
    )
    if np.max(zooms) / np.min(zooms) > 1.05:
        warnings.warn(
            "Cap fitting is most reliable on isotropic data; voxel sizes are " f"{zooms.tolist()}",
            RuntimeWarning,
        )

    template_names, template_coordinates = load_cap_template(cap_info)
    lookup = {name.lower(): (name, index) for index, name in enumerate(template_names)}
    requested: list[str] = []
    requested_indices: list[int] = []
    for raw_name in electrode_names:
        key = str(raw_name).strip().lower()
        if not key:
            continue
        if key not in lookup:
            raise ValueError(f"Electrode {raw_name!r} is not present in capInfo.xlsx")
        canonical, index = lookup[key]
        if canonical not in requested:
            requested.append(canonical)
            requested_indices.append(index)
    if not requested:
        raise ValueError("No electrodes requested")

    central_indices = [lookup[name.lower()][1] for name in CENTRAL_ELECTRODES]
    fit_indices = central_indices + requested_indices
    cap = template_coordinates[fit_indices] / zooms[None, :]

    surface = scalp_surface(head_mask, matlab_order=True)
    arc_yz, arc_cumulative = _superior_sagittal_arc(head_mask, nasion, inion)

    length = float(np.linalg.norm(inion - nasion))
    line_center = (inion + nasion) / 2.0
    theta = 23.0
    alpha = np.deg2rad((360.0 - 10.0 * theta) / 2.0)
    height = (length / 2.0) / np.tan(alpha)

    lateral = _unit(right - left, "left-right")
    anterior = _unit(nasion - inion, "inion-nasion")
    superior = _unit(np.cross(lateral, anterior), "superior")
    raw_scale = max(head_mask.shape) / 2.0
    scale = float(np.floor(raw_scale + 0.5))

    factors = np.arange(1.0, 0.49, -0.05)
    best: tuple[float, float, np.ndarray, np.ndarray] | None = None
    for factor in factors:
        center = line_center + height * factor * superior
        adjusted = cap.copy()
        adjusted[:, 2] *= factor
        transformed = center + scale * (
            adjusted[:, 0, None] * lateral
            + adjusted[:, 1, None] * anterior
            + adjusted[:, 2, None] * superior
        )
        projected = _project_radially(transformed, surface, center)
        objective = _arc_objective(projected[: len(CENTRAL_ELECTRODES)], arc_yz, arc_cumulative)
        if best is None or objective < best[0]:
            best = (objective, float(factor), center, projected)

    assert best is not None
    objective, factor, center, projected = best
    coordinates_voxel = projected[len(CENTRAL_ELECTRODES) :]
    coordinates_ras = nib.affines.apply_affine(affine, coordinates_voxel)
    return CapFitResult(
        names=tuple(requested),
        voxel_coordinates=coordinates_voxel,
        ras_coordinates=coordinates_ras,
        cap_center_voxel=center,
        height_factor=factor,
        objective=objective,
    )


def build_electrode_and_gel_masks(
    result: CapFitResult,
    reference_image: nib.spatialimages.SpatialImage,
    head_mask: np.ndarray,
    electrode_path: str | Path,
    gel_path: str | Path,
    *,
    electrode_diameter_mm: float,
    electrode_thickness_mm: float,
    gel_diameter_mm: float,
    gel_thickness_mm: float,
) -> None:
    """Voxelise discs using the legacy point-cloud and rounding convention."""
    shape = tuple(int(value) for value in reference_image.shape[:3])
    affine = np.asarray(reference_image.affine, dtype=float)
    diagonal = np.abs(np.diag(affine)[:3])
    resolution = float(np.mean(diagonal[diagonal > 0]))
    if not np.isfinite(resolution) or resolution <= 0:
        resolution = float(np.mean(reference_image.header.get_zooms()[:3]))

    raw_surface = scalp_surface(head_mask, matlab_order=True)
    cleaned_head, filled_head = _legacy_clean_scalp(head_mask, raw_surface)
    smooth_surface = scalp_surface(cleaned_head, matlab_order=True)
    neighbour_indices = _projected_surface_neighbours(
        result.voxel_coordinates,
        smooth_surface,
        result.cap_center_voxel,
        100,
    )
    electrode_labels = np.zeros(shape, dtype=np.uint8)
    gel_labels = np.zeros(shape, dtype=np.uint8)
    electrode_radius = electrode_diameter_mm / (2.0 * resolution)
    gel_radius = gel_diameter_mm / (2.0 * resolution)
    electrode_height = electrode_thickness_mm / resolution
    # The legacy disc model uses the disc height for both layers. Keep accepting a separate
    # gel value, but require equality in compatibility mode so the geometry is
    # not silently different from placeAndModelElectrodes.m.
    gel_height = gel_thickness_mm / resolution
    if not np.isclose(gel_height, electrode_height, rtol=0.0, atol=1e-6):
        raise ValueError("Legacy disc geometry requires equal electrode and gel thickness")

    electrode_clouds: list[np.ndarray] = []
    gel_clouds: list[np.ndarray] = []
    probe_head = filled_head.copy()
    probe_head[[0, -1], :, :] = False
    probe_head[:, [0, -1], :] = False
    probe_head[:, :, [0, -1]] = False

    for index, surface_voxel in enumerate(result.voxel_coordinates):
        local_surface = smooth_surface[neighbour_indices[index]]
        eigenvalues, eigenvectors = np.linalg.eigh(np.cov(local_surface, rowvar=False))
        normal = _orient_normal_outward(
            eigenvectors[:, int(np.argmin(eigenvalues))],
            surface_voxel,
            probe_head,
            result.cap_center_voxel,
        )

        gel_out = surface_voxel + 2.0 * electrode_height * normal
        electrode_out = gel_out + electrode_height * normal
        gel_in = gel_out - gel_radius * normal
        gel_clouds.append(_draw_legacy_cylinder(0.0, gel_radius, gel_in, gel_out, density=2.0))
        electrode_clouds.append(
            _draw_legacy_cylinder(0.0, electrode_radius, gel_out, electrode_out, density=2.0)
        )

    def assign_clouds(target: np.ndarray, clouds: list[np.ndarray], kind: str) -> None:
        bounds = np.asarray(shape, dtype=int)
        for label, cloud in enumerate(clouds, start=1):
            valid = np.all((cloud >= 0) & (cloud < bounds), axis=1)
            cloud = cloud[valid]
            if not len(cloud):
                raise RuntimeError(f"{kind} {label} lies outside the output image")
            indices = tuple(cloud.T)
            occupied = target[indices]
            if np.any((occupied != 0) & (occupied != label)):
                raise RuntimeError(f"{kind} {label} overlaps a preceding channel")
            target[indices] = label

    assign_clouds(electrode_labels, electrode_clouds, "electrode")
    assign_clouds(gel_labels, gel_clouds, "gel")
    # The sampled shell can occasionally round one voxel back into the head.
    # Keep the exported boundary-condition masks disjoint from all tissues,
    # as required by the downstream model and pipeline QC.
    electrode_labels[np.asarray(head_mask, dtype=bool)] = 0
    gel_labels[electrode_labels > 0] = 0
    gel_labels[np.asarray(head_mask, dtype=bool)] = 0

    electrode_path = Path(electrode_path).resolve()
    gel_path = Path(gel_path).resolve()
    electrode_path.parent.mkdir(parents=True, exist_ok=True)
    gel_path.parent.mkdir(parents=True, exist_ok=True)
    for data, path, description in (
        (electrode_labels, electrode_path, "legacy-compatible disc electrode labels"),
        (gel_labels, gel_path, "legacy-compatible conductive gel labels"),
    ):
        header = reference_image.header.copy()
        header.set_data_dtype(np.uint8)
        header["descrip"] = description
        output = nib.Nifti1Image(data, affine, header)
        output.set_sform(affine, code=int(reference_image.header["sform_code"]))
        output.set_qform(None, code=0)
        nib.save(output, str(path))
