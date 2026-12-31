import nibabel as nib
import numpy as np

from .resources import resolve_resources


def check_inputs(t1, t2, roast_dir):
    scans = []
    for path in (t1, t2):
        if path is None:
            continue
        if not path.name.lower().endswith((".nii", ".nii.gz")):
            raise ValueError("Expected .nii or .nii.gz")
        image = nib.load(path, mmap=False)
        if len(image.shape) != 3 or image.header.get_xyzt_units()[0] not in ("mm", "unknown"):
            raise ValueError("Provide a 3D MRI in millimeters")
        data = np.asarray(image.dataobj)
        if (
            data.dtype.kind not in "iuf"
            or not np.isfinite(data).all()
            or data.min() == data.max()
            or min(data.shape) < 16
        ):
            raise ValueError("Expected a finite, nonconstant whole-head MRI")
        scans.append(data)
    if t2 is not None:
        first, second = scans
        if first.shape == second.shape and np.array_equal(first, second):
            raise ValueError(
                "T1 and T2 have identical voxel data. Supply a distinct T2 or omit --t2."
            )
    return resolve_resources(roast_dir)


def load_cap_template(cap_info):
    """Read the shared ROAST 10-05 template, including the default array."""
    from openpyxl import load_workbook

    book = load_workbook(cap_info, read_only=True, data_only=True)
    try:
        rows = [r for r in book["10-05"].values if r[0] is not None]
    finally:
        book.close()
    return [str(r[0]) for r in rows], np.asarray([r[1:4] for r in rows], dtype=float)


def check_extra_names(requested, standard, cap_info):
    if not requested:
        return []
    names, _ = load_cap_template(cap_info)
    # ROAST also lists landmarks, legacy aliases and extended inferior sites.
    excluded = {"LPA", "RPA", "Nz", "T3", "T4", "T5", "T6"}
    available = {n.lower(): n for n in names if n not in excluded and not n.startswith("Ex")}
    extras = []
    for raw in requested:
        name = available.get(raw.lower())
        if name is None:
            raise ValueError(f"Unknown or unsupported 10-05 position: {raw}")
        if name in standard:
            raise ValueError(f"{name} is already in the default array")
        if name in extras:
            raise ValueError(f"Repeated 10-05 position: {name}")
        extras.append(name)
    return extras


def export_inputs(tissue, electrodes, output, names, extras=()):
    images = [nib.load(p, mmap=False) for p in (tissue, electrodes)]
    a, b = images
    if (
        a.shape != b.shape
        or len(a.shape) != 3
        or not np.allclose(a.affine, b.affine, rtol=0, atol=1e-4)
        or nib.aff2axcodes(a.affine) != ("R", "A", "S")
    ):
        raise ValueError("Tissue and electrode grids must match in RAS+")
    arrays = [np.asarray(img.dataobj) for img in images]
    for arr, maximum in zip(arrays, (6, 72)):
        if not np.isin(arr, np.arange(maximum + 1)).all():
            raise ValueError("Invalid mask values")
    tissues, cap = [arr.astype(np.uint8) for arr in arrays]
    if not set(range(1, 6)).issubset(np.unique(tissues)):
        raise ValueError("Missing one or more tissue classes")
    if not np.array_equal(np.unique(cap), np.arange(73)):
        raise ValueError("Expected 72 electrode labels and background")
    # Native ROAST removes overlap from gel but keeps its electrode volume.
    # Tissue and cap masks are independent channels in BrainLFNet.
    if np.any((tissues > 0) & (tissues != 5) & (cap > 0)):
        raise ValueError("Electrodes intersect non-scalp tissue labels")
    overlap = int(np.count_nonzero((tissues == 5) & (cap > 0)))
    if overlap:
        print(f"Check placement: {overlap} electrode voxels also carry a scalp label.")
    tissues[tissues == 6] = 0  # Air cavities in the SPM/ROAST convention.
    for name, array in (("tissue", tissues), ("electrodes", cap)):
        image = nib.Nifti1Image(array, a.affine)
        image.header.set_xyzt_units("mm")
        nib.save(image, output / f"{name}.nii.gz")
    points = np.argwhere(cap > 0)
    indices = cap[tuple(points.T)]
    counts = np.bincount(indices)[1:]
    centers = np.column_stack([np.bincount(indices, weights=v)[1:] / counts for v in points.T])
    world = nib.affines.apply_affine(a.affine, centers)
    with (output / "centroids.tsv").open("w", encoding="utf-8", newline="") as stream:
        stream.write("electrode\tx_mm\ty_mm\tz_mm\n")
        for name, xyz in zip(names, world):
            stream.write(name + "".join(f"\t{x:.6f}" for x in xyz) + "\n")
        if extras:
            folder = output / "extra_electrodes"
            folder.mkdir()
            for name in extras:
                xyz = _export_candidate(name, output.parent / f"extra_{name}.nii",
                                        folder / f"{name}.nii.gz", a, tissues, cap)
                stream.write(name + "".join(f"\t{x:.6f}" for x in xyz) + "\n")
    return overlap


def _export_candidate(name, path, target, grid, tissues, cap):
    source = nib.load(path, mmap=False)
    if source.shape != grid.shape or not np.allclose(source.affine, grid.affine, rtol=0, atol=1e-4):
        raise ValueError(f"{name}: incompatible electrode grid")
    data = np.asarray(source.dataobj)
    if not np.isin(data, [0, 1]).all() or not data.any():
        raise ValueError(f"{name}: expected a nonempty binary electrode")
    idx = np.nonzero(data)
    if np.any(cap[idx] == 72):
        raise ValueError(f"{name}: electrode overlaps Iz")
    if not np.isin(tissues[idx], [0, 5]).all():
        raise ValueError(f"{name}: electrode intersects non-scalp tissue")
    if any(i.min() == 0 or i.max() == size - 1 for i, size in zip(idx, grid.shape)):
        raise ValueError(f"{name}: electrode reaches image boundary. Check MRI coverage.")
    image = nib.Nifti1Image(data.astype(np.uint8), grid.affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, target)
    return nib.affines.apply_affine(grid.affine, np.mean(idx, axis=1))
