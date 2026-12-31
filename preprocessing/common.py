import hashlib

import nibabel as nib
import numpy as np

ROAST_FILES = {
    "eTPM.nii": "cdbc0543f28e7b3ae625b4074ba5cae816deae86e8ad7bb8a3b8f670f916da59",
    "capInfo.xlsx": "b5740fe4b0ecf3b7b25d76800a7f3efad42e142ec228739ab638d6bcb8fca38e",
}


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
    for name, digest in ROAST_FILES.items():
        path = roast_dir / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected ROAST resource: {name}. See PREPROCESSING.md")


def export_inputs(tissue, electrodes, output, names):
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
    return overlap
