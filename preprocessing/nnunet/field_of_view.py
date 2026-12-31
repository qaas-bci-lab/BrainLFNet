"""Build a centered MRI grid and optionally shorten inferior neck coverage."""
import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy.ndimage import gaussian_filter


def match_spacing(source, destination):
    """Keep the scan directions and center while matching BrainLFNet spacing."""
    img = nib.as_closest_canonical(nib.load(source))
    mm = nib.affines.voxel_sizes(img.affine)
    target = np.array([1.20, 0.9375, 0.9375])
    if np.allclose(mm, target, atol=1e-4, rtol=0):
        return source
    ratio = target / mm
    out_shape = np.ceil(np.array(img.shape) / ratio - 1e-7).astype(int)
    basis = img.affine[:3, :3] * ratio
    center = nib.affines.apply_affine(img.affine, (np.array(img.shape) - 1) / 2)
    affine = nib.affines.from_matvec(basis, center - basis @ ((out_shape - 1) / 2))
    # Smooth only where the grid becomes coarser.
    sigma = np.clip((ratio - 1) / 2, 0, None)
    values = gaussian_filter(img.get_fdata(dtype=np.float32), sigma, mode="nearest")
    filtered = nib.Nifti1Image(values, img.affine)
    grid = resample_from_to(filtered, (tuple(out_shape), affine), order=1, mode="nearest")
    grid.set_sform(affine, code=max(int(img.header["sform_code"]), 1))
    grid.set_qform(None, code=0)
    grid.header.set_xyzt_units("mm")
    nib.save(grid, destination)
    return destination


def trim_neck(image, labels, padding=10):
    """Use a 20 mm margin below sustained brain coverage along the superior axis."""
    if labels.shape != image.shape or nib.aff2axcodes(image.affine) != ("R", "A", "S"):
        raise ValueError("Cropping requires matching RAS+ volumes")
    dz = nib.affines.voxel_sizes(image.affine)[2]
    area = np.isin(labels, (1, 2)).sum(axis=(0, 1))
    if not area.any():
        raise ValueError("No brain labels found")
    # Ignore only thin inferior tails. Require 3 mm of sustained coverage.
    first = int(np.flatnonzero(area)[0])
    depth = max(1, int(np.ceil(3 / dz)))
    significant = area >= 0.01 * area.max()
    z = first
    if depth <= len(area):
        windows = np.lib.stride_tricks.sliding_window_view(significant, depth)
        starts = np.flatnonzero(windows.all(axis=1))
        if starts.size:
            z = int(starts[0])
    margin = int(np.ceil(20 / dz))
    cut = max(z - margin, 0)
    if area[:cut].sum() > area.sum() * 0.01 or significant[:cut].any():
        cut = max(first - margin, 0)
    offset = max(0, cut - padding)
    info = dict(
        offset_voxels=[0, 0, offset],
        applied=bool(offset),
        removed_brain_voxels=int(area[:cut].sum()) if offset else 0,
    )
    if not offset:
        return image, labels, info

    def shorten(data):
        return np.pad(data[:, :, cut:], [(0, 0), (0, 0), (padding, 0)])

    affine = image.affine.copy()
    affine[:3, 3] += offset * affine[:3, 2]
    cropped = nib.Nifti1Image(shorten(np.asarray(image.dataobj)), affine, image.header.copy())
    cropped.set_sform(affine, code=max(1, int(image.header["sform_code"])))
    cropped.set_qform(None, code=0)
    return cropped, shorten(labels), info
