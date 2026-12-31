"""Reading predictions and exporting scalar maps to the original grid."""
from pathlib import Path

import nibabel as nib
import numpy as np

from .inference import active_names


def load_prediction(folder):
    folder = Path(folder)
    data = np.load(folder / "leadfield_gmwm.npy", mmap_mode="r", allow_pickle=False)
    with np.load(folder / "leadfield_geometry.npz", allow_pickle=False) as g:
        geo = dict(g)
    names = active_names(geo["active_electrodes"].tolist())
    ijk = geo["valid_ijk"]
    if (str(geo["reference"]) != "Iz" or data.shape != (len(ijk), len(names), 3)
            or ijk.shape != (len(data), 3) or ijk.dtype.kind not in "iu"
            or (ijk < 0).any() or (ijk >= geo["grid_shape"]).any()):
        raise ValueError("Inconsistent leadfield and geometry")
    return data, names, geo


def export_map(path, values, geo):
    """Save vector magnitude or scalar envelope. Outside the selected domain is zero."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    idx = geo["valid_ijk"]
    v = np.asarray(values, dtype=np.float32)
    if v.shape == (len(idx), 3):
        v = np.linalg.norm(v, axis=1)
    if v.shape != (len(idx),) or not np.isfinite(v).all():
        raise ValueError("Expected one finite scalar or vector per selected voxel")
    dense = np.zeros(tuple(geo["grid_shape"]), np.float32)
    dense[tuple(idx.T)] = v
    img = nib.Nifti1Image(dense, geo["affine"])
    img.header.set_xyzt_units("mm")
    img.set_sform(geo["affine"], code=1)
    nib.save(img, path)
