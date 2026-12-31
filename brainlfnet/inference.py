"""Inference from aligned integer tissue and electrode volumes."""
import hashlib
import json
from pathlib import Path
import tempfile
import warnings

import nibabel as nib
import numpy as np
import torch

from .model import BrainLFNet

MODEL_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
CONFIG = json.loads((MODEL_DIR / "model_config.json").read_text(encoding="utf-8"))
ELECTRODES = tuple(CONFIG["electrodes"])
WEIGHTS = MODEL_DIR / "brainlfnet_ema.pt"
if len(set(ELECTRODES)) != 72 or ELECTRODES[-1] != CONFIG["reference"] or ELECTRODES[-1] != "Iz":
    raise ValueError("Expected 72 unique electrode labels with Iz last")


def load_model(checkpoint=WEIGHTS, device="cpu"):
    path = Path(checkpoint)
    if hashlib.sha256(path.read_bytes()).hexdigest() != CONFIG["sha256"]:
        raise ValueError("Weights do not match the release SHA-256 in model_config.json")
    model = BrainLFNet(base_channels=CONFIG["base_channels"])
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def read_mask(path, maximum, reference=None):
    img = nib.load(str(path))
    if len(img.shape) != 3 or min(img.shape) < 16:
        raise ValueError(f"{path}: expected a 3D volume with at least 16 voxels per axis")
    if not np.isfinite(img.affine).all() or nib.aff2axcodes(img.affine) != ("R", "A", "S"):
        raise ValueError(f"{path}: expected finite RAS+ geometry")
    if img.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError(f"{path}: spatial units must be millimeters")
    if reference is not None and (img.shape != reference.shape or
                                  not np.allclose(img.affine, reference.affine, atol=1e-4, rtol=0)):
        raise ValueError(f"{path}: shape or affine differs from the tissue mask")
    data = np.asarray(img.dataobj)
    if (data.dtype.kind not in "uif" or not np.isfinite(data).all() or
            data.min() < 0 or data.max() > maximum or not np.equal(data, np.floor(data)).all()):
        raise ValueError(f"{path}: expected integer labels in [0, {maximum}]")
    return img, data.astype(np.uint8)


def _electrode_mask(path, image, tissue):
    _, mask = read_mask(path, 1, image)
    if not mask.any():
        raise ValueError(f"{path}: empty electrode mask")
    labels = tissue[mask != 0]
    if np.any((labels != 0) & (labels != 5)):
        raise ValueError(f"{path}: electrode overlaps brain, CSF or bone")
    return mask


def inputs(tissue_path, electrode_path, valid_mask=None, *, reference_mask=None):
    if (electrode_path is None) == (reference_mask is None):
        raise ValueError("Supply either the default cap or a binary Iz mask")
    image, tissue = read_mask(tissue_path, 5)
    spacing = nib.affines.voxel_sizes(image.affine)
    template = MODEL_DIR.parent / "examples" / "mni152"
    is_template = (
        Path(tissue_path).resolve() == template / "tissue.nii.gz"
        and (electrode_path is None or Path(electrode_path).resolve() == template / "electrodes.nii.gz")
        and np.allclose(spacing, 1.0)
    )
    if not is_template and not np.allclose(spacing, [1.20, 0.9375, 0.9375], atol=0.01, rtol=0):
        warnings.warn("Spacing differs from the test cohort. No resampling is performed.")
    if reference_mask is not None:
        cap = _electrode_mask(reference_mask, image, tissue) * 72
    else:
        _, cap = read_mask(electrode_path, 72, image)
        missing = np.setdiff1d(np.arange(1, 73), np.unique(cap))
        if missing.size:
            raise ValueError(f"Missing electrode labels: {missing.tolist()}")
    keep = (tissue == 1) | (tissue == 2)
    if valid_mask is not None:
        _, valid = read_mask(valid_mask, 1, image)
        keep &= valid.astype(bool)
    if not keep.any():
        raise ValueError("No GM/WM voxels in the selected domain")
    return image, tissue, cap, np.argwhere(keep).astype(np.int32)


def columns(only=None):
    names = ELECTRODES[:-1] if only is None else tuple(only)
    if not names or len(set(names)) != len(names) or not set(names) <= set(ELECTRODES[:-1]):
        raise ValueError("Choose distinct active electrodes from model_config.json (Iz excluded)")
    return names


def active_names(names):
    """Validate the ordered names of predicted columns, including custom sites."""
    if isinstance(names, str):
        raise ValueError("Expected a sequence of active electrode names")
    names = tuple(names)
    seen = {"iz"}
    for name in names:
        if (not isinstance(name, str) or not name or name.strip() != name
                or not name.isprintable() or name.casefold() in seen):
            raise ValueError("Supply distinct, nonempty active names (Iz excluded)")
        seen.add(name.casefold())
    if not names:
        raise ValueError("At least one active electrode is required")
    return names


@torch.inference_mode()
def predict_columns(model, tissue, cap, ijk, names, *, active_masks=None, image=None):
    device = next(model.parameters()).device
    volume = torch.empty((1, 8, *tissue.shape), device=device, dtype=torch.float32)
    labels = torch.from_numpy(tissue).to(device)
    for i in range(6):
        volume[0, i] = labels == i
    electrodes = torch.from_numpy(cap).to(device)
    volume[0, 7] = electrodes == 72
    query = torch.as_tensor(ijk, device=device, dtype=torch.long)[None]
    for name in names:
        if active_masks and name in active_masks:
            mask = _electrode_mask(active_masks[name], image, tissue)
            if np.any(cap[mask != 0] == 72):
                raise ValueError(f"{name}: active mask overlaps Iz")
            volume[0, 6] = torch.from_numpy(mask).to(device)
        else:
            volume[0, 6] = electrodes == ELECTRODES.index(name) + 1
        field = (model(volume, query)[0] * CONFIG["e_scale"]).cpu().numpy()
        if not np.isfinite(field).all():
            raise FloatingPointError(f"Nonfinite output for {name}")
        yield field


def predict_prepared(prepared_dir, output_dir, *, only=None, valid_mask=None,
                     checkpoint=WEIGHTS, device="cpu"):
    """Read a preprocess.py directory. Preserve the requested column order."""
    folder = Path(prepared_dir)
    info = json.loads((folder / "preparation.json").read_text(encoding="utf-8"))
    if info.get("electrodes") != list(ELECTRODES):
        raise ValueError("Prepared cap does not match the default electrode order")
    extras = info.get("extra_electrodes", [])
    if not isinstance(extras, list) or not all(
        isinstance(n, str) and n.isascii() and n.isalnum() for n in extras
    ):
        raise ValueError("Invalid prepared electrode names")
    available = active_names([*columns(), *extras])
    names = available if only is None else active_names(only)
    masks = {}
    for name in names:
        if name not in available:
            raise ValueError(f"No prepared electrode for {name!r}")
        if name in extras:
            path = folder / "extra_electrodes" / f"{name}.nii.gz"
            if not path.is_file():
                raise FileNotFoundError(path)
            masks[name] = path
    return _predict(folder / "tissue.nii.gz", folder / "electrodes.nii.gz", output_dir,
                    names, masks, None, valid_mask, checkpoint, device)


def predict(tissue, electrodes, output_dir, *, valid_mask=None, only=None,
            active_masks=None, reference_mask=None, checkpoint=WEIGHTS, device="cpu"):
    """Predict cap columns selected by only, then each name in the active_masks mapping.

    With custom masks, cap columns are opt-in. Pass electrodes=None and a binary
    Iz reference_mask to run without the default cap.
    """
    if active_masks is not None and not isinstance(active_masks, dict):
        raise ValueError("Supply active_masks as a dictionary of names and mask paths")
    if reference_mask is not None and (not active_masks or only is not None):
        raise ValueError("A binary Iz reference requires custom active masks and no cap columns")
    custom = tuple(active_masks) if active_masks is not None else ()
    standard = () if custom and only is None else columns(only)
    names = active_names(standard + custom)
    return _predict(tissue, electrodes, output_dir, names, active_masks, reference_mask,
                    valid_mask, checkpoint, device)


def _predict(tissue, electrodes, output_dir, names, active_masks, reference_mask,
             valid_mask, checkpoint, device):
    out = Path(output_dir)
    if out.exists():
        raise FileExistsError(f"Choose a new prediction directory: {out}")
    image, labels, cap, ijk = inputs(tissue, electrodes, valid_mask, reference_mask=reference_mask)
    model = load_model(checkpoint, device)
    shape = (len(ijk), len(names), 3)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "prediction"
        stage.mkdir()
        arr = np.lib.format.open_memmap(stage / "leadfield_gmwm.npy", mode="w+",
                                        dtype=np.float32, shape=shape)
        try:
            fields = predict_columns(model, labels, cap, ijk, names, active_masks=active_masks,
                                     image=image)
            for j, field in enumerate(fields):
                arr[:, j] = field
                print(f"{j+1}/{len(names)}  {names[j]} – Iz", flush=True)
            arr.flush()
        finally:
            del arr
        np.savez_compressed(stage / "leadfield_geometry.npz", valid_ijk=ijk,
                            grid_shape=image.shape, affine=image.affine,
                            voxel_size_mm=nib.affines.voxel_sizes(image.affine),
                            active_electrodes=names, reference="Iz")
        meta = dict(shape=shape, columns=names, reference="Iz", units="V/m per mA",
                    components="model grid x,y,z", weights_sha256=CONFIG["sha256"],
                    e_scale=CONFIG["e_scale"], masked=valid_mask is not None, device=str(device))
        if active_masks:
            meta.update(custom_columns=list(active_masks),
                        reference_source="mask" if reference_mask else "cap")
        (stage / "prediction.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        stage.rename(out)
    return out
