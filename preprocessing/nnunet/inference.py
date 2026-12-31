"""Inference from the shipped fold_all checkpoint, without installing a trainer."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np

from .labels import METADATA_LABELS

MODEL_ROOT = Path(__file__).resolve().parent / "model"


def read_native_input(path: Path, reader) -> tuple[np.ndarray, dict]:
    """Preserve the SPM grid when ITK rejects a sheared NIfTI sform.

    nnU-Net array inference uses voxel data and spacing, not direction cosines.
    Export is performed by our nibabel writer with the original full affine.
    This avoids silently orthogonalizing the header or resampling the MRI.
    """
    try:
        return reader.read_images([str(path)])
    except RuntimeError as error:
        if "orthonormal direction cosines" not in str(error):
            raise
    image = nib.load(str(path), mmap=False)
    if len(image.shape) != 3:
        raise ValueError("Expected a 3D T1 volume")
    spacing = np.linalg.norm(image.affine[:3, :3], axis=0)
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Invalid native NIfTI voxel spacing")
    return image.get_fdata(dtype=np.float32).transpose(2, 1, 0)[None].copy(), {
        "spacing": spacing[::-1].tolist(),
        "native_nifti_affine": image.affine.tolist(),
        "geometry_reader": "nibabel fallback for nonorthogonal sform; original voxel grid retained",
    }


def predict_tissues(
    padded_t1: Path,
    model_root: Path,
    *,
    device: str = "cuda:0",
    checkpoint_name: str = "fullhead_t1.pt",
    mirroring: bool = True,
    step_size: float = 0.5,
    threads: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    if not 0 < step_size <= 1 or threads < 1:
        raise ValueError("step_size must be in (0,1] and threads must be positive")
    torch.set_num_threads(threads)
    model_root = model_root.resolve()
    dataset = json.loads((model_root / "dataset.json").read_text(encoding="utf-8"))
    if dataset["labels"] != METADATA_LABELS or dataset["channel_names"] != {"0": "T1"}:
        raise ValueError("This adapter requires the supplied T1-only model metadata")

    checkpoint_path = model_root / checkpoint_name
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    plans = PlansManager(json.loads((model_root / "plans.json").read_text(encoding="utf-8")))
    configuration = plans.get_configuration("3d_fullres")
    network = get_network_from_plans(
        configuration.network_arch_class_name,
        configuration.network_arch_init_kwargs,
        configuration.network_arch_init_kwargs_req_import,
        1,
        plans.get_label_manager(dataset).num_segmentation_heads,
        deep_supervision=False,
    )
    # The shipped custom trainer only changes the epoch count. Reconstruct its
    # unchanged network directly so site-packages and model assets stay intact.
    predictor = nnUNetPredictor(
        tile_step_size=step_size,
        use_mirroring=mirroring,
        perform_everything_on_device=False,
        device=torch.device(device),
    )
    predictor.manual_initialization(
        network,
        plans,
        configuration,
        [state],
        dataset,
        "nnUNetTrainer_250epochs",
        (0, 1, 2),
    )
    reader = plans.image_reader_writer_class()
    data, properties = read_native_input(padded_t1, reader)
    segmentation, probabilities = predictor.predict_single_npy_array(
        data,
        properties,
        save_or_return_probabilities=True,
    )
    # SimpleITK training uses z,y,x arrays; exported SegandElec volumes use x,y,z.
    if plans.plans["image_reader_writer"] != "SimpleITKIO":
        raise ValueError("Unexpected model reader; axis conversion needs verification")
    segmentation = np.asarray(segmentation).transpose(2, 1, 0).copy()
    probabilities = np.asarray(probabilities).transpose(0, 3, 2, 1).copy()
    if segmentation.shape != nib.load(str(padded_t1)).shape:
        raise RuntimeError("Prediction was not restored to the native padded grid")
    return segmentation, probabilities
