"""Full-head T1 segmentation, template registration and electrode placement."""
import hashlib
import json
import os

import nibabel as nib
import torch

from .field_of_view import match_spacing, trim_neck
from .inference import MODEL_ROOT, predict_tissues
from .labels import (
    apply_probability_bias,
    extend_inferior_padding,
    preserve_intracranial_labels,
    roast_postprocess,
)
from .placement import STANDARD_1010, place_electrodes, write_ras_padded
from .registration import register_python

WEIGHTS_SHA256 = "9c174395ac2e3aa9168f7c11999df468578580c357423347b20015d759d96ac4"


def checked_calibration():
    manifest = (MODEL_ROOT / "SHA256SUMS").read_text(encoding="utf-8")
    expected_files = {
        name: digest for digest, name in (line.split() for line in manifest.splitlines())
    }
    for name in ("fullhead_t1.pt", "dataset.json", "plans.json", "calibration.json"):
        expected = expected_files[name]
        if hashlib.sha256((MODEL_ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(
                f"Unexpected {name}. Check model files and run git lfs pull for weights."
            )
    config = json.loads((MODEL_ROOT / "calibration.json").read_text(encoding="utf-8"))
    if (
        config["checkpoint_sha256"] != WEIGHTS_SHA256
        or expected_files["fullhead_t1.pt"] != WEIGHTS_SHA256
        or config["model_label_order"] != "verified"
        or config["preserve_uncalibrated_intracranial"] is not True
    ):
        raise ValueError("Expected the verified FullHead T1 checkpoint and label calibration")
    return config["log_probability_bias"]


def run(t1, resources, work, names, device, auto_crop, extras=()):
    if tuple(names) != tuple(STANDARD_1010):
        raise ValueError("Cap ordering differs from the BrainLFNet checkpoint")
    bias = checked_calibration()
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.device(device).type not in ("cuda", "cpu"):
        raise ValueError("Expected a CUDA or CPU device")
    os.environ.setdefault("nnUNet_compile", "false")
    for key in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        os.environ.setdefault(key, str(work / key))
    scan = match_spacing(t1, work / "resampled.nii.gz") if auto_crop else t1
    padded = work / "padded.nii"
    reference = write_ras_padded(scan, padded, 10)
    print(f"Segmenting T1 on {device}", flush=True)
    _, probabilities = predict_tissues(padded, MODEL_ROOT, device=device)
    original = roast_postprocess(probabilities)
    adjusted = roast_postprocess(apply_probability_bias(probabilities, bias))
    del probabilities
    labels = preserve_intracranial_labels(adjusted, original)
    crop = None
    if auto_crop:
        reference, labels, crop = trim_neck(reference, labels)
        if crop["applied"]:
            nib.save(reference, padded)
    tissue = work / "labels.nii"
    image = nib.Nifti1Image(extend_inferior_padding(labels, 10), reference.affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, tissue)
    print(f"Registering template and fitting {len(names) + len(extras)} electrodes", flush=True)
    points = register_python(padded, resources / "eTPM.nii")
    cap = place_electrodes(tissue, points, resources / "capInfo.xlsx", work, extras)
    return (
        tissue,
        cap,
        dict(weights_sha256=WEIGHTS_SHA256, device=device, resampled=scan != t1, crop=crop),
    )
