# Preparing inputs

## MRI and segmentation

Prepare aligned segmentation and electrode volumes using a suitable
external head-modeling workflow. Start from a T1-weighted MRI with full scalp
coverage and, when available, a co-registered T2 image. Segment the tissues,
check skull and CSF continuity, and fit the 72 disc electrodes to the same
head. A numerical field solve is unnecessary for network inference.

The study used paired T1/T2 data, ROAST v4.0 and SPM12. Consult the
[ROAST project](https://github.com/andypotatohy/roast) for its head-model
and electrode conventions. Verify the tissue mapping and electrode order in
your own outputs. Software versions and fitting algorithms may differ.

## NIfTI contract

Use two 3D integer volumes with the same shape and affine. Preserve the
native physical grid, orient both volumes to RAS+, and include sufficient
padding for the complete cap. Use millimeters. A missing units tag is
interpreted as millimeters. The command does not register or resample inputs.
Use nearest-neighbor interpolation for labels if upstream alignment is required.

| Tissue label | Meaning |
|---|---|
| 0 | Background and air |
| 1 | White matter |
| 2 | Gray matter |
| 3 | Cerebrospinal fluid |
| 4 | Bone |
| 5 | Scalp and other non-brain soft tissue |

The model requires exactly this label convention. If a source segmentation
uses label 6 for air cavities, explicitly map it to 0 after verifying its
meaning. Do not discard extra labels without verifying their origin.

The separate cap volume contains 0 outside the electrodes. Labels 1–72
identify the electrodes in [model_config.json](checkpoints/model_config.json)
in list order, starting at one. C3 is label 33. Iz is label 72. Exclude gel
from this mask. All 72 electrode labels must be present even for partial
inference. Confirm their positions visually. Matching array dimensions alone
cannot establish correct registration or label semantics.

An optional binary `--valid-mask` on the same grid restricts the output to
the intersection with GM/WM. By default inference returns all GM/WM voxels.
The manuscript additionally restricted scoring to voxels with valid FEM
references. Output indexing follows `valid_ijk`, zero-based in the NIfTI
array. Components are along the model grid axes. The affine locates voxels
in space. Do not treat the three components as already rotated into a
different world or scanner frame.

## MNI152 worked example

The [source archive](https://www.bic.mni.mcgill.ca/~vfonov/icbm/2009/mni_icbm152_nlin_asym_09c_nifti.zip)
has SHA-256 `804382e5d68a42ff8096ee845a7600b6658434da762fa67840a149eb25d48bd4`.
The example uses the 2009c asymmetric T1 and T2 volumes. The T1 grid was
oriented to RAS+ and padded by ten voxels per side. T2 was aligned to that
grid. The offline SPM25 workflow used extended tissue priors, tissue cleanup,
landmarks from the SPM transform and a 72-position cap with nominal disc dimensions of
16 mm diameter and 3 mm thickness. Air was mapped to 0. These prepared inputs use a
213 × 249 × 213 grid with 1 mm spacing. They can be used directly.

The test data had approximately 1.20 × 0.9375 × 0.9375 mm spacing. For
custom inputs, the software warns if the grid spacing differs from the
test cohort. It preserves the supplied grid. The standard template
demonstrates the software and does not reproduce an individual from the
study. The offline preprocessing tools are not bundled. See the
[template citations and license](THIRD_PARTY_NOTICES.md).
