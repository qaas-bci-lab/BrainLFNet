# From structural MRI to BrainLFNet inputs

Start with an unstripped whole-head T1-weighted MRI in millimeters, including
the scalp and face. Use 3D NIfTI (.nii or .nii.gz) in the correct orientation.
A brain-only scan cannot establish scalp positions. Use a fresh output folder
on a local disk. The program stages MRI data there temporarily. Keep MRI data,
masks, logs, and subject results private.

Both routes use a 72-position 10–10 cap with 16 mm diameter, 3 mm thick discs.
Both can also [place additional 10–05 electrodes](#additional-positions).
They stop before meshing and FEM. Choose the route explicitly. A failed run
does not switch methods.

## ROAST with SPM12

This route is closest to the study, which used T1 **and** T2. T1 alone is
also supported. Install the base Python requirements, a licensed MATLAB
installation supporting [batch execution](https://www.mathworks.com/help/matlab/ref/matlabwindows.html),
and [ROAST v4.0](https://github.com/andypotatohy/roast) with its bundled SPM12
and required toolboxes. Use the release layout containing `start_seg.m`,
`electrodePlacement.m`, `lib/spm12`, `capInfo.xlsx`, and `eTPM.nii`.
Use a local ASCII path for the software and the work folder.

```bash
python preprocess.py --backend roast --t1 T1.nii.gz --t2 T2.nii.gz --roast-dir /path/to/roast --output-dir runs/head
```

Omit `--t2` if unavailable. Pass `--matlab "/path/to/matlab"` if MATLAB is
outside PATH. Python runs [prepare_head.m](preprocessing/roast/prepare_head.m)
in the background. The script calls ROAST functions for RAS orientation,
10-voxel padding, optional T2 realignment, segmentation, tissue cleanup,
landmark mapping and electrode placement. It reads electrode names from the
BrainLFNet checkpoint configuration. No ROAST source edits, custom location
file, SPM Standalone installation or separate MATLAB Runtime are needed.
The adapter uses upstream internal functions. Check compatibility before
changing ROAST versions.

## FullHead T1 with nnU-Net

This [Python workflow](preprocessing/nnunet/README.md) runs without MATLAB,
SPM or a ROAST installation.

Install the CPU or CUDA build of PyTorch appropriate for your system first.
For Git checkouts install [Git LFS](https://git-lfs.com/) and run
`git lfs pull` to fetch the [FullHead weights](preprocessing/nnunet/model/README.md).
Skip this step when the archive contains the full weights.

```bash
python -m pip install -r requirements-nnunet.txt
python preprocess.py --backend nnunet --t1 T1.nii.gz --output-dir runs/head
```

### First run and offline use

On first use, the program downloads two files (about 84 MB in total) directly
from the pinned ROAST v4.0 release. See the [upstream terms](THIRD_PARTY_NOTICES.md#roast).
The requests contain no MRI data. Each file is checked against its expected
[size and SHA-256 digest](preprocessing/resources.py) before it enters the cache.

- The default cache is `~/.cache/brainlfnet/roast-v4.0` under your home directory.
  Set `BRAINLFNET_CACHE_DIR` to change the parent of `roast-v4.0`.
- With valid cached files, installed dependencies and both model weights present,
  repeat the command offline with a new output directory. Only missing or
  invalid cached files trigger another download.
- For a first run on an offline machine, transfer
  [eTPM.nii](https://raw.githubusercontent.com/andypotatohy/roast/5d71b76183e75debdb19a5dd8e233aa6c9fe5ece/eTPM.nii)
  and [capInfo.xlsx](https://raw.githubusercontent.com/andypotatohy/roast/5d71b76183e75debdb19a5dd8e233aa6c9fe5ece/capInfo.xlsx)
  to one folder. Add `--roast-dir /path/to/folder` to the nnU-Net command.
  This reads only the specified files and fails if either is missing or invalid.
  An existing ROAST v4.0 root also works.

### Device and field of view

Use a different output directory when comparing routes. Select `--device cpu`
or `--device cuda:0` to override automatic device selection. The default
matches the study spacing while preserving scan directions, pads the MRI,
then segments the head. Inferior coverage is shortened where possible,
retaining a 20 mm margin below sustained brain coverage plus padding.
This is a field-of-view heuristic. Inspect inferior anatomy. For already
prepared scans, `--no-auto-crop` skips both spacing adjustment and neck
trimming. RAS reorientation and 10-voxel padding still apply.

The T1 model, probability cleanup, Python template registration and cap
fitting differ from the study workflow. Tissue boundaries, field maps and
local dose may change. Inspect results independently before using either
route in research. The BrainLFNet paper's performance estimates do not
validate this alternative pipeline.

## Additional positions

Append `--extra-electrodes` and the desired 10–05 names to either preparation
command. For example, choose one of these routes.

```bash
python preprocess.py --backend roast --roast-dir /path/to/roast --t1 T1.nii.gz --extra-electrodes AFp3h AFp4h --output-dir runs/extended
python preprocess.py --backend nnunet --t1 T1.nii.gz --extra-electrodes AFp3h AFp4h --output-dir runs/extended
```

Use scalp positions from the `10-05` sheet of the verified ROAST
`capInfo.xlsx`. Names are matched case-insensitively during preparation.
Omit sites already in the [default array](checkpoints/model_config.json),
including Iz. Landmarks (LPA, RPA, Nz), legacy aliases (T3–T6) and
extended Ex sites are excluded. No additional template download is needed.

The default `electrodes.nii.gz` retains its original labels. Each added
site has its own binary mask in `extra_electrodes/<NAME>.nii.gz`.
`centroids.tsv` lists all positions. Use the canonical names recorded in
`preparation.json` for prediction and montage files.

```bash
python predict.py --prepared-dir runs/extended --only AFp3h C3 AFp4h --output-dir runs/selected
```

The columns follow the order in `--only`. Omitting this option predicts
the default active sites followed by the additional positions in request
order. All use the same Iz. Neighboring candidates can overlap because
they are modeled independently. Check physical separation before combining
sites in a montage. Inspect all masks on the subject's anatomy.

## Inspect and predict

Check `tissue.nii.gz` and `electrodes.nii.gz` together in a NIfTI viewer.
Inspect scalp coverage, skull and CSF continuity, orientation, inferior
cuts and cap positions. `centroids.tsv` lists electrode mask centers in
world RAS millimeters. `preparation.json` records the method, input
modalities, channel order, and number of shared scalp/electrode voxels.
ROAST may assign both labels at the scalp surface. We preserve the separate
channels. Inspect reported contacts, placement warnings and image boundaries.

```bash
python predict.py --prepared-dir runs/head --only Cz C3 C4 Fz Pz FT7 Fp2 TP7 P8 --device cpu --output-dir runs/fields
python synthesize.py runs/fields runs/tes.nii.gz --montage examples/tes.json
python synthesize.py runs/fields runs/ti.nii.gz --montage examples/ti.json
```

For all prepared positions, omit `--only` in the command above. Reuse the prediction folder for
new montages whose active columns are available. Existing mask files from
other workflows can be used directly if they meet the contract below.

## NIfTI contract

Use 3D integer volumes with the same shape and affine. Preserve the
native physical grid, orient all volumes to RAS+, and include sufficient
padding for the electrodes. Use millimeters. A missing units tag is
interpreted as millimeters. The prediction command does not register or resample inputs.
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

For `--electrodes`, the default cap volume contains 0 outside the electrodes. Labels 1–72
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

## Custom electrode masks

For positions outside the template or to supply your own placement,
prepare masks on the same grid as the tissue volume. Each
`--active-mask NAME FILE` takes a distinct name and a binary NIfTI file
(1 inside the electrode, 0 elsewhere, excluding gel). Use the same disc
geometry as in the [evaluation](MODEL_CARD.md#generalization-to-unseen-electrode-positions).

Supply Iz either as label 72 in `--electrodes` or as a separate binary
`--reference-mask`. The latter needs no cap and accepts only custom sites.
Each mask must be nonempty and must avoid brain, CSF and bone. Active
masks must not overlap Iz. Check placement visually, including Iz and
the spacing between electrodes used together. The software cannot infer
an anatomical position from a name or verify that a mask is at Iz.

See [prediction examples](README.md#custom-electrode-masks).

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
study. See the
[template citations and license](THIRD_PARTY_NOTICES.md).
