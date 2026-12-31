# BrainLFNet

BrainLFNet is a deep learning framework for predicting subject-specific
electric-field leadfields from structural MRI. By default, BrainLFNet generates
leadfields for a 10–10 electrode array and can also generalize to previously
unseen electrode positions without retraining or fine-tuning.

The predicted leadfield enables efficient synthesis of electric fields for
different montages and current configurations, supporting both conventional
transcranial electrical stimulation (tES) and temporal interference (TI)
stimulation.

![BrainLFNet workflow on MNI152](examples/mni152/BrainLFNet.gif)

The MNI152 example follows the workflow from MRI segmentation and
electrode placement to leadfield prediction, then uses the same leadfield
for a five-electrode 4 × 1 montage and a two-carrier TI montage.
The animation shows a sample of the matrix rows and the field maps
at z = 36 mm. The sequence is accelerated and the electrode layout is schematic.

[Input preparation](PREPROCESSING.md) · [Model and data](MODEL_CARD.md) · [Template credits](THIRD_PARTY_NOTICES.md)

## Install

From this directory, create and activate a Python 3.10+ virtual environment.
The commands below use a POSIX shell. On Windows use
`.venv\Scripts\activate` in Command Prompt.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

For GPU inference, install a [PyTorch build](https://pytorch.org/get-started/locally/)
compatible with your CUDA driver before installing the requirements.
Full-volume inference is memory intensive. Use `--device cpu` if GPU
memory is insufficient. The BrainLFNet checkpoint is included as an ordinary file.

## Start with your MRI

[Prepare subject-specific inputs](PREPROCESSING.md) with one of two optional
Python commands. Use **ROAST** with MATLAB and SPM12 for the study workflow
(T1 with optional T2). Use **nnU-Net** for T1-only processing without MATLAB
or SPM. The first nnU-Net run downloads two ROAST templates (about 84 MB)
into a local cache. Later runs use the verified cache offline.

After installing the [nnU-Net dependencies and weights](PREPROCESSING.md#fullhead-t1-with-nnu-net),
run this command from the repository root.

```bash
python preprocess.py --backend nnunet --t1 T1.nii.gz --output-dir runs/head
python predict.py --prepared-dir runs/head --output-dir runs/fields
```

Both routes produce aligned masks for the same prediction and synthesis commands.

### Add 10–05 positions

Select additional electrodes by name. Both **nnU-Net** and **ROAST** map
them onto the individual scalp during preprocessing. For example, add two
positions and predict them alongside C3 and F3.

```bash
python preprocess.py --backend nnunet --t1 T1.nii.gz --extra-electrodes AFp3h AFp4h --output-dir runs/extended
python predict.py --prepared-dir runs/extended --only C3 F3 AFp3h AFp4h --output-dir runs/selected
python synthesize.py runs/selected runs/afp3h.nii.gz --column AFp3h
```

Omit `--only` to predict the default array followed by all added sites.
Iz remains the common reference. See [placement and ROAST examples](PREPROCESSING.md#additional-positions)
or supply [your own masks](#custom-electrode-masks).

## Try the MNI152 template

The input MRI is the 1 mm [ICBM 152 nonlinear asymmetric 2009c atlas](https://www.bic.mni.mcgill.ca/ServicesAtlases/ICBM152NLin2009).
This package includes the **prepared tissue and electrode masks**.
The network itself accepts masks. Raw MRI segmentation and electrode
placement happen upstream. No external segmentation software is required
for this example. See [the input guide](PREPROCESSING.md) for details.

The 4 × 1 example uses +2 mA at Cz and −0.5 mA each at C3, C4, Fz and Pz.
The TI example uses FT7–Fp2 and TP7–P8 at 2 mA peak per pair.

Run the nine columns needed for these montages. These commands use CPU, and
each output path must be new.

```bash
python predict.py --tissue examples/mni152/tissue.nii.gz --electrodes examples/mni152/electrodes.nii.gz --only Cz C3 C4 Fz Pz FT7 Fp2 TP7 P8 --device cpu --output-dir runs/mni
python synthesize.py runs/mni runs/c3.nii.gz --column C3
python synthesize.py runs/mni runs/tes.nii.gz --montage examples/tes.json
python synthesize.py runs/mni runs/ti.nii.gz --montage examples/ti.json
```

For a numerical check, inspect MNI (−38, −22, 28) mm, voxel (69, 121, 117).
Expected magnitudes are approximately **0.1650 V/m** for C3–Iz and
**0.1100 V/m** for the 4 × 1 montage. The TI envelope is about **0.3427 V/m**.
Small numerical differences across devices are expected.
See the [example input checksums and dimensions](examples/mni152/README.md).

For the full default array, omit `--only` and use a fresh output directory.

```bash
python predict.py --tissue examples/mni152/tissue.nii.gz --electrodes examples/mni152/electrodes.nii.gz --output-dir runs/full
```

For a smaller software test, generate a geometric phantom and replace the
two input paths above with `runs/fixture/tissue.nii.gz` and
`runs/fixture/electrodes.nii.gz`. The phantom is not anatomical data.

```bash
python examples/phantom.py runs/fixture
```

## Custom electrode masks

The mask determines the location. The name identifies the column in the
output and in montage files. Keep **Iz** as the common reference.
See the [mask requirements](PREPROCESSING.md#custom-electrode-masks).

Given your own aligned binary masks for AFp3h, AFp4h and Iz, predict two
columns without preparing the default array.

```bash
python predict.py --tissue tissue.nii.gz --reference-mask Iz.nii.gz --active-mask AFp3h AFp3h.nii.gz --active-mask AFp4h AFp4h.nii.gz --output-dir runs/custom
python synthesize.py runs/custom runs/afp3h.nii.gz --column AFp3h
```

If you already have a prepared cap, use `--electrodes` to take Iz from it.
With `--active-mask`, only the custom sites are predicted unless you also
select cap sites with `--only`. This example produces C3 followed by AFp3h.

```bash
python predict.py --tissue runs/head/tissue.nii.gz --electrodes runs/head/electrodes.nii.gz --only C3 --active-mask AFp3h AFp3h.nii.gz --output-dir runs/mixed
```

Use the saved names in tES or TI montage files, e.g.
`{"currents_mA": {"AFp3h": 1, "C3": -1}}` for the mixed example.

## Work with the result

| File | Contents |
|---|---|
| `leadfield_gmwm.npy` | Float32 [N, K, 3] response in V/m per mA. K is the number of predicted columns. |
| `leadfield_geometry.npz` | Voxel indices, affine, shape, spacing, ordered active electrode names and Iz reference. |
| `prediction.json` | Field conventions, normalization, model hash, device and selected domain. |
| NIfTI maps | tES magnitude, individual column magnitude or maximum TI envelope in V/m. Voxels outside the selected domain are zero. |

```python
from brainlfnet.nifti import load_prediction
from brainlfnet.synthesis import synthesize_tes, synthesize_ti

L, names, geometry = load_prediction("runs/mni")
E = synthesize_tes(L, {"Cz": 2, "C3": -0.5, "C4": -0.5, "Fz": -0.5, "Pz": -0.5}, names)
A = synthesize_ti(L, {"FT7": 2, "Fp2": -2}, {"TP7": 2, "P8": -2}, names)
```

Here `E` is an [N, 3] vector field and `A` is an [N] scalar envelope.
Signed currents are in mA. Each tES montage and each TI carrier must
independently sum to zero. Include any Iz current explicitly. Iz contributes
no separate column. Unlisted currents are zero. The examples are software
fixtures and do not specify a treatment protocol.

## Scope and attribution

This distribution covers MRI preprocessing, inference, field synthesis and visualization.
See [the model card](MODEL_CARD.md) for the evaluated setting, limitations
and availability of study materials. Please cite the work listed in
[CITATION.cff](CITATION.cff) and acknowledge the [template sources](THIRD_PARTY_NOTICES.md).

## License

The BrainLFNet inference code is distributed under the
[GNU General Public License v3.0](LICENSE) (GPL-3.0-only).

The pretrained BrainLFNet weights are licensed under
[Creative Commons Attribution-ShareAlike 4.0 International](LICENSES/CC-BY-SA-4.0.txt)
(CC BY-SA 4.0). See [model attribution and terms](MODEL_LICENSE.md).

The optional [FullHead T1 segmentation weights](preprocessing/nnunet/model/README.md)
are available under [CC BY-NC-SA 4.0](LICENSES/CC-BY-NC-SA-4.0.txt) for
noncommercial use. The preprocessing code is distributed under GPL v3
with additional permissions for individual files where indicated.

The MNI152 template and associated example data remain subject to their
[original terms](examples/mni152/COPYING). See [third-party notices](THIRD_PARTY_NOTICES.md).

BrainLFNet was developed for scientific research and has not been validated
for clinical use. The authors provide no warranty regarding the accuracy,
reliability or suitability of the software or model for clinical applications.
