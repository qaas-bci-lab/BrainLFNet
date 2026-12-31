# BrainLFNet inference model

## Intended use

Research on fast electric-field prediction and current-pattern screening.
BrainLFNet accepts the default 72-position 10–10 array,
[additional 10–05 positions](PREPROCESSING.md#additional-positions) or
[custom electrode masks](PREPROCESSING.md#custom-electrode-masks).
Each forward pass uses six one-hot tissue channels and two binary masks
for the active site and Iz to predict a three-component response per voxel.
The electrode name is used only to identify the resulting column.

- Three-dimensional residual encoder–decoder with multiscale source
  re-injection and a dilated bottleneck, base width 16, 5,914,595 parameters.
- One EMA state dictionary (epoch 99, seed 20262). The checkpoint contains
  97 tensors and no optimizer, dataset paths or training arguments.
- The inference code multiplies the raw network output by
  0.11916366219520569 once. Each column represents +1 mA at its active site
  and −1 mA at Iz. For a balanced current vector in mA, omit the Iz coefficient
  when multiplying the leadfield by the currents.
- For two independent carriers, the output is the maximum, over unit directions,
  of twice the smaller absolute projection onto that direction. This operation
  is nonlinear in the two vector fields. See [Grossman et al.](https://doi.org/10.1016/j.cell.2017.05.024).

## Development and evaluation

The original cohort comprised 108 IXI Hammersmith participants, split into
70 training, 17 validation and 21 held-out test subjects. The model was
trained for 100 epochs using AdamW with batch size one and four accumulation
steps. A cosine schedule reduced the learning rate from 0.0004 to 0.000001.
Weight decay was 0.0001 and gradient clipping was 1.0. Training queried
one quarter of valid brain voxels per column per epoch, and validation
used a fixed one-sixteenth sample. Validation vector relative L2 error
selected the EMA checkpoint. The full held-out evaluation used all 71 columns
on the valid GM/WM support with FP64 potential differencing for the FEM
reference. The model weights were unchanged by this reference re-evaluation.

### Generalization to unseen electrode positions

Without retraining or fine-tuning, the same checkpoint achieved a vector
REL-L2 of **0.121 ± 0.009** against FEM at 12 previously unseen 10–05
positions in the 21 held-out subjects. We computed one relative L2 error
over all 12 columns per subject and report the mean ± SD across subjects.
The evaluation retained Iz as the reference and used the same disc
geometry (16 mm diameter, 3 mm thickness).

Both preprocessing routes can place additional candidates by name.
The study evaluated AFp3h, AFp4h, FFC3h, FFC4h, CCP3h, CCP4h, FTT7h,
FTT8h, PPO3h, PPO4h, POO3h and POO4h using ROAST. The reported error
applies to these positions and the study workflow. Other template sites
and the optional nnU-Net workflow require separate validation.

## Data and reproducibility

The [IXI Dataset](https://brain-development.org/ixi-dataset/) is available
from its original provider under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
This package provides inference code, a BrainLFNet checkpoint, ordered electrode names,
example masks, tES/TI synthesis, NIfTI export and tests. The MNI152 example is separate from the IXI cohort.

The study's participant-level split manifest, derived FEM reference fields,
training pipelines, comparison models, ablations, optimization
experiments and statistical evaluation scripts are not distributed here.
The cohort counts and seed alone cannot reconstruct the participant split.
The supplied checks test the inference software. They do not rerun the
complete study.

The optional [MRI preparation tools](PREPROCESSING.md) produce compatible
input volumes. The FullHead T1 segmentation model is a separate convenience
option. It was not used to train or evaluate the published BrainLFNet model.

## Limits

Outputs estimate an isotropic numerical reference and inherit its segmentation,
conductivity and electrode assumptions. Performance on other imaging protocols,
tissue definitions, arbitrary layouts, electrode geometries or reference
conventions remains unverified. Maximal field location, local
dose and off-target exposure can vary even with good global agreement.
Confirm consequential configurations independently. This software provides
no clinical recommendations, safety limits or evidence of efficacy.
