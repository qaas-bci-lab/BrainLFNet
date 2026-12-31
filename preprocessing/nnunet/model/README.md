# FullHead T1 segmentation weights

The BrainLFNet authors trained this separate nnU-Net v2 model for whole-head
T1 segmentation. It is optional. The BrainLFNet leadfield predictor can
also use masks prepared with ROAST or supplied directly.

- Dataset501_FullHeadT1, 64 training cases according to the training metadata.
- 3d_fullres, fold_all, nnUNetTrainer_250epochs. Single T1 input.
- The original final checkpoint has SHA-256
  `8c1b58d0798fdde3d2df8bb737a0594f1798174fe7b78338126df7b403d20777`.
- `fullhead_t1.pt` is the extracted network state dictionary. All 292 tensors
  retain their original values and precision. Optimizer state, training
  arguments and training logs were removed. See [SHA256SUMS](SHA256SUMS).
  The adapter loads tensors using `weights_only=True`. Git checkouts require
  Git LFS. The full file is 123,217,562 bytes.

## Label interpretation

The original [dataset metadata](dataset.json) names channel 1 as GM and
channel 2 as WM. In comparisons of this trained checkpoint with reference
segmentations, the observed order was **1 WM, 2 GM**. The adapter preserves
the training metadata used by nnU-Net, verifies the checkpoint digest, and
uses the observed order in probability cleanup. Changing model files or
reversing those labels can change the predicted fields. Inspect the tissue
masks before use. The [fixed offsets](calibration.json) adjust extracranial
class probabilities. The cleanup restores the original WM, GM and CSF masks.

## Attribution and terms

Credit the [BrainLFNet authors](../../../CITATION.cff) for these segmentation
parameters and the original data contributors, Andrew Birnbaum and
collaborators, for [Full-Head MRI and Segmentation of Stroke Patients](https://www.kaggle.com/datasets/andrewbirnbaum/full-head-mri-and-segmentation-of-stroke-patients).
See their [release and citation instructions](https://github.com/lkshrsch/multiaxial_brain_segmenter).
No training images or third-party segmentation weights are included.
Please also cite [nnU-Net](https://doi.org/10.1038/s41592-020-01008-z).

The FullHead T1 weights, deployment calibration and model configuration
are distributed under [CC BY-NC-SA 4.0](../../../LICENSES/CC-BY-NC-SA-4.0.txt).
Give attribution, link to the license and identify your changes. Use these
materials only for noncommercial purposes and share adaptations under the
same license as specified in the [terms](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The [BrainLFNet leadfield weights](../../../MODEL_LICENSE.md) have separate terms.
