# FullHead T1 preprocessing

This optional Python workflow segments a whole-head T1 MRI and places the
72 electrodes used by BrainLFNet. It requires the [segmentation weights](model/README.md)
and two ROAST resources, `eTPM.nii` and `capInfo.xlsx`. See the
[setup and example commands](../../PREPROCESSING.md#fullhead-t1-with-nnu-net).

With FEM as the reference, mean full-field REL-L2 was approximately
**1–4 percentage points** higher with nnU-Net preprocessing than with SPM.
