# FullHead T1 preprocessing

This optional Python workflow segments a whole-head T1 MRI and places the
72 electrodes used by BrainLFNet. Install the [segmentation weights](model/README.md)
and follow the [setup and example commands](../../PREPROCESSING.md#fullhead-t1-with-nnu-net).
The first run downloads and verifies two templates from ROAST v4.0.
Subsequent runs reuse the cached files offline. No ROAST installation is needed.

With FEM as the reference, mean full-field REL-L2 was approximately
**1–4 percentage points** higher with nnU-Net preprocessing than with SPM.
