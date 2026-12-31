# FullHead T1 preprocessing

This optional Python workflow segments a whole-head T1 MRI and places the
72 electrodes used by BrainLFNet. It requires the [segmentation weights](model/README.md)
and two ROAST resources, `eTPM.nii` and `capInfo.xlsx`. See the
[setup and example commands](../../PREPROCESSING.md#fullhead-t1-with-nnu-net).

## TI montage comparison

In an earlier comparison, TI montages selected with nnU-Net showed an average
additional loss of approximately **1%–4%** in the optimization objective
relative to those selected with SPM.
