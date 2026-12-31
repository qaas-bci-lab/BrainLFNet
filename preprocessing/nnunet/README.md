# FullHead T1 preprocessing

This optional Python workflow segments a whole-head T1 MRI and places the
72 electrodes used by BrainLFNet. It requires the [segmentation weights](model/README.md)
and two ROAST resources, `eTPM.nii` and `capInfo.xlsx`. See the
[setup and example commands](../../PREPROCESSING.md#fullhead-t1-with-nnu-net).

## TI montage comparison

In an earlier internal comparison involving 10 subjects and 37 evaluable
regions of interest (ROIs), TI montages selected with the nnU-Net workflow
showed approximately **1–4%** additional loss in the optimization objective
on average relative to montages selected with the SPM workflow. Three
additional ROIs did not meet the minimum size criterion. Losses were larger
for some individual targets.

This estimate concerns the TI optimization objective only. It does not
measure whole-brain field error or guarantee performance for a particular
target. Inspect the masks and verify target-specific results independently.
