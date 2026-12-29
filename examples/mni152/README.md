# MNI152 example inputs

These masks were prepared from the 1 mm ICBM 152 nonlinear asymmetric
2009c [archive](https://www.bic.mni.mcgill.ca/~vfonov/icbm/2009/mni_icbm152_nlin_asym_09c_nifti.zip).
The MRI source files are `mni_icbm152_t1_tal_nlin_asym_09c.nii` and
`mni_icbm152_t2_tal_nlin_asym_09c.nii`. The full raw images are available
from the provider.

The masks have 213 × 249 × 213 voxels in RAS+ with a 1 mm grid and origin
at voxel (107, 143, 89), using zero-based indices. They were generated with
SPM25 Standalone 25.01.02 and a 72-position 10–10 cap fit. See the
[preparation steps](../../PREPROCESSING.md) and [usage](../../README.md).

| File | SHA-256 |
| --- | --- |
| `tissue.nii.gz` | `bb11e3c2ea937b3dc13f0e3845939a86581016b5441e51c51704c20f89704a7c` |
| `electrodes.nii.gz` | `94df81845890d60b96926bd70bc4924f906137fd932065cc8c644e5cbe5cedfd` |

The default GM/WM support contains 1,403,838 voxels. The nine-column
example should produce an array of shape (1403838, 9, 3). The full array
has shape (1403838, 71, 3) and requires about 1.2 GB of disk space.
Use the Python output for numerical work. No FEM reference is provided for this template.

Keep the [McGill notice](COPYING) with these materials. See the
[atlas references](../../THIRD_PARTY_NOTICES.md).
