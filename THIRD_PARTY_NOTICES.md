# Third-party notices

## Standard MRI

The example masks and workflow illustration derive from the McConnell Brain Imaging Centre’s
[ICBM 152 nonlinear asymmetric 2009c template](https://www.bic.mni.mcgill.ca/ServicesAtlases/ICBM152NLin2009).
The upstream distribution is [the 1 mm NIfTI archive](https://www.bic.mni.mcgill.ca/~vfonov/icbm/2009/mni_icbm152_nlin_asym_09c_nifti.zip).
Its original notice is included in [examples/mni152/COPYING](examples/mni152/COPYING)
and embedded in the GIF. Retain it with copies.
The template is separate from the software license.

Please cite both atlas references when using the example data.

- V. S. Fonov et al., “Unbiased average age-appropriate atlases for pediatric studies,” NeuroImage, 2011. [DOI](https://doi.org/10.1016/j.neuroimage.2010.07.033)
- V. S. Fonov et al., “Unbiased nonlinear average age-appropriate brain templates from birth to adulthood,” NeuroImage, 2009. [DOI](https://doi.org/10.1016/S1053-8119%2809%2970884-5)

## Tools and research resources

- The example uses masks generated offline with SPM25 and a ROAST-compatible
  preprocessing workflow. SPM, MATLAB Runtime, ROAST, tissue priors and external
  executables are not bundled. See [SPM](https://www.fil.ion.ucl.ac.uk/spm/) and
  [Huang et al., 2019](https://doi.org/10.1088/1741-2552/ab208d).
- For the temporal interference envelope, see [Grossman et al., 2017](https://doi.org/10.1016/j.cell.2017.05.024).
- The study used the [IXI Dataset](https://brain-development.org/ixi-dataset/)
  from Imperial College London and collaborators under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
  No individual IXI images are included in the package.
- PyTorch, NumPy and NiBabel are installed separately and retain their own licenses.

## Optional MRI preprocessing

The [preprocessing](PREPROCESSING.md) code uses [GPL v3](LICENSE).
Adapted files carry their own notices. The inference code keeps its existing GPL v3
license. The combined source can be used under GPL v3. The model weights
and template materials retain their separate terms.

### ROAST

[ROAST](https://github.com/andypotatohy/roast) v4.0,
copyright Yu (Andy) Huang, Parra Lab at CCNY.
On 2026-12-31 the BrainLFNet contributors adapted the following operations
for Python use, including a MATLAB batch entry point and a separate Python
implementation of tissue cleanup and cap placement for the nnU-Net path.

- Spatial preparation, SPM settings and landmark mapping follow
  `convertToRAS.m`, `zeroPadding.m`, `start_seg.m`, `realignT2.m` and `roast.m`.
- Tissue cleanup adapts `segTouchup.m`. Additional upstream credits include
  Yu Huang and Chris Thomas (Soterix Medical Inc., June 2017),
  Yu Huang and Lucas C. Parra (Neural Engineering Lab, City College of New York,
  August 2011), and Zhewei Jiang and Jacek Dmochowski (same lab, July 2010).
- The geometry and mask routines adapt `fitCap2individual.m`, `cleanScalp.m`,
  `placeAndModelElectrodes.m`, `electrodePlacement.m`, `drawCylinder.m`
  and `generateElecMask.m`.

See the [upstream license](https://github.com/andypotatohy/roast/blob/v4.0/LICENSE.md)
and [project notices](https://github.com/andypotatohy/roast/blob/v4.0/README.md).
ROAST identifies GPL v3 or later for its scripts and states an intended
non-commercial use. Check with the upstream maintainers if the scope matters
to your use. This repository does not grant rights to the separately supplied
`eTPM.nii` or `capInfo.xlsx`. The nnU-Net path retrieves the unmodified files from
[ROAST v4.0](https://github.com/andypotatohy/roast/tree/5d71b76183e75debdb19a5dd8e233aa6c9fe5ece)
on first use unless a local directory is supplied. No ROAST
library binaries, SPM installation or MATLAB Runtime files are included.
Please cite [Huang et al., 2019](https://doi.org/10.1088/1741-2552/ab208d).

### Registration and segmentation

The BrainLFNet authors adapted the probability-template affine registration
algorithm and priors from [SPM](https://github.com/spm/spm) for NumPy/SciPy
on 2026-12-31. See [spm_maff8](https://github.com/spm/spm/blob/main/spm_maff8.m),
spm_load_priors8 and spm_sample_priors8 by John Ashburner and colleagues,
Wellcome Centre for Human Neuroimaging. SPM is licensed under
[GPL v2 or later](https://github.com/spm/spm/blob/main/Contents.m).
The Python adaptation is provided under GPL v3 or later. The MATLAB
route uses the user's own installation of MATLAB with ROAST and SPM12.

[nnU-Net](https://github.com/MIC-DKFZ/nnUNet) (Apache-2.0), SciPy and
openpyxl are installed separately. See [FullHead T1 attribution and
training data](preprocessing/nnunet/model/README.md) for the noncommercial
terms of the optional segmentation weights.
