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
