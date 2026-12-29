import unittest
import warnings
from pathlib import Path

import numpy as np

from brainlfnet.inference import inputs, read_mask


class TemplateTest(unittest.TestCase):
    def test_template_keeps_native_grid_without_warning(self):
        root = Path(__file__).resolve().parents[1] / "examples/mni152"
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            image, _, _, _ = inputs(root / "tissue.nii.gz", root / "electrodes.nii.gz")
        self.assertEqual(image.header.get_zooms(), (1.0, 1.0, 1.0))

    def test_prepared_template(self):
        root = Path(__file__).resolve().parents[1] / "examples/mni152"
        image, tissue = read_mask(root / "tissue.nii.gz", 5)
        _, cap = read_mask(root / "electrodes.nii.gz", 72, image)
        self.assertEqual(image.shape, (213, 249, 213))
        np.testing.assert_array_equal(image.affine @ [69, 121, 117, 1], [-38, -22, 28, 1])
        np.testing.assert_array_equal(np.unique(tissue), np.arange(6))
        np.testing.assert_array_equal(np.unique(cap), np.arange(73))
        self.assertFalse(np.any((cap > 0) & (tissue > 0)))
        self.assertEqual(np.count_nonzero((tissue == 1) | (tissue == 2)), 1403838)
        self.assertEqual(tissue[69, 121, 117], 1)
