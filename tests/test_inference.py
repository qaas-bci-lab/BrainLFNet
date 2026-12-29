import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from brainlfnet.inference import columns, inputs, predict, load_model, ELECTRODES
from brainlfnet.nifti import load_prediction, export_map


class InferenceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tissue = self.root / "head.nii"
        self.cap = self.root / "cap.nii"
        self.valid = self.root / "valid.nii"
        self.affine = np.diag([1.20, 0.9375, 0.9375, 1.0])
        a = np.zeros((17, 19, 21), np.uint8)
        a[4:-4, 4:-4, 4:-4] = 2
        a[7:-7, 7:-7, 7:-7] = 1
        e = np.zeros_like(a)
        e.ravel()[:72] = np.arange(1, 73)
        self.save(a, self.tissue)
        self.save(e, self.cap)

    def save(self, data, path):
        image = nib.Nifti1Image(data, self.affine)
        image.header.set_xyzt_units("mm")
        nib.save(image, path)

    def test_release(self):
        model = load_model()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 5914595)
        self.assertFalse(model.training)
        self.assertEqual(ELECTRODES[32], "C3")
        self.assertEqual(ELECTRODES[-1], "Iz")
        self.assertEqual(len(columns()), 71)
        self.assertRaises(ValueError, columns, ["Iz"])
        self.assertRaises(ValueError, columns, ["C3", "C3"])
        self.assertRaises(ValueError, load_model, self.cap)

    def test_custom_isotropic_grid_warns(self):
        self.affine = np.eye(4)
        for path in (self.tissue, self.cap):
            self.save(nib.load(path).get_fdata(), path)
        with self.assertWarnsRegex(UserWarning, "Spacing differs"):
            inputs(self.tissue, self.cap)

    def test_geometry(self):
        self.affine[0, 3] = 0.2
        self.save(nib.load(self.cap).get_fdata(), self.cap)
        self.assertRaisesRegex(ValueError, "affine", inputs, self.tissue, self.cap)

    def test_label_validation(self):
        e = nib.load(self.cap).get_fdata()
        for value in (-1, 72.5, 73, np.nan, .7):
            e[0, 0, 0] = value
            self.save(e, self.cap)
            self.assertRaisesRegex(ValueError, "integer", inputs, self.tissue, self.cap)
        e[0, 0, 0] = 0
        self.save(e, self.cap)
        self.assertRaisesRegex(ValueError, "Missing", inputs, self.tissue, self.cap)

    def test_invalid_tissue(self):
        t = nib.load(self.tissue).get_fdata()
        t[0, 0, 0] = 9
        self.save(t, self.tissue)
        self.assertRaisesRegex(ValueError, "integer", inputs, self.tissue, self.cap)

    def test_subset_and_nifti(self):
        valid = np.zeros((17, 19, 21), np.uint8)
        valid[5, 6, 7] = 1
        valid[7, 7, 9] = 1
        self.save(valid, self.valid)
        folder = predict(self.tissue, self.cap, self.root / "prediction",
                         valid_mask=self.valid, only=["C3", "Fp2"])
        data, names, geo = load_prediction(folder)
        self.assertEqual(names, ("C3", "Fp2"))
        self.assertEqual(data.shape, (2, 2, 3))
        self.assertTrue(np.isfinite(data).all())
        self.assertFalse(np.allclose(data[:, 0], data[:, 1]))
        path = self.root / "column.nii.gz"
        export_map(path, data[:, 0], geo)
        self.assertRaises(FileExistsError, export_map, path, data[:, 0], geo)
        vol = nib.load(path)
        np.testing.assert_allclose(vol.affine, self.affine)
        np.testing.assert_allclose(vol.get_fdata()[valid > 0], np.linalg.norm(data[:, 0], axis=1))
        self.assertEqual(np.count_nonzero(vol.get_fdata()), 2)
        self.assertRaises(FileExistsError, predict, self.tissue, self.cap, folder)

    def test_query_matches_dense(self):
        torch.set_num_threads(2)
        model = load_model()
        volume = torch.zeros(1, 8, 17, 19, 21)
        volume[:, 0] = 1
        volume[:, 6, 1, 2, 3] = 1
        volume[:, 7, 13, 12, 11] = 1
        with torch.inference_mode():
            dense = model(volume)
            sample = model(volume, torch.tensor([[[3, 4, 5]]]))
        torch.testing.assert_close(dense[0, :, 3, 4, 5], sample[0, 0])
