import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from preprocess import CONFIG, prepare
from preprocessing.common import check_extra_names, check_inputs, export_inputs

NAMES = json.loads(CONFIG.read_text(encoding="utf-8"))["electrodes"]


class PreprocessingTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.t = self.path / "labels.nii"
        self.c = self.path / "cap.nii"
        self.labels = np.zeros((16, 16, 16), dtype=np.uint8)
        self.labels.flat[:6] = np.arange(1, 7)
        self.cap = np.zeros_like(self.labels)
        self.cap.flat[100:172] = np.arange(1, 73)
        self.write()

    def write(self, affine=np.eye(4)):
        nib.save(nib.Nifti1Image(self.labels, np.eye(4)), self.t)
        nib.save(nib.Nifti1Image(self.cap, affine), self.c)

    def export(self):
        return export_inputs(self.t, self.c, self.path, NAMES)

    def test_air_and_electrode_order(self):
        self.assertEqual(self.export(), 0)
        mask = nib.load(self.path / "tissue.nii.gz")
        np.testing.assert_array_equal(np.asarray(mask.dataobj).flat[:6], [1, 2, 3, 4, 5, 0])
        lines = (self.path / "centroids.tsv").read_text().splitlines()[1:]
        self.assertEqual([line.split()[0] for line in lines], NAMES)
        np.testing.assert_allclose(np.array(lines[0].split()[1:], float), [0, 6, 4])

    def test_native_scalp_contact_preserves_both_channels(self):
        self.labels.flat[100] = 5
        self.write()
        self.assertEqual(self.export(), 1)
        for name, value in [("tissue", 5), ("electrodes", 1)]:
            self.assertEqual(
                np.asarray(nib.load(self.path / (name + ".nii.gz")).dataobj).flat[100], value
            )

    def test_invalid_overlap(self):
        self.labels.flat[100] = 2
        self.write()
        with self.assertRaisesRegex(ValueError, "non-scalp"):
            self.export()

    def test_missing_channel(self):
        self.cap.flat[171] = 0
        self.write()
        with self.assertRaisesRegex(ValueError, "72"):
            self.export()

    def test_grid_mismatch(self):
        self.write(np.diag([2, 1, 1, 1]))
        with self.assertRaisesRegex(ValueError, "grids"):
            self.export()

    def test_duplicate_modalities(self):
        with self.assertRaisesRegex(ValueError, "identical"):
            check_inputs(self.t, self.t, self.path)

    def test_reject_t2_in_t1_model(self):
        with self.assertRaisesRegex(ValueError, "T1 only"):
            prepare("nnunet", self.t, self.path / "out", self.path, t2=self.c)
        self.assertFalse((self.path / "out").exists())

    def test_output_protection(self):
        with self.assertRaises(FileExistsError):
            prepare("roast", self.t, self.path, self.path)

    def test_extra_site_names(self):
        from openpyxl import Workbook

        book = Workbook()
        book.active.title = "10-05"
        for name in ("C3", "Iz", "AFp3h", "FFC3h", "LPA", "Ex1", "T3"):
            book.active.append([name, 0, 0, 1])
        path = self.path / "capInfo.xlsx"
        book.save(path)
        self.assertEqual(check_extra_names(["ffc3h", "AFp3h"], NAMES, path), ["FFC3h", "AFp3h"])
        for sites in (["bad"], ["Iz"], ["c3"], ["AFp3h", "afp3h"], ["LPA"], ["T3"], ["Ex1"]):
            self.assertRaises(ValueError, check_extra_names, sites, NAMES, path)

    def test_extra_candidates_keep_independent_masks(self):
        out = self.path / "prepared"
        out.mkdir()
        extras = ["FFC3h", "AFp3h"]
        for j, name in enumerate(extras):
            mask = np.zeros_like(self.labels)
            mask[6:8, 6, 6+j:8+j] = 1
            nib.save(nib.Nifti1Image(mask, np.eye(4)), self.path / f"extra_{name}.nii")
        export_inputs(self.t, self.c, out, NAMES, extras)
        np.testing.assert_array_equal(nib.load(out / "electrodes.nii.gz").dataobj, self.cap)
        lines = (out / "centroids.tsv").read_text().splitlines()
        self.assertEqual(lines[-2:], ["FFC3h\t6.500000\t6.000000\t6.500000",
                                      "AFp3h\t6.500000\t6.000000\t7.500000"])
        for name in extras:
            result = nib.load(out / "extra_electrodes" / f"{name}.nii.gz")
            original = nib.load(self.path / f"extra_{name}.nii")
            np.testing.assert_array_equal(result.dataobj, original.dataobj)

    def test_extra_rejects_reference_overlap(self):
        self.cap.flat[171] = 0
        self.cap[7, 7, 7] = 72
        self.write()
        out = self.path / "prepared"
        out.mkdir()
        mask = (self.cap == 72).astype(np.uint8)
        nib.save(nib.Nifti1Image(mask, np.eye(4)), self.path / "extra_FFC3h.nii")
        with self.assertRaisesRegex(ValueError, "overlaps Iz"):
            export_inputs(self.t, self.c, out, NAMES, ["FFC3h"])

    def test_wrong_resources(self):
        (self.path / "eTPM.nii").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "ROAST resource"):
            check_inputs(self.t, None, self.path)


@unittest.skipUnless(importlib.util.find_spec("nnunetv2"), "optional nnU-Net dependencies")
class FullHeadTest(unittest.TestCase):
    def test_order_and_channels(self):
        from preprocessing.nnunet.labels import probabilities_to_spm
        from preprocessing.nnunet.placement import STANDARD_1010

        self.assertEqual(list(STANDARD_1010), NAMES)
        prob = np.eye(7).reshape(7, 1, 1, 7)
        channels = np.array(probabilities_to_spm(prob))
        np.testing.assert_array_equal(channels.argmax(axis=0).ravel(), [5, 1, 0, 2, 3, 4, 5])

    def test_world_position_after_crop(self):
        from preprocessing.nnunet.field_of_view import trim_neck

        data = np.zeros((20, 20, 90), dtype=np.uint8)
        data[5:15, 5:15, 55:70] = 1
        img = nib.Nifti1Image(data, np.eye(4))
        out, mask, details = trim_neck(img, data)
        self.assertTrue(details["applied"])
        self.assertEqual(mask.sum(), data.sum())
        np.testing.assert_allclose(
            nib.affines.apply_affine(out.affine, np.argwhere(mask)[0]), [5, 5, 55]
        )

    def test_cohort_grid_center(self):
        from preprocessing.nnunet.field_of_view import match_spacing

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "t1.nii"
            nib.save(nib.Nifti1Image(np.ones((23, 21, 25)), np.eye(4)), src)
            out = nib.load(match_spacing(src, Path(tmp) / "target.nii.gz"))
            np.testing.assert_allclose(nib.affines.voxel_sizes(out.affine), [1.2, 0.9375, 0.9375])
            center = nib.affines.apply_affine(out.affine, (np.array(out.shape) - 1) / 2)
            np.testing.assert_allclose(center, [11, 10, 12], atol=1e-5)
