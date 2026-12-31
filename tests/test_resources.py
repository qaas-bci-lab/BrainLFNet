import hashlib
from io import BytesIO
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import URLError

from preprocess import prepare
from preprocessing.resources import ROAST_URL, resolve_resources


class ResourceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cache = self.root / "roast-v4.0"
        self.data = {"eTPM.nii": b"prior", "capInfo.xlsx": b"cap"}
        expected = {n: (len(b), hashlib.sha256(b).hexdigest()) for n, b in self.data.items()}
        for mock in [
            patch.dict(os.environ, BRAINLFNET_CACHE_DIR=str(self.root)),
            patch("preprocessing.resources.ROAST_FILES", expected),
        ]:
            mock.start()
            self.addCleanup(mock.stop)

    @patch("preprocessing.resources.urlopen")
    def test_first_use_and_offline_reuse(self, fetch):
        fetch.side_effect = [BytesIO(b) for b in self.data.values()]
        self.assertEqual(resolve_resources(), self.cache)
        self.assertEqual(
            [c.args[0] for c in fetch.call_args_list], [f"{ROAST_URL}/{n}" for n in self.data]
        )
        for name, contents in self.data.items():
            self.assertEqual((self.cache / name).read_bytes(), contents)
        fetch.reset_mock()
        fetch.side_effect = AssertionError("Unexpected network access")
        self.assertEqual(resolve_resources(), self.cache)
        fetch.assert_not_called()

    @patch("preprocessing.resources.urlopen")
    def test_repair_only_invalid_file(self, fetch):
        self.cache.mkdir()
        for name, data in self.data.items():
            (self.cache / name).write_bytes(data)
        path = self.cache / "capInfo.xlsx"
        path.write_bytes(b"bad")
        fetch.return_value = BytesIO(b"cap")
        resolve_resources()
        self.assertEqual(path.read_bytes(), b"cap")
        fetch.assert_called_once_with(f"{ROAST_URL}/{path.name}", timeout=60)

    @patch("preprocessing.resources.urlopen")
    def test_failed_download_preserves_existing_cache(self, fetch):
        self.cache.mkdir()
        path = self.cache / "eTPM.nii"
        path.write_bytes(b"prior")
        for contents in (b"bad", b"x", b"oversize"):
            fetch.return_value = BytesIO(contents)
            with self.assertRaises(ValueError):
                resolve_resources()
            self.assertEqual(list(self.cache.iterdir()), [path])
            self.assertEqual(path.read_bytes(), b"prior")
        fetch.side_effect = URLError("offline")
        with self.assertRaisesRegex(RuntimeError, "--roast-dir"):
            resolve_resources()
        self.assertEqual(list(self.cache.iterdir()), [path])

    @patch("preprocessing.resources.urlopen")
    def test_manual_directory_never_fetches_or_overwrites(self, fetch):
        with self.assertRaises(FileNotFoundError):
            resolve_resources(self.root)
        for name, data in self.data.items():
            (self.root / name).write_bytes(data)
        self.assertEqual(resolve_resources(self.root), self.root)
        path = self.root / "eTPM.nii"
        path.write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            resolve_resources(self.root)
        self.assertEqual(path.read_bytes(), b"wrong")
        self.assertFalse(self.cache.exists())
        fetch.assert_not_called()

    @patch("preprocessing.resources.urlopen")
    def test_missing_input_or_roast_install_never_fetches(self, fetch):
        with self.assertRaisesRegex(ValueError, "--roast-dir"):
            prepare("roast", "head.nii", self.root / "out")
        with self.assertRaises(FileNotFoundError):
            prepare("nnunet", self.root / "missing.nii", self.root / "out")
        fetch.assert_not_called()
