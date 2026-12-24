import tempfile
import unittest
from pathlib import Path
from typing import get_args
from unittest.mock import patch

from . import runtime, weights


class RuntimeProfileTest(unittest.TestCase):
    def test_available_models_keep_originals_and_require_local_files(self):
        self.assertEqual(set(get_args(runtime.ModelId)), set(runtime.CATALOG))
        with tempfile.TemporaryDirectory() as tmp, patch.object(runtime, "DIRECTORY", Path(tmp)):
            self.assertEqual(set(runtime.available_models()), {"afew", "afew-eyes", "vgaf"})
            (Path(tmp) / weights.YUNET_EP).touch()
            self.assertIn("afew-localizer", runtime.available_models())
            self.assertNotIn("afew-portrait", runtime.available_models())
            self.assertNotIn("afew-portrait-eyes", runtime.available_models())
            (Path(tmp) / weights.PORTRAIT).touch()
            self.assertIn("afew-portrait-eyes", runtime.available_models())

    def test_local_weights_never_downloaded_or_replaced(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(weights, "DIRECTORY", Path(tmp)),
            patch.object(weights, "urlopen") as download,
        ):
            for name in (weights.YUNET_EP, weights.PORTRAIT, weights.ADAPTED):
                with self.assertRaises(RuntimeError):
                    weights.ensure_weight(name)
                path = Path(tmp) / name
                path.write_bytes(b"invalid")
                with self.assertRaises(RuntimeError):
                    weights.ensure_weight(name)
                self.assertEqual(path.read_bytes(), b"invalid")
            download.assert_not_called()

    def test_detector_geometry_and_classifier_are_independent(self):
        control = runtime.expected_profile("afew", "cpu")
        aligned = runtime.expected_profile("afew-eyes", "cpu")
        self.assertEqual(control["sha256"], aligned["sha256"])
        self.assertEqual((control["geometry"], aligned["geometry"]), ("rect", "eyes"))
        combo = runtime.expected_profile("afew-portrait-eyes", "cpu")
        self.assertEqual(combo["geometry"], "eyes")
        self.assertEqual(set(combo["sha256"]), {weights.YUNET_EP, weights.PORTRAIT})
        localizer = runtime.expected_profile("afew-localizer", "cpu")
        self.assertEqual(set(localizer["sha256"]), {weights.YUNET_EP, weights.EXPRESSIONS})
        self.assertEqual(control["sha256"][weights.EXPRESSIONS], localizer["sha256"][weights.EXPRESSIONS])
        self.assertEqual(set(runtime.expected_profile("afew-adapted", "cpu")["sha256"]),
                         {weights.YUNET, weights.ADAPTED})
