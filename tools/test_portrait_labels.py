import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import portrait_labels as labels


class PortraitTrainingTest(unittest.TestCase):
    def test_teachers_must_agree_and_be_confident(self):
        strong = np.array([1007, 1000, 1000, 1000, 1000, 1000, 1000, 1000])
        self.assertIsNone(labels.consensus(strong, strong[::-1]))
        self.assertIsNone(labels.consensus(strong, np.zeros(8)))
        self.assertIsNone(labels.consensus(strong, strong[::-1], agreement_only=True))
        self.assertIsNotNone(labels.consensus(strong, np.zeros(8), agreement_only=True))
        soft = labels.consensus(strong, strong)
        self.assertAlmostEqual(soft.sum(), 1)
        self.assertGreater(soft.min(), 0)

    def test_validation_and_test_never_enter_gradient(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(labels.easyportrait.COUNTS, train=1):
            folder = Path(tmp)
            path = folder / "manifest.csv"
            rows = [dict(id=split + "-1", participant=split, split=split, sha256=split)
                    for split in ("train", "validation", "test")]
            with path.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            source = dict(files=rows, meta_sha256=labels.easyportrait.META_SHA256,
                          manifest_sha256=labels.ravdess.digest(path))
            (folder / "source.json").write_text(json.dumps(source))
            self.assertEqual(labels.training_rows(path), rows[:1])
            path.write_text(path.read_text().replace("test", "train"))
            with self.assertRaises(ValueError):
                labels.training_rows(path)
