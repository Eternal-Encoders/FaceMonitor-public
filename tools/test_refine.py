import json
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

if find_spec("onnx") and find_spec("albumentations"):
    from tools import refine
else:
    refine = None


@unittest.skipIf(refine is None, "Проверка требует отдельного окружения tools/requirements-train.txt")
class RefineTests(unittest.TestCase):
    def test_derivative_matches_finite_differences_for_unequal_clips(self):
        rng = np.random.default_rng(42)
        samples = [rng.normal(size=(size, 3)) for size in (2, 5, 1)]
        labels = np.array([0, 1, 0])
        head = rng.normal(size=(2, 5))
        w, b = rng.normal(size=(4, 3)), rng.normal(size=4)

        def loss():
            return refine.loss_grad(samples, labels, head, w, b)[0]

        _, dw, db = refine.loss_grad(samples, labels, head, w, b)
        for param, gradient in ((w, dw), (b, db)):
            for idx in np.ndindex(param.shape):
                original = param[idx]
                param[idx] = original + 1e-5
                plus = loss()
                param[idx] = original - 1e-5
                minus = loss()
                param[idx] = original
                self.assertAlmostEqual((plus - minus) / 2e-5, gradient[idx], places=8)

    def test_validation_and_test_never_enter_gradient(self):
        for split in ("validation", "test"):
            with self.subTest(split=split), self.assertRaises(ValueError):
                refine.design([({"split": split}, {})])

    def test_test_data_rejected_before_opening_file(self):
        with patch.object(refine, "Features"), patch.object(refine.corpus, "clip_bytes") as read:
            with self.assertRaisesRegex(ValueError, "отложенный"):
                refine.extract([{"split": "test"}], Path(), Path(), Path(), None, monotonic() + 1)
            read.assert_not_called()

    def test_no_faces_remain_misses_on_validation(self):
        votes = refine.votes([({"id": "empty"}, {"x": np.array([])})], None, None, None)
        self.assertEqual(votes, [("empty", "")])

    def test_first_improvement_is_kept_then_stop(self):
        # Один канал. До обучения равенство логитов даёт первый класс.
        head = np.zeros((8, 2))
        head[0, 0], head[1, 0] = 1, -1
        x = np.ones((1, 1, refine.SITES, 1))
        sample = dict(x=x, times=np.zeros(1), tracks=np.ones(1))
        validation = [({"id": "a", "expression": "contempt"}, sample)]
        with redirect_stdout(StringIO()):
            curve, stop, epoch, best, last = refine.optimize(
                [np.ones((refine.SITES, 1))], np.array([1]), validation, head, np.zeros((1, 1)),
                np.zeros(1), {"a": "anger"}, monotonic() + 10, 10)
        self.assertEqual((epoch, stop, len(curve)), (1, "patience", 2 + refine.PATIENCE))
        self.assertEqual(best[2], [("a", "contempt")])
        self.assertFalse(np.array_equal(best[0], last[0]))

    def test_no_improvement_does_not_replace_head(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "source.csv"
            manifest.write_bytes(b"manifest")
            source = root / "best.onnx"
            source.write_bytes(b"unchanged")
            signature = dict(manifest=refine.digest(manifest), head=refine.digest(source))
            args = SimpleNamespace(cache=root, manifest=manifest, fit=root, out=root / "result",
                                   seconds=30, epochs=1)
            head = np.zeros((8, 2))
            head[0] = [1, 5]
            graph = (None, [SimpleNamespace(name="conv")], head, np.zeros((1, refine.INPUTS)), np.zeros(1))
            x = np.ones((1, 2, refine.SITES, refine.INPUTS))
            train = [({"split": "train", "expression": label}, {"x": x}) for label in ("fear", "neutral")]
            validation = [({"id": "a", "expression": "anger"},
                           dict(x=x[:, :1], times=np.zeros(1), tracks=np.ones(1)))]
            reference = b"id,participant,expression\na,p,anger\n"
            baseline = b"id,expression\na,anger\n"
            with (patch.object(refine, "graph", return_value=graph),
                  patch.object(refine.adapt, "cached", side_effect=[train, validation]),
                  patch.object(refine.adapt, "verify") as verify,
                  redirect_stdout(StringIO())):
                refine.train(args, signature, reference, baseline, monotonic())
                refine.verify(manifest, args.out)
            verify.assert_not_called()
            report = json.loads((args.out / "validation.json").read_text(encoding="utf-8"))
            self.assertEqual(report["best_epoch"], 0)
            self.assertGreater(report["last_conv_change"], 0)
            self.assertFalse((args.out / "best.onnx").exists())
            self.assertEqual(source.read_bytes(), b"unchanged")
            self.assertEqual((args.out / "candidate.csv").read_bytes(), baseline)
