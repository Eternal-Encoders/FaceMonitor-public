import csv
import json
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

if find_spec("onnx") and find_spec("albumentations"):
    from tools import fit_yunet as yu
else:
    yu = None


def frame(iou, n):
    return dict(iou=iou, boxes=[(1, 2, 3, 4)] * n, ms=1.0)


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@unittest.skipIf(yu is None, "Требуется отдельное окружение tools/requirements-train.txt")
class YuNetTests(unittest.TestCase):
    def test_selects_positive_cell_by_confidence_with_zero_padding(self):
        features = np.arange(12, dtype=np.float32).reshape(1, 4, 1, 3)
        params = np.zeros((4, 10))
        params[:2, -1] = 0.5
        boxes = np.tile(params[:, -1], (1, 3, 1))
        target = np.array([8, 0, 16, 8])
        obj = np.ones(3)
        # У крайних ячеек выше уверенность, но нет пересечения с целью.
        cls = np.array([1.0, 0.75 ** 2, 1.0])
        x, y = yu.example(8, target, params, features, boxes, cls, obj)
        np.testing.assert_array_equal(x[:, 3:6], features[0, :, 0])
        np.testing.assert_array_equal(x[:, :3], 0)
        np.testing.assert_allclose(y, [0.5, 0.5, 0, 0])
        cls[1] = 0.74 ** 2
        self.assertIsNone(yu.example(8, target, params, features, boxes, cls, obj))

    def test_solution_reduces_mse_and_has_zero_regularized_gradient(self):
        rng = np.random.default_rng(42)
        x, base = rng.normal(size=(40, 4, 10)), rng.normal(size=(4, 10))
        x[:, :, -1] = 1
        y = np.sum(x * base, axis=2)
        y[:, 1] += x[:, 1, 4] * 0.25 + 0.10
        delta = yu.solve(x, y, base)
        self.assertGreater(delta[1, 4], 0)
        self.assertGreater(delta[1, 9], 0)
        np.testing.assert_allclose(delta[[0, 2, 3]], 0, atol=1e-12)
        residual = yu.residuals(x, y, base + delta)
        self.assertLess(np.mean(residual ** 2), np.mean(yu.residuals(x, y, base) ** 2))
        gradient = np.mean(-residual[:, :, None] * x, axis=0) + yu.RIDGE * delta
        np.testing.assert_allclose(gradient, 0, atol=1e-12)

    def test_train_resize_and_augmentation_use_same_geometry_and_seed(self):
        pixels = np.zeros((160, 800, 3), np.uint8)
        pixels[40:120, 360:440] = 255
        args = pixels, (360, 40, 440, 120), 42
        first = list(yu.train_views(*args))
        self.assertEqual(len(first), 2)
        self.assertEqual(first[0][0].shape, (128, 640, 3))
        np.testing.assert_array_equal(first[0][1], [288, 32, 352, 96])
        for (a, b), (a2, b2) in zip(first, yu.train_views(*args), strict=True):
            np.testing.assert_array_equal(a, a2)
            np.testing.assert_array_equal(b, b2)
            y, x = np.where(a[:, :, 0] > 128)
            self.assertGreater(yu.video.overlap(b, (x.min(), y.min(), x.max() + 1, y.max() + 1)), 0.85)

    def test_misses_are_not_dropped_and_unpaired_boxes_depend_on_iou(self):
        scores = yu.metrics([frame(0, 0), frame(0.40, 1), frame(0.50, 2), frame(0.75, 1)])
        self.assertEqual((scores["N"], scores["empty"]), (4, 1))
        self.assertEqual((scores["D50"], scores["D75"]), (2, 1))
        self.assertEqual((scores["missed50"], scores["missed75"]), (2, 3))
        self.assertEqual((scores["unpaired50"], scores["unpaired75"]), (2, 3))
        self.assertAlmostEqual(scores["mean_iou"], 1.65 / 4)

    def test_application_scales_clips_and_discards_outside_boxes(self):
        faces = np.zeros((2, 15), np.float32)
        faces[:, :4] = [[-10, 0, 330, 320], [700, 0, 40, 40]]
        faces[:, 14] = 0.9
        with patch.object(yu, "Recorder") as recorder:
            detector = recorder.return_value

            def detect(frame):
                self.assertEqual(frame.shape, (320, 640, 3))
                detector.raw = faces
                return 1, faces

            detector.detect.side_effect = detect
            result = yu.Localizer("synthetic").measure(np.zeros((500, 1000, 3), np.uint8), (0, 0, 500, 500))
            detector.setScoreThreshold.assert_called_once_with(0.75)
            self.assertEqual(result["iou"], 1.0)
            self.assertEqual(result["boxes"], [(0, 0, 500, 500)])
            self.assertEqual(json.loads(json.dumps(result))["raw"], faces.tolist())

    def test_selection_order_and_tie(self):
        base = dict(D50=4, D75=2, mean_iou=0.62, unpaired50=1)
        for change in (dict(D50=5, D75=0), dict(D75=3, mean_iou=0.59),
                       dict(mean_iou=0.63, unpaired50=9), dict(unpaired50=0)):
            self.assertGreater(yu.rank(base | change), yu.rank(base))
        self.assertEqual(yu.rank(base), yu.rank(base | dict(ms_p50_p95=[20, 200])))

    def test_bootstrap_resamples_participants_in_pairs(self):
        rows = [dict(participant=p) for p in ("a", "a", "b")]
        a = [frame(0.5, 1), frame(1, 1), frame(0.75, 1)]
        result = yu.intervals(rows, a, a)
        self.assertEqual(result["participants"], 2)
        self.assertEqual(result["ci95"]["control"]["mean_iou"], [0.75, 0.75])
        self.assertEqual(result["ci95"]["trained_minus_control"]["recall75"], [0, 0])
        self.assertIsNone(yu.intervals(rows[:2], a[:2], a[:2])["ci95"])

    def test_manifest_rejects_leakage_and_omits_test_labels(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.csv"
            rows = [dict(id=str(i), participant=part, split=part, path=part + ".png", sha256=str(i) * 64,
                         x=3, y=4, width=5, height=6) for i, part in enumerate(("train", "validation", "test"))]
            write_rows(path, rows)
            self.assertNotIn("x", yu.manifest_rows(path)["test"][0])
            for key in ("participant", "id", "path", "sha256"):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    write_rows(path, rows[:2] + [rows[-1] | {key: rows[0][key]}])
                    yu.manifest_rows(path)
            for part in ("validation", "test"):
                with patch.object(yu, "image") as read, self.assertRaisesRegex(ValueError, "train"):
                    yu.extract(path.parent, [dict(split=part)], {})
                read.assert_not_called()

    @unittest.skipUnless(yu is not None and yu.SOURCE.is_file(), "Требуется локальная модель YuNet")
    def test_real_graph_on_synthetic_pixels_and_closed_test(self):
        # Входы и эталон искусственные. Для проверки экспорта задаём одну положительную
        # ячейку на первом уровне, сохраняя реальные карты признаков и регрессию ONNX.
        original = yu.example

        def artificial(stride, target, weights0, features, bbox, cls, obj):
            if stride != 8:
                return None
            i = bbox.shape[1] // 2
            r, c = divmod(i, features.shape[-1])
            center = (bbox[0, i, :2] + [c, r]) * stride
            half = np.exp(bbox[0, i, 2:]) * (stride * 0.45)
            target = np.r_[center - half, center + half]
            scores = np.zeros(bbox.shape[1])
            scores[i] = 1
            return original(stride, target, weights0, features, bbox, scores, scores)

        self.addCleanup(cv2.setNumThreads, cv2.getNumThreads())
        rng = np.random.default_rng(42)
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            root = Path(folder)
            manifest, fit, test = root / "manifest.csv", root / "fit", root / "test"
            rows, held = [], {}
            for i, part in enumerate(["train"] * 8 + ["validation"] * 2 + ["test"] * 2):
                pixels = rng.integers(0, 256, (93, 80, 3), dtype=np.uint8)
                data = cv2.imencode(".png", pixels)[1].tobytes()
                path = root / f"{i}.png"
                if part == "test":
                    held[path] = data
                else:
                    path.write_bytes(data)
                rows.append(dict(id=i, participant=i, split=part, path=path.name, sha256=sha256(data).hexdigest(),
                                 x=20, y=24, width=40, height=44))
            write_rows(manifest, rows)
            with patch.object(yu, "example", artificial):
                yu.run("fit", manifest, fit)
            report = json.loads((fit / "result.json").read_text())
            self.assertTrue(report["reload_verified"])
            self.assertFalse(report["improved"])
            self.assertEqual(report["selected"], "step25")
            self.assertLess(report["curve"]["step25"]["train_mse"]["8"],
                            report["curve"]["control"]["train_mse"]["8"])
            model = fit / "trained.onnx"
            a, b = yu.onnx.load(yu.SOURCE), yu.onnx.load(model)
            changed = {x.name for x, y in zip(a.graph.initializer, b.graph.initializer, strict=True) if x != y}
            self.assertEqual(changed, {p.name for p in yu.tensors(a, 0)})
            content = model.read_bytes()
            model.write_bytes(content + b"bad")
            with self.assertRaisesRegex(ValueError, "фиксации"):
                yu.run("test", manifest, fit, test)
            self.assertFalse((fit / "test-opened.json").exists())
            model.write_bytes(content)
            for path, data in held.items():
                path.write_bytes(data)
            yu.run("test", manifest, fit, test)
            self.assertEqual(json.loads((test / "result.json").read_text())["trained"]["N"], 2)
            with self.assertRaisesRegex(ValueError, "уже"):
                yu.run("test", manifest, fit, root / "second")
