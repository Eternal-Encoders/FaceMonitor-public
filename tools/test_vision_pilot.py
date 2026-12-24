import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from tools import vision_pilot as pilot


class VisionTests(unittest.TestCase):
    def test_cache_rejects_replaced_detector(self):
        config = dict(task="clips", classes=pilot.video.CLASSES, detectors=["yunet"],
                      threshold=0.75, fps=5, results={"afew-rect": {}},
                      sha256={pilot.FILES["afew"]: pilot.weights.MODELS[pilot.FILES["afew"]][1],
                              pilot.FILES["yunet"]: "changed"})
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "result.json").write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "другой конфигурации"):
                pilot.read_cache(path)

    def test_primary_eight_outputs_keep_reference_label_order(self):
        labels = ["anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
        rows = [{"seconds": i, "faces": [{"track": i, "box": [0, 0, 1, 1],
                 "model": {"expression": label, "logits": scores.tolist()}}]}
                for i, (label, scores) in enumerate(zip(labels, np.eye(8), strict=True))]
        tally = pilot.rescore(rows, "model", 1, check=True)
        self.assertTrue(tally["tie"])
        self.assertEqual(tally["predicted"], "anger")

    def test_smoothing_uses_only_same_track_and_open_left_boundary(self):
        def frame(t, track, logits):
            return {"seconds": t, "faces": [{"track": track, "box": [0, 0, 8, 8],
                                             "key": {"logits": [*logits, 0, 0, 0, 0, 0, 0]}}]}
        frames = [frame(0, 1, [4, 0]), frame(.2, 1, [0, 1]), frame(.4, 2, [0, 1]),
                  frame(1, 1, [0, 1])]
        self.assertEqual(pilot.rescore(frames, "key", 1)["votes_anger"], 2)
        self.assertEqual(pilot.rescore(frames, "key", 0)["votes_anger"], 1)
        self.assertEqual(pilot.rescore(frames, "key", 1.5)["votes_anger"], 3)
        with self.assertRaises(ValueError):
            pilot.rescore(frames[::-1], "key", 1)

    def test_square_does_not_wrap_at_frame_edge(self):
        image = np.full((6, 6, 3), 255, np.uint8)
        image[:, :3] = 0
        square = pilot.crop(image, {"xyxy": (0, 0, 2, 4)}, "square", 4)
        self.assertEqual(square.shape, (4, 4, 3))
        self.assertEqual(square.max(), 0)

    def test_eye_alignment_levels_inclined_line(self):
        image = np.zeros((31, 31, 3), np.uint8)
        image[10, 10] = image[20, 20] = 255
        face = {"xyxy": (0, 0, 31, 31), "eyes": [[20, 20], [10, 10]]}
        aligned = pilot.crop(image, face, "eyes", 31)
        y, x = np.where(aligned[:, :, 0] > 170)
        self.assertEqual(list(y), [15, 15])
        self.assertEqual(list(x), [8, 22])

    def test_mtl_removes_two_outputs_for_each_face(self):
        session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="input")],
                                  run=lambda *args: [np.arange(20).reshape(2, 10)])
        faces = [{"xyxy": (0, 0, 8, 8)}, {"xyxy": (8, 8, 16, 16)}]
        result = pilot.predict(session, "mtl", "rect", np.zeros((16, 16, 3), np.uint8), faces)
        self.assertEqual(result.shape, (2, 8))
        self.assertEqual(result[:, -1].tolist(), [7, 17])
        with self.assertRaises(ValueError):
            pilot.predict(session, "afew", "rect", np.zeros((16, 16, 3), np.uint8), faces)

    def test_yolo_square_padding_and_suppression(self):
        predictions = np.asarray([[[160, 80, 32, 32, 0.9], [161, 81, 32, 32, 0.8],
                                   [100, 100, 10, 10, 0.5]]], np.float32)
        session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="input")],
                                  run=lambda *args: [predictions.transpose(0, 2, 1)])
        detections = list(pilot.yolo(session, np.zeros((80, 160, 3), np.uint8)))
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0][0], (36, 16, 44, 24))

    def test_scrfd_stride_and_second_anchor(self):
        scores = np.zeros((164, 1))
        scores[163, 0] = 0.7
        distances = np.ones((164, 4))
        landmarks = np.tile([-.5, 0., .5, 0., 0., 0., 0., 0., 0., 0.], (164, 1))
        raw = [scores, scores * 0, scores * 0] + [distances] * 3 + [landmarks] * 3
        session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="input")],
                                  run=lambda *args: raw)
        detection, = pilot.scrfd(session, np.zeros((160, 320, 3), np.uint8))
        self.assertEqual(detection[0], (0, 0, 8, 8))
        self.assertEqual(detection[2], [[2, 4], [6, 4]])

    def test_paired_clip_metrics_keep_no_votes_and_missing_frames(self):
        frames = [{"faces": []}, {"faces": [{"box": [0, 0, 1, 1], "a": {"expression": "fear"}},
                                             {"box": [0, 0, 2, 2], "a": {"expression": "neutral"}}]}]
        hit = dict(actor="01", clip="1", actual="neutral", **pilot.score(frames, "a"))
        miss = dict(actor="01", clip="1", actual="neutral", **pilot.score(frames[:1], "a"))
        result = pilot.summarize({"before": [miss], "after": [hit]}, ["01"])
        self.assertEqual(result["before"]["expressions"]["D"], 0)
        self.assertEqual(result["after"]["expressions"]["C"], 1)
        self.assertEqual(result["after"]["expressions"]["candidate_minus_baseline"]["accuracy"], 1)
        self.assertIsNone(result["after"]["expressions"]["accuracy_ci95"])
        changed = dict(hit, actor="02")
        with self.assertRaisesRegex(ValueError, "Эталон"):
            pilot.summarize({"before": [miss], "after": [changed]}, ["01"])
