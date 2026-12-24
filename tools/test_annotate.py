"""Искусственные примеры разметки. Не служат измерением согласия людей."""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np

from backend import matching
from tools.annotate import adjudicate, agreement, controls, export, fingerprint, load, open_bundle, validate


def face(code="P01", label="fear", box=(0, 0, 1, 1), visibility="visible"):
    return dict(participant=code, box=list(box), expression=label, visibility=visibility)


class AnnotationTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.manifest = dict(session="S01", marks=[dict(time=i) for i in range(3)])

    def draft(self, author, first, review=None):
        return dict(author=author, bundle=fingerprint(self.manifest), review=review,
                    rows=[dict(time=0, faces=first), dict(time=1, faces=[]), dict(time=2, faces=[])])

    def test_local_export_does_not_disclose_filename_or_predictions(self):
        source = self.root / "anger-secret.mp4"
        with av.open(str(source), mode="w") as video:
            stream = video.add_stream("mpeg4", rate=4)
            stream.width, stream.height = 96, 64
            for color in range(9):
                pixels = np.full((64, 96, 3), color * 20, dtype=np.uint8)
                video.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
            video.mux(stream.encode())
        bundle = self.root / "bundle"
        export(source, bundle, "S01")
        manifest = open_bundle(bundle)
        self.assertEqual([item["pts"] for item in manifest["marks"]], [0, 1, 2])
        self.assertEqual(set(manifest["marks"][0]), {"pts", "time", "sha256"})
        self.assertNotIn(source.name, (bundle / "index.html").read_text(encoding="utf-8"))
        with self.assertRaises(FileExistsError):
            export(source, bundle, "S01")
        (bundle / "1.png").write_bytes(b"edited")
        with self.assertRaises(ValueError):
            open_bundle(bundle)

    def test_nearest_timestamp_no_reuse_and_gap_rejection(self):
        self.assertEqual(list(controls([(0, "a"), (.8, "b"), (1.2, "c"), (1.7, "d"), (2.1, "e")])),
                         [(0, 0, "a"), (1, .8, "b"), (2, 2.1, "e")])
        with self.assertRaisesRegex(ValueError, "кадра"):
            list(controls([(.5, "a"), (1.6, "b")]))
        with self.assertRaisesRegex(ValueError, "назад"):
            list(controls([(0, "a"), (.7, "b"), (.1, "c")]))

    def test_unreviewed_is_different_from_empty(self):
        validate(self.manifest, self.draft("R01", []))
        for faces in (None, [face(), face()], [face(code="Иван")], [face(label="wrong")],
                      [face(visibility="hidden")], [face(box=(0, 0, 1, 1.1))]):
            with self.subTest(faces=faces), self.assertRaises(ValueError):
                validate(self.manifest, self.draft("R01", faces))
        with self.assertRaises(ValueError):
            agreement(self.manifest, self.draft("R01", []), self.draft("R01", []))
        none = agreement(self.manifest, self.draft("R01", []), self.draft("R02", []))
        self.assertIsNone(none["stats"]["box_f1"])
        self.assertIsNone(none["stats"]["class_agreement"])
        self.assertIsNone(none["stats"]["kappa"])

    def test_class_blind_iou_threshold_and_unmatched_faces(self):
        first = self.draft("R01", [face(), face("P02", "anger", (.75, 0, .25, 1))])
        second = self.draft("R02", [face("P02", "anger", (.75, 0, .25, 1)),
                                   face(label="anger", box=(0, 0, .5, 1))])
        second["rows"][2]["faces"] = [face()]
        result = agreement(self.manifest, first, second)
        stats = result["stats"]
        self.assertEqual((stats["left"], stats["right"], stats["pairs"]), (2, 3, 2))
        self.assertEqual(stats["class_agreement"], .5)
        self.assertEqual(stats["kappa"], 0)
        self.assertEqual(stats["mean_iou"], .75)
        self.assertEqual(stats["box_f1"], .8)
        self.assertEqual(stats["disputed_fraction"], 2 / 3)
        self.assertEqual(result["disputes"], [0, 2])

    def test_adjudication_preserves_empty_marks_and_accounts_for_exclusions(self):
        first = self.draft("R01", [face()])
        second = self.draft("R02", [face(label="anger")])
        result = agreement(self.manifest, first, second)
        output = self.root / "result"
        with self.assertRaises(ValueError):
            adjudicate(self.manifest, result, first, output)
        final = self.draft("R03", [face(visibility="partial"), face("P02", "ambiguous")], result["review"])
        final["rows"][2]["faces"] = [face(label=None, visibility="hidden")]
        modified = deepcopy(result)
        modified["left"]["rows"][0]["faces"] = []
        with self.assertRaises(ValueError):
            adjudicate(self.manifest, modified, final, output)
        adjudicate(self.manifest, result, final, output)
        matched = matching.match((output / "truth.jsonl").read_bytes(), b"")
        self.assertEqual([m["time"] for m in matched["marks"]], [0, 1, 2])
        self.assertEqual((matched["N"], matched["missed"]), (1, 1))
        self.assertEqual(matched["observations"][0]["id"], "S01-0-P01")
        audit = load(output / "audit.json")
        self.assertEqual((audit["empty_marks"], audit["N"]), (1, 1))
        self.assertEqual([x["reason"] for x in audit["excluded"]], ["ambiguous", "hidden"])
