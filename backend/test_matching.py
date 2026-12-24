import json
import tempfile
import unittest
from itertools import permutations
from pathlib import Path
from random import Random
from unittest.mock import patch

from .matching import assignment, group_codes, main, match
from .quality import evaluate


def lines(*frames):
    return "\n".join(map(json.dumps, frames)).encode()


def face(key="a", expression="fear", box=(0, 0, 1, 1)):
    return dict(id=key, participant=key, expression=expression, box=box)


def frame(t, *faces, **options):
    return dict(time=t, faces=faces, **options)


class MatchingTests(unittest.TestCase):
    def test_detected_box_without_class_is_not_a_missed_box(self):
        truth = lines(frame(0, face()), frame(1, face("b")))
        events = lines(frame(0, face(expression=None)))
        result = match(truth, events)
        self.assertEqual((result["D"], result["missed"]), (1, 1))
        self.assertEqual([r["predicted"] for r in result["observations"]], ["abstain", ""])
        with self.assertRaises(ValueError):
            match(events, events)

    def test_sessions_form_transitive_groups(self):
        rows = [dict(session=s, participant=p) for s, p in
                [("a", "P2"), ("b", "P3"), ("a", "P1"), ("b", "P2"), ("c", "P4")]]
        expected = {"P1": "P1", "P2": "P1", "P3": "P1", "P4": "P4"}
        self.assertEqual(group_codes(rows), expected)
        self.assertEqual(group_codes(reversed(rows)), expected)

    def test_geometry_does_not_invent_expression(self):
        boxes = lines(frame(0, {"id": "1", "participant": "P", "box": [0, 0, 1, 1]}))
        with self.assertRaises(KeyError):
            match(boxes, boxes)
        report = match(boxes, boxes, geometry_only=True)
        self.assertEqual(report["D"], 1)
        self.assertIsNone(report["observations"][0]["actual"])
        self.assertIsNone(report["observations"][0]["predicted"])

    def test_assignment_beats_greedy_and_matches_exhaustive_search(self):
        self.assertEqual(assignment([[.95, .65], [.7, 0]]), {0: 1, 1: 0})
        rng = Random(42)
        for rows in range(1, 6):
            for cols in range(1, 6):
                matrix = [[rng.choice([0, .5, .65, .9, 1]) for _ in range(cols)] for _ in range(rows)]
                mapping = assignment(matrix)
                self.assertEqual(len(set(mapping.values())), len(mapping))
                optimum = max(sum(matrix[i][j] for i, j in enumerate(order) if j < cols)
                              for order in permutations(range(max(rows, cols)), rows))
                self.assertAlmostEqual(sum(matrix[i][j] for i, j in mapping.items()), optimum)

    def test_timing_misses_empty_frames_and_extras(self):
        ref = lines(frame(0, face()), frame(1, face("b")), frame(2), frame(3, face("c")))
        events = lines(frame(0, face(), type="live_frame", analyzed=False),
                       frame(.5, face(box=(0, 0, .5, 1)), face(box=(0, 0, .4, 1))),
                       frame(2, face()), frame(2.6, face()), frame(3))
        report = match(ref, events)
        self.assertEqual([m["selected"] for m in report["marks"]], [.5, None, 2, 3])
        self.assertEqual(report["observations"][0]["iou"], .5)
        self.assertEqual((report["N"], report["D"], report["missed"], report["missing_frames"]), (3, 1, 2, 1))
        self.assertEqual((report["extra"], report["extra_per_minute_at_1hz"]), (2, 30))

    def test_ties_sessions_and_cutoffs(self):
        ref = lines(frame(1, face(), session="A"), frame(1, face("b"), session="B"))
        events = lines(frame(.75, face(box=(0, 0, .49, 1)), session="A"), frame(1.25, face(), session="A"),
                       frame(1.51, face(), session="B"))
        report = match(ref, events)
        self.assertEqual([m["selected"] for m in report["marks"]], [.75, None])
        self.assertEqual((report["D"], report["extra"]), (0, 1))

    def test_time_limit_to_one_nanosecond(self):
        ref = lines(frame(.57, face()))
        for time, expected in [(1.069999999, 1), (1.07, 1), (1.070000001, 0)]:
            with self.subTest(time=time):
                report = match(ref, lines(frame(time, face())))
                self.assertEqual(report["D"], expected)
                self.assertEqual(report["missing_frames"], 1 - expected)

    def test_decimal_tie_prefers_earlier_frame_unless_later_is_closer(self):
        ref = lines(frame(1, face()))
        for later, expected in [(1.13, .87), (1.129999999, 1.129999999)]:
            with self.subTest(later=later):
                report = match(ref, lines(frame(.87, face()), frame(later)))
                self.assertEqual(report["marks"][0]["selected"], expected)

    def test_iou_threshold_with_rounding(self):
        ref = lines(frame(0, face(box=(.08, .3, .2, .3))))
        # При ширине 0,1 площадь второй рамки составляет ровно половину эталонной.
        for width, expected in [(.1 - 4e-13, 0), (.1 - 1e-13, 1), (.1, 1), (.1 + 4e-13, 1)]:
            with self.subTest(width=width):
                report = match(ref, lines(frame(0, face(box=(.08, .3, width, .3)))))
                self.assertEqual((report["D"], report["extra"]), (expected, 1 - expected))

    def test_invalid_inputs(self):
        for bad in [lines(frame(0, face(), face())), lines(frame(0), frame(2)),
                    lines(frame(0, face(box=(0, 0, 1, 2)))), lines(frame(0, face(expression="other")))]:
            with self.assertRaises(ValueError):
                match(bad, b"")
        for bad in [lines(frame(1), frame(0)), lines(frame(2, session="X")), lines(dict(type="error"))]:
            with self.assertRaises(ValueError):
                match(lines(frame(0)), bad)

    def test_export_compatible_with_quality(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            truth, events, output = root / "truth", root / "events", root / "output"
            truth.write_bytes(lines(frame(0, face()), frame(1, face("b"))))
            events.write_bytes(lines(frame(0, face(expression="anger"))))
            with patch("sys.argv", ["matching", str(truth), str(events), str(output)]):
                main()
            scores = evaluate((output / "reference.csv").read_bytes(),
                              (output / "predictions.csv").read_bytes(), repeats=50)
            self.assertEqual(scores["expressions"]["accuracy"], 0)
            self.assertEqual(scores["tones"]["accuracy"], .5)
            self.assertEqual(scores["tones"]["conditional_accuracy"], 1)
            grouped = evaluate((output / "reference_by_group.csv").read_bytes(),
                               (output / "predictions.csv").read_bytes(), repeats=50)
            self.assertEqual(scores["bootstrap"]["participants"], 2)
            self.assertEqual(grouped["bootstrap"]["participants"], 1)
            self.assertIsNone(grouped["tones"]["accuracy_ci95"])
            self.assertEqual(grouped["tones"]["accuracy"], .5)


if __name__ == "__main__":
    unittest.main()
