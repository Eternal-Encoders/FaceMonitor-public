import unittest

from .quality import evaluate


REFERENCE = b"id,participant,expression\n1,a,anger\n2,a,fear\n3,b,surprise\n4,b,neutral\n"
HEADER = b"id,expression\n"


class QualityTests(unittest.TestCase):
    def test_abstention_keeps_coverage_without_earning_a_class_match(self):
        scores = evaluate(REFERENCE, HEADER + b"1,abstain\n2,fear\n", baseline=HEADER + b"1,anger\n2,fear\n")
        for key in ("expressions", "tones"):
            result = scores[key]
            self.assertEqual((result["N"], result["D"], result["C"]), (4, 2, 1))
            self.assertEqual(result["conditional_accuracy"], 0.5)
            self.assertEqual(result["columns"][-2:], ("abstain", "miss"))
            self.assertEqual(result["candidate_minus_baseline"]["accuracy"], -0.25)
            self.assertEqual(result["accuracy_ci95"], [0, 0.5])
            self.assertEqual(sum(r[-2] for r in result["confusion"]), 1)

    def test_paired_bootstrap_resamples_whole_people(self):
        guesses = HEADER + b"1,anger\n2,fear\n"
        same = evaluate(REFERENCE, guesses, baseline=guesses)["expressions"]
        self.assertEqual(same["macro_f1_ci95"], [0, 1])
        self.assertEqual(same["candidate_minus_baseline"]["macro_f1_ci95"], [0, 0])
        delta = evaluate(REFERENCE, guesses, baseline=HEADER + b"3,surprise\n4,neutral\n")
        self.assertEqual(delta["expressions"]["candidate_minus_baseline"]["accuracy_ci95"], [-1, 1])
        with self.assertRaises(ValueError):
            evaluate(REFERENCE, guesses, baseline=HEADER + b"5,fear\n")

    def test_grouping_and_misses(self):
        report = evaluate(REFERENCE, HEADER + b"2,fear\n3,surprise\n1,fear\n")
        raw, grouped = report["expressions"], report["tones"]
        self.assertEqual((raw["N"], raw["D"], raw["C"]), (4, 3, 2))
        self.assertEqual(raw["conditional_accuracy"], 2 / 3)
        self.assertEqual(raw["coverage"], 0.75)
        self.assertEqual(raw["accuracy"], 0.5)
        self.assertEqual(raw["per_class"]["fear"]["precision"], 0.5)
        self.assertAlmostEqual(raw["macro_f1_supported"], (2 / 3 + 1) / 4)
        self.assertEqual(grouped["C"], 3)
        self.assertEqual(grouped["confusion"][grouped["rows"].index("neutral")][-1], 1)
        self.assertEqual(grouped["per_class"]["unknown"]["recall"], 1)
        # Both people have exactly one correct expression in two observations.
        self.assertEqual(raw["accuracy_ci95"], [0.5, 0.5])
        self.assertEqual(grouped["accuracy_ci95"], [0.5, 1.0])

    def test_no_detections_one_person(self):
        raw = evaluate(REFERENCE.replace(b",b,", b",a,"), HEADER + b"1,\n")["expressions"]
        self.assertIsNone(raw["accuracy_ci95"])
        self.assertIsNone(raw["conditional_accuracy"])
        self.assertEqual(raw["miss_rate"], 1)
        self.assertEqual(raw["macro_f1_supported"], 0)

    def test_reject_invalid_data(self):
        for predictions in (b"1,unknown\n", b"1,fear\n1,fear\n", b"5,fear\n", b"1\n"):
            with self.subTest(predictions=predictions), self.assertRaises(ValueError):
                evaluate(REFERENCE, HEADER + predictions)
        for reference in (REFERENCE + b"1,c,anger\n", REFERENCE + b"5,,anger\n",
                          REFERENCE + b"5,c,\n", b"id,participant,expression\n"):
            with self.subTest(reference=reference), self.assertRaises(ValueError):
                evaluate(reference, HEADER)
