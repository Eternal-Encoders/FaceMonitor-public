"""Оценка качества по сопоставленным наблюдениям лиц. См. docs/ANNOTATION.md."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .video import CLASSES


TONES = ("positive", "neutral", "negative", "unknown")
ABSTAIN = "abstain"
GROUP = {"happiness": "positive", "neutral": "neutral", "surprise": "unknown",
         "anger": "negative", "contempt": "negative", "disgust": "negative",
         "fear": "negative", "sadness": "negative"}


def read_rows(data: bytes, reference: bool):
    header = ["id", "participant", "expression"] if reference else ["id", "expression"]
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != header:
        raise ValueError(f"Expected CSV header {','.join(header)}")
    rows = {}
    for fields in reader:
        fields = [value.strip() for value in fields]
        if len(fields) != len(header) or not all(fields[:-1]):
            raise ValueError(f"Invalid fields on line {reader.line_num}")
        key, label = fields[0], fields[-1]
        if key in rows or (label not in CLASSES and (reference or label not in ("", ABSTAIN))):
            raise ValueError(f"Duplicate ID or invalid expression on line {reader.line_num}")
        rows[key] = (fields[1], label) if reference else label
    return rows


def summarize(matrix, labels):
    """Последний столбец для пропусков. Опциональный предпоследний для рамок без класса."""
    n = int(matrix.sum())
    d = n - int(matrix[:, -1].sum())
    refusals = matrix.shape[1] == len(labels) + 2
    columns = (*labels, ABSTAIN, "miss") if refusals else (*labels, "miss")
    c = int(matrix.trace())
    per_class = {}
    scores = []
    for i, label in enumerate(labels):
        support = int(matrix[i].sum())
        predicted = int(matrix[:, i].sum())
        tp = int(matrix[i, i])
        f1 = 2 * tp / (support + predicted) if support + predicted else None
        if support:
            scores.append(f1)
        per_class[label] = {
            "support": support, "predicted": predicted,
            "precision": tp / predicted if predicted else None,
            "recall": tp / support if support else None, "f1": f1,
        }
    return {
        "N": n, "D": d, "C": c, "coverage": d / n, "miss_rate": (n - d) / n,
        "accuracy": c / n, "conditional_accuracy": c / d if d else None,
        "per_class": per_class, "macro_f1_supported": sum(scores) / len(scores),
        "rows": labels, "columns": columns, "confusion": matrix.tolist(),
    }


def _metrics(matrices):
    support = matrices.sum(axis=-1)
    predicted = matrices[..., :matrices.shape[-2]].sum(axis=-2)
    correct = matrices.diagonal(axis1=-2, axis2=-1)
    accuracy = correct.sum(axis=-1) / support.sum(axis=-1)
    f1 = 2 * correct / np.maximum(1, support + predicted)
    macro = f1.sum(axis=-1) / (support > 0).sum(axis=-1)
    return np.stack((accuracy, macro), axis=-1)


def _intervals(clusters, seed, repeats):
    if len(clusters) < 2:
        return [None, None], [None, None]
    rng = np.random.default_rng(seed)
    samples = np.empty((repeats, *clusters.shape[1:2], 2))
    for i in range(repeats):
        indices = rng.integers(len(clusters), size=len(clusters))
        samples[i] = _metrics(clusters[indices].sum(axis=0))
    def interval(values):
        return np.quantile(values, [0.025, 0.975], axis=0).T.tolist()
    paired = interval(samples[:, 0] - samples[:, 1]) if samples.shape[1] == 2 else [None, None]
    return interval(samples[:, 0]), paired


def evaluate(reference: bytes, predictions: bytes, seed=42, repeats=2000, baseline: bytes | None = None):
    if seed < 0 or repeats < 1:
        raise ValueError("Expected non-negative seed and positive repeats")
    truth = read_rows(reference, True)
    variants = [read_rows(predictions, False)]
    if baseline is not None:
        variants.append(read_rows(baseline, False))
    if not truth or any(guesses.keys() - truth.keys() for guesses in variants):
        raise ValueError("Empty reference or unmatched prediction ID")

    people = {person: i for i, person in enumerate(sorted({p for p, _ in truth.values()}))}
    report = {
        "reference_sha256": hashlib.sha256(reference).hexdigest(),
        "predictions_sha256": hashlib.sha256(predictions).hexdigest(),
        "bootstrap": {"participants": len(people), "seed": seed, "repeats": repeats},
    }
    if baseline is not None:
        report["baseline_sha256"] = hashlib.sha256(baseline).hexdigest()
    refusals = any(ABSTAIN in guesses.values() for guesses in variants)
    for name, labels in (("expressions", CLASSES), ("tones", TONES)):
        columns = (*labels, ABSTAIN) if refusals else labels
        clusters = np.zeros((len(people), len(variants), len(labels), len(columns) + 1), dtype=np.int64)
        for key, (person, actual) in truth.items():
            target = GROUP[actual] if name == "tones" else actual
            for i, guesses in enumerate(variants):
                result = guesses.get(key)
                if name == "tones" and result != ABSTAIN:
                    result = GROUP.get(result)
                clusters[people[person], i, labels.index(target), columns.index(result) if result else -1] += 1
        # Один seed обеспечивает одинаковый набор участников для всех вариантов и групп.
        intervals, paired = _intervals(clusters, seed, repeats)
        totals = clusters.sum(axis=0)
        report[name] = dict(summarize(totals[0], labels), accuracy_ci95=intervals[0],
                            macro_f1_ci95=intervals[1])
        if baseline is not None:
            candidate, control = _metrics(totals)
            accuracy, macro = (candidate - control).tolist()
            report[name]["candidate_minus_baseline"] = dict(accuracy=accuracy, accuracy_ci95=paired[0],
                                                            macro_f1=macro, macro_f1_ci95=paired[1])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="CSV: id,participant,expression")
    parser.add_argument("predictions", type=Path, help="CSV: id,expression (missing IDs count as misses)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=2000)
    parser.add_argument("--baseline", type=Path, help="Прогнозы контрольного варианта на том же эталоне")
    parser.add_argument("--output", type=Path, help="New JSON file (default stdout)")
    args = parser.parse_args()
    try:
        report = evaluate(args.reference.read_bytes(), args.predictions.read_bytes(), args.seed, args.repeats,
                          args.baseline.read_bytes() if args.baseline else None)
        result = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as file:
                print(result, file=file)
        else:
            print(result)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
