"""Подбор причинного окна и геометрии только на валидационной части RAVDESS."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import optuna

from . import ravdess, vision_pilot


def select(cache, output, timeout):
    metadata = json.loads((cache / "result.json").read_text(encoding="utf-8"))
    if metadata.get("split") != "validation" or metadata["detectors"] != ["yunet"]:
        raise ValueError("Для подбора разрешены только результаты YuNet на валидации")
    keys = [key for key in metadata["results"] if key.startswith("afew-")]
    output.mkdir(parents=True)
    start = perf_counter()
    saved = {key: vision_pilot.read_cache(cache, key) for key in keys}
    baseline = "afew-rect"
    if baseline not in saved or any([info for info, _ in rows] != [info for info, _ in saved[baseline]]
                                    for rows in saved.values()):
        raise ValueError("Состав роликов расходится с контролем")
    log = []
    predictions = {}

    def objective(trial):
        key = trial.suggest_categorical("geometry", keys)
        seconds = trial.suggest_categorical("window", [0.0, 0.5, 1.0, 1.5, 2.0])
        before = perf_counter()
        rows = vision_pilot.window_rows(saved[key], seconds, key)
        metrics = ravdess.aggregate(rows)["expressions"]
        log.append(dict(geometry=key, window=seconds, correct=metrics["C"], total=metrics["N"],
                        macro_f1=metrics["macro_f1_supported"], seconds=perf_counter() - before))
        predictions[key, seconds] = rows
        # Одно дополнительное совпадение важнее любой разницы Macro-F1.
        return metrics["C"] + metrics["macro_f1_supported"] / 2

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.GridSampler(
        {"geometry": keys, "window": [0.0, 0.5, 1.0, 1.5, 2.0]}, seed=42))
    study.optimize(objective, timeout=timeout)
    if len(predictions) != len(keys) * 5:
        raise TimeoutError("Не все заранее заданные профили проверены")
    winner = max(log, key=lambda row: (row["correct"], row["macro_f1"], row["geometry"] == baseline,
                                       -abs(row["window"] - 1)))
    rows = predictions[winner["geometry"], winner["window"]]
    control = predictions[baseline, 1.0]
    actors = sorted({row["actor"] for row in rows})
    report = dict(actors=actors, seed=42, seconds=perf_counter() - start, timeout=timeout,
                  optuna=optuna.__version__, winner=winner, trials=log,
                  sha256={name: ravdess.digest(cache / name) for name in ("result.json", "frames.jsonl", "predictions.csv")},
                  results=vision_pilot.summarize({"control": control, "candidate": rows}, actors))
    (output / "selection.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    with (output / "predictions.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["variant", *rows[0]])
        writer.writeheader()
        for variant, values in (("control", control), ("candidate", rows)):
            for row in values:
                writer.writerow(dict(variant=variant, **row))
    print(winner)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    select(args.cache, args.output, args.timeout)
