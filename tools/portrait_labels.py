"""Дообучить голову AFEW на искажённых портретах с мягкой машинной разметкой."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnx
from onnx import numpy_helper

from backend import quality, video
from . import adapt, easyportrait, ravdess, vision_pilot


def softmax(values):
    p = np.exp(values - values.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def consensus(first, second, *, agreement_only=False):
    scores = (softmax(first) + softmax(second)) / 2
    return scores if first.argmax() == second.argmax() and (agreement_only or scores.max() >= 0.70) else None


def training_rows(manifest):
    source = json.loads(manifest.with_name("source.json").read_text(encoding="utf-8"))
    if source["meta_sha256"] != easyportrait.META_SHA256 or source["manifest_sha256"] != ravdess.digest(manifest):
        raise ValueError("Состав EasyPortrait изменён.")
    with manifest.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    expected = {r["id"]: r["sha256"] for r in source["files"] if r["id"].startswith("train-")}
    train = [r for r in rows if r["split"] == "train"]
    if (len(train) != easyportrait.COUNTS["train"] or len(set(r["participant"] for r in rows)) != len(rows)
            or {r["id"]: r["sha256"] for r in train} != expected):
        raise ValueError("Нарушена независимость частей EasyPortrait.")
    return train


def features(manifest, directory, report):
    encoder = adapt.Features()
    b2 = vision_pilot.load("b2", manifest.parent.parent, report)
    original = vision_pilot.FILES["afew"]
    report["sha256"][original] = vision_pilot.weight_checksum("afew")
    report["sessions"]["afew"] = {"provider": encoder.encoder.get_providers()}
    labels = Counter()
    x, y = [], []
    with (directory / "machine.jsonl").open("x", encoding="utf-8") as file:
        for row in training_rows(manifest):
            image = (manifest.parent / row["path"]).resolve()
            if not image.is_relative_to(manifest.parent.resolve()) or ravdess.digest(image) != row["sha256"]:
                raise ValueError("Изменился путь или содержимое фото.")
            pixels = cv2.imread(str(image), cv2.IMREAD_COLOR)
            left, top, width, height = (int(row[k]) for k in ("x", "y", "width", "height"))
            box = (left, top, left + width, top + height)
            encoder.seed = (adapt.SEED + int(row["sha256"][:8], 16)) % 2**32
            encoder.transform = adapt.augment(encoder.seed)
            first = encoder.scores(pixels, [box])[0]
            second = vision_pilot.predict(b2, "b2", "rect", pixels, [dict(xyxy=box)])[0]
            target = consensus(first, second, agreement_only=report["agreement_only"])
            if target is not None:
                # Исходник служит для разметки. В градиент попадает только преобразованный вид.
                x.append(encoder.values[1])
                y.append(target)
                labels[video.CLASSES[int(target.argmax())]] += 1
            print(json.dumps(dict(id=row["id"], afew=first.tolist(), b2=second.tolist(),
                                  target=None if target is None else target.tolist()),
                             allow_nan=False, separators=(",", ":")), file=file)
    if len(labels) < 2:
        raise ValueError("Недостаточно разных классов для обучения.")
    report.update(kept=dict(labels), train_rows=len(y), rejected=easyportrait.COUNTS["train"] - len(y),
                  machine_sha256=ravdess.digest(directory / "machine.jsonl"))
    return np.stack(x), np.stack(y)


def train(args):
    start = perf_counter()
    adapt.check_cache(args.cache)
    validation = list(adapt.cached(args.manifest, args.cache, "validation"))
    if {r["participant"] for r, _ in validation} != set(ravdess.SPLITS["validation"]):
        raise ValueError("Ожидалась валидация на участниках 13–18.")
    args.out.mkdir(parents=True)
    report = dict(seed=adapt.SEED, photos=ravdess.digest(args.photos), source=easyportrait.SOURCE,
                  agreement_only=args.agreement_only,
                  manifest=ravdess.digest(args.manifest), classes=video.CLASSES, sessions={},
                  author="FaceMonitor, автоматическая разметка AFEW и B2", reviewed_by_human=False,
                  sha256={p.name: ravdess.digest(p) for p in (Path(__file__), Path(adapt.__file__),
                          Path(vision_pilot.__file__), Path(video.__file__), args.cache / "signature.json")})
    x, y = features(args.photos, args.out, report)
    model, parameters, initial = adapt.graph()
    rng = np.random.default_rng(adapt.SEED)
    matrix = initial.copy()
    best_key, best_epoch, curve = (-1, -1), 0, []
    reference = adapt.csv_data([("id", "participant", "expression")] +
                               [(r["id"], r["participant"], r["expression"]) for r, _ in validation])
    header = [("id", "expression")]
    baseline = adapt.csv_data(header + adapt.votes(validation, initial))
    started = perf_counter()
    for epoch in range(1, 9):
        order = rng.permutation(len(y))
        for i in range(0, len(y), 16):
            b = order[i:i + 16]
            gradient = (softmax(x[b] @ matrix.T) - y[b]).T @ x[b] / len(b)
            matrix -= 0.01 * (gradient + 0.01 * (matrix - initial))
        loss = -np.mean((y * np.log(softmax(x @ matrix.T))).sum(axis=1))
        predictions = adapt.csv_data(header + adapt.votes(validation, matrix))
        metrics = quality.evaluate(reference, predictions, repeats=1)["expressions"]
        key = metrics["C"], metrics["macro_f1_supported"]
        curve.append(dict(epoch=epoch, train_loss=float(loss), validation_correct=key[0],
                          macro_f1=key[1], seconds=perf_counter() - started))
        if key > best_key:
            best, candidate, best_epoch, best_key = matrix.copy(), predictions, epoch, key
        if epoch - best_epoch >= 3 or perf_counter() - started >= 120:
            break
    for tensor, value in zip(parameters, (best[:, :-1], best[:, -1]), strict=True):
        tensor.CopyFrom(numpy_helper.from_array(value.copy(), tensor.name))
    onnx.checker.check_model(model)
    onnx.save(model, args.out / "best.onnx")
    for name, data in [("reference", reference), ("baseline", baseline), ("candidate", candidate)]:
        (args.out / f"{name}.csv").write_bytes(data)
    report.update(curve=curve, best_epoch=best_epoch, weights=ravdess.digest(args.out / "best.onnx"),
                  head_change=float(np.linalg.norm(best - initial)), initial=quality.evaluate(reference, baseline),
                  best=quality.evaluate(reference, candidate, baseline=baseline), seconds=perf_counter() - start)
    (args.out / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(len(y), best_epoch, best_key, report["weights"], flush=True)
    adapt.verify(args.manifest, args.out)
    print("С учётом проверки экспорта, с", round(perf_counter() - start, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--agreement-only", action="store_true", help="Не ограничивать уверенность при согласии моделей")
    cv2.setNumThreads(1)
    train(parser.parse_args())
