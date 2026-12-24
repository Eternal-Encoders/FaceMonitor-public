"""Classifier-only evaluation on clip-benchmark/wds_fer2013 test. Run python -m tools.fer."""
import argparse
import csv
import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from backend.quality import GROUP, TONES, summarize
from backend.video import CLASSES, Models
from backend.weights import DIRECTORY, EXPRESSIONS, VGAF


LABELS = dict(angry="anger", disgusted="disgust", fearful="fear", happy="happiness",
              neutral="neutral", sad="sadness", surprised="surprise")
BATCH = 16


def load(root):
    names = (root / "classnames.txt").read_text(encoding="utf-8").splitlines()
    if names != list(LABELS):
        raise ValueError("Unexpected FER class order")
    rows = []
    images = []
    for shard in range(4):
        with tarfile.open(root / f"{shard}.tar") as archive:
            members = iter(archive)
            for annotation in members:
                image = next(members)
                key = f"s{len(rows):07d}"
                if annotation.name != key + ".cls" or image.name != key + ".jpg":
                    raise ValueError(f"Unexpected member at {key}")
                index = int(archive.extractfile(annotation).read())
                if index not in range(len(names)):
                    raise ValueError(f"Invalid label at {key}")
                jpg = archive.extractfile(image).read()
                bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape != (48, 48, 3):
                    raise ValueError(f"Invalid JPEG at {key}")
                rows.append(dict(id=key, actual=LABELS[names[index]], jpg_sha256=hashlib.sha256(jpg).hexdigest(),
                                 pixels_sha256=hashlib.sha256(bgr).hexdigest()))
                images.append(bgr)
    if len(rows) != 7178:
        raise ValueError("Incomplete test split")
    return rows, images


def predict(model, images):
    for start in range(0, len(images), BATCH):
        batch = images[start:start + BATCH]
        # Stack disjoint crops without interpolation. Models.scores handles preprocessing.
        boxes = [(0, 48*i, 48, 48*(i+1)) for i in range(len(batch))]
        scores = model.scores(np.vstack(batch), boxes)
        if scores.shape != (len(batch), len(CLASSES)) or not np.isfinite(scores).all():
            raise ValueError("Invalid classifier output")
        for index in scores.argmax(axis=1):
            yield CLASSES[index]


def metrics(rows, key, grouped=False):
    labels = TONES if grouped else CLASSES
    matrix = np.zeros((len(labels), len(labels) + 1), dtype=np.int64)
    for row in rows:
        a, b = row["actual"], row[key]
        if grouped:
            a, b = GROUP[a], GROUP[b]
        matrix[labels.index(a), labels.index(b)] += 1
    return summarize(matrix, labels)


def save(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(root, out):
    rows, images = load(root)
    groups = defaultdict(list)
    for row in rows:
        groups[row["pixels_sha256"]].append(row)
    unique = [items[0] for items in groups.values() if len({r["actual"] for r in items}) == 1]
    paths = [root / f"{i}.tar" for i in range(4)] + [root / "classnames.txt", DIRECTORY / EXPRESSIONS, DIRECTORY / VGAF]
    summary = dict(source="clip-benchmark/wds_fer2013 test", batch=BATCH, opencv=cv2.__version__, ort=ort.__version__,
                   sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                   total=len(rows), distribution=Counter(r["actual"] for r in rows),
                   distinct_jpegs=len({r["jpg_sha256"] for r in rows}), distinct_pixels=len(groups),
                   duplicate_groups=sum(len(g) > 1 for g in groups.values()),
                   conflicting_groups=len(groups) - len(unique), unambiguous_unique=len(unique),
                   models={}, agreement={})
    print(summary, flush=True)
    out.mkdir(parents=True)
    for device, provider in [("cpu", "CPUExecutionProvider"), ("gpu", "DmlExecutionProvider")]:
        for name, weight in [("afew", EXPRESSIONS), ("vgaf", VGAF)]:
            key = name + "_" + device
            model = Models(weight, provider)
            for row, prediction in zip(rows, predict(model, images), strict=True):
                row[key] = prediction
            summary["models"][key] = dict(providers=model.classifier.get_providers(),
                                          expressions=metrics(rows, key), tones=metrics(rows, key, True),
                                          unique_expressions=metrics(unique, key))
            print(key, summary["models"][key]["expressions"]["accuracy"], flush=True)
            del model
    for name in ("afew", "vgaf"):
        same = sum(row[name + "_cpu"] == row[name + "_gpu"] for row in rows)
        summary["agreement"][name] = dict(equal=same, rate=same / len(rows))
    save(out / "predictions.csv", rows)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".local-data"))
    parser.add_argument("--out", type=Path, required=True, help="New results directory")
    args = parser.parse_args()
    run(args.data, args.out)
