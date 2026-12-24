"""Дообучить линейную голову AFEW на клипах с одним лицом. Запускать в изолированном окружении."""
import argparse
import csv
import json
import os
from io import BytesIO, StringIO
from pathlib import Path
from time import monotonic

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

from backend import crops, quality, video, weights
from .corpus import clip_bytes, read_manifest
from .ravdess import digest, score_clip


SEED = 42
FEATURES = 1280


def graph():
    model = onnx.load(weights.ensure_weight(weights.EXPRESSIONS))
    head = model.graph.node[-1]
    if head.op_type != "Gemm" or not any(a.name == "transB" and a.i == 1 for a in head.attribute):
        raise ValueError("Ожидался выход Gemm с транспонированной матрицей")
    initializers = {item.name: item for item in model.graph.initializer}
    params = [initializers[name] for name in head.input[1:]]
    matrix, bias = map(numpy_helper.to_array, params)
    if matrix.shape != (8, FEATURES) or bias.shape != (8,):
        raise ValueError("Неожиданный размер головы AFEW")
    return model, params, np.column_stack((matrix, bias))


def augment(seed):
    # Повторяем одно преобразование уже вырезанного лица для всего клипа.
    # Координаты детектора относятся к исходнику и в функцию потерь не входят.
    return A.Compose([
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.7),
        A.Affine(scale=(0.9, 1.05), rotate=(-8, 8), border_mode=cv2.BORDER_REPLICATE, p=0.5),
        A.GaussianBlur(blur_limit=(3, 5), p=0.25),
        A.ImageCompression(quality_range=(55, 92), p=0.6),
        A.CoarseDropout(num_holes_range=(1, 1), hole_height_range=(0.05, 0.15),
                        hole_width_range=(0.1, 0.25), p=0.25),
    ], seed=seed)


class Features(video.Models):
    include_timing = True

    def __init__(self, geometry="rect"):
        super().__init__(geometry=geometry)
        model, _, self.original = graph()
        name = model.graph.node[-1].input[0]
        model.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [None, FEATURES]))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.encoder = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])

    def scores(self, frame, boxes, *, eyes=None):
        if self.geometry == "eyes":
            patches = [crops.square_patch(frame, box, self.image_size, eyes=points)
                       for box, points in zip(boxes, eyes, strict=True)]
        else:
            patches = [cv2.resize(frame[y:b, x:r], (self.image_size, self.image_size)) for x, y, r, b in boxes]
        if self.transform:
            self.transform.set_random_seed(self.seed)
            patches.extend([self.transform(image=p)["image"] for p in patches])
        rgb = np.stack(patches)[..., ::-1].astype(np.float32) / 255
        inputs = ((rgb - video.MEAN) / video.STD).transpose(0, 3, 1, 2)
        logits, values = self.encoder.run(None, {self.input_name: inputs})
        self.values = np.column_stack((values, np.ones(len(values), np.float32)))
        np.testing.assert_allclose(self.values @ self.original.T, logits, atol=1e-4, rtol=1e-4)
        return logits[:len(boxes)]

    def extract(self, row, data):
        self.seed = (SEED + int(row["sha256"][:8], 16)) % 2**32
        self.transform = augment(self.seed) if row["split"] == "train" else None
        samples, times, tracks = [], [], []
        for event in video.analyze_video(BytesIO(data), self, 5):
            faces = event["faces"]
            if not faces:
                continue
            i = max(range(len(faces)), key=lambda j: np.prod(faces[j]["box"][2:]))
            samples.append(self.values[i::len(faces)])
            times.append(event["timeNs"] / 1_000_000_000)
            tracks.append(faces[i]["trackId"])
        return dict(x=np.asarray(samples, dtype=np.float32), times=np.array(times), tracks=np.array(tracks))


def check_cache(cache, create=False, geometry="rect"):
    paths = [Path(__file__), Path(video.__file__), weights.ensure_weight(weights.EXPRESSIONS),
             weights.ensure_weight(weights.YUNET)]
    if geometry == "eyes":
        paths.append(Path(crops.__file__))
    signature = dict(geometry=geometry, code={p.name: digest(p) for p in paths},
                     opencv=cv2.__version__, onnx=onnx.__version__,
                     ort=ort.__version__, numpy=np.__version__, albumentations=A.__version__)
    meta = cache / "signature.json"
    if create and not meta.exists() and not any(cache.iterdir()):
        meta.write_text(json.dumps(signature))
    if not meta.exists() or json.loads(meta.read_text()) != signature:
        raise ValueError("Кэш признаков другой версии, укажите новый каталог")


def extract(manifest, cache, geometry="rect"):
    start = monotonic()
    rows = read_manifest(manifest)
    cache.mkdir(parents=True, exist_ok=True)
    check_cache(cache, create=True, geometry=geometry)
    model = Features(geometry)
    for i, row in enumerate(rows):
        if row["split"] == "test":
            continue
        path = cache / (row["split"] + "-" + row["sha256"] + ".npz")
        if not path.exists():
            values = model.extract(row, clip_bytes(manifest.parent, row))
            with path.with_suffix(".tmp").open("wb") as file:
                np.savez(file, **values)
            path.with_suffix(".tmp").replace(path)
        if i % 10 == 0:
            print(i, row["participant"], round(monotonic() - start, 1), flush=True)


def cached(manifest, cache, split):
    for row in read_manifest(manifest):
        if row["split"] != split:
            continue
        with np.load(cache / (split + "-" + row["sha256"] + ".npz")) as arrays:
            yield row, dict(arrays)


def design(train):
    x, y = [], []
    for row, sample in train:
        if len(sample["x"]):
            x.append(sample["x"].mean(axis=0))
            y.extend([video.CLASSES.index(row["expression"])] * len(x[-1]))
    if len(set(y)) < 2:
        raise ValueError("Для обучения нужны как минимум два класса с детекциями")
    return np.concatenate(x), np.eye(8, dtype=np.float32)[y]


def votes(validation, matrix):
    result = []
    for row, sample in validation:
        prediction = ""
        if len(sample["x"]):
            logits = sample["x"][:, 0] @ matrix.T
            time = np.rint(sample["times"] * 1e9).astype(np.int64)
            delta = time[:, None] - time
            tracks = sample["tracks"]
            window = (delta >= 0) & (delta < 10**9) & (tracks[:, None] == tracks)
            counts = np.bincount((window.astype(np.float32) @ logits).argmax(axis=1), minlength=8)
            prediction = video.CLASSES[counts.argmax()]
        result.append((row["id"], prediction))
    return result


def csv_data(rows):
    file = StringIO()
    csv.writer(file, lineterminator="\n").writerows(rows)
    return file.getvalue().encode()


def train(manifest, cache, out, seconds, geometry="rect"):
    start = monotonic()
    check_cache(cache, geometry=geometry)
    out.mkdir(parents=True)
    x, y = design(cached(manifest, cache, "train"))
    validation = list(cached(manifest, cache, "validation"))
    if not validation:
        raise ValueError("Отсутствует валидационная часть")
    model, params, initial = graph()
    matrix, best, best_count, best_epoch = initial.copy(), initial.copy(), -1, 0
    rng = np.random.default_rng(SEED)
    curve = []
    for epoch in range(41):
        if epoch:
            order = rng.permutation(len(y))
            for i in range(0, len(y), 32):
                batch = order[i:i + 32]
                logits = x[batch] @ matrix.T
                p = np.exp(logits - logits.max(axis=1, keepdims=True))
                gradient = (p / p.sum(axis=1, keepdims=True) - y[batch]).T @ x[batch] / len(batch)
                matrix -= 0.015 * (gradient + 0.01 * (matrix - initial))
        logits = x @ matrix.T
        loss = np.mean(np.logaddexp.reduce(logits, axis=1) - (y * logits).sum(axis=1))
        predictions = votes(validation, matrix)
        count = sum(pred == row["expression"] for (_, pred), (row, _) in zip(predictions, validation, strict=True))
        curve.append(dict(epoch=epoch, train_loss=float(loss), validation_correct=count,
                          seconds=monotonic() - start))
        if count > best_count:
            best, best_count, best_epoch = matrix.copy(), count, epoch
        if epoch - best_epoch >= 6 or monotonic() - start >= seconds:
            break
    # Сохраняем и последнюю обученную голову, даже когда исходная оказалась лучше.
    np.save(out / "last.npy", matrix)
    for tensor, value in zip(params, (best[:, :-1], best[:, -1]), strict=True):
        tensor.CopyFrom(numpy_helper.from_array(value.copy(), tensor.name))
    onnx.checker.check_model(model)
    onnx.save(model, out / "best.onnx")
    header = [("id", "expression")]
    reference = csv_data([("id", "participant", "expression")] +
                         [(r["id"], r["participant"], r["expression"]) for r, _ in validation])
    baseline = csv_data(header + votes(validation, initial))
    candidate = csv_data(header + votes(validation, best))
    for name, data in [("reference", reference), ("baseline", baseline), ("candidate", candidate)]:
        (out / f"{name}.csv").write_bytes(data)
    report = dict(seed=SEED, geometry=geometry, train_rows=len(y), manifest=digest(manifest),
                  curve=curve, best_epoch=best_epoch,
                  weights=digest(out / "best.onnx"), head_change=float(np.linalg.norm(best - initial)),
                  initial=quality.evaluate(reference, baseline), best=quality.evaluate(reference, candidate, baseline=baseline))
    (out / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(best_epoch, best_count, len(validation), report["weights"])


def verify(manifest, out):
    # Пропускаем валидацию через штатный декодер, трекер и экспортированную ONNX.
    report = json.loads((out / "validation.json").read_text())
    model = video.Models(geometry=report.get("geometry", "rect"))
    if digest(out / "best.onnx") != report["weights"] or digest(manifest) != report["manifest"]:
        raise ValueError("Изменились веса или состав валидации")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    model.classifier = ort.InferenceSession(str(out / "best.onnx"), options, providers=["CPUExecutionProvider"])
    expected = quality.read_rows((out / "candidate.csv").read_bytes(), False)
    actual = {}
    for row in read_manifest(manifest):
        if row["split"] == "validation":
            events = list(video.analyze_video(BytesIO(clip_bytes(manifest.parent, row)), model, 5))
            actual[row["id"]] = score_clip(events)["predicted"]
    if actual != expected:
        raise ValueError("Классы экспортированной модели расходятся с расчётом")
    print("Совпадение голосования после экспорта", len(actual), model.classifier.get_providers())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seconds", type=int, default=180)
    parser.add_argument("--geometry", choices=("rect", "eyes"), default="rect")
    parser.add_argument("--stage", choices=("extract", "fit", "verify", "all"), default="all")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.stage in ("extract", "all"):
        extract(args.manifest, args.cache, args.geometry)
    if args.stage in ("fit", "all"):
        train(args.manifest, args.cache, args.out, args.seconds, args.geometry)
    if args.stage in ("verify", "all"):
        verify(args.manifest, args.out)
