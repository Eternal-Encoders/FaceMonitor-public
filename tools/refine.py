"""После tools.adapt дообучить последнюю свёртку AFEW при зафиксированной голове.

Запускается в изолированном окружении с tools/requirements-train.txt. Признаки
хранятся отдельно от кэша первой стадии. Контрольная точка best.onnx появляется
только при строгом росте числа верных ролей на валидации. Стадия all также
сверяет её ответы со штатным анализом MP4. Это дополнительное время сверх --seconds.
"""
import argparse
import json
import os
from pathlib import Path
from time import monotonic

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["FM_OPENVINO"] = "0"

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import psutil
from onnx import numpy_helper

from backend import crops, quality, video, weights
from . import adapt, corpus
from .ravdess import LABELS, SPLITS, digest


INPUTS = 320
SITES = 49
STEP = 0.003
DECAY = 0.01
BATCH = 16
PATIENCE = 4
MAX_EPOCHS = 16
MAX_CACHE_BYTES = 1_500_000_000


def graph(path):
    """Проверить, что предыдущий шаг изменил только два тензора головы AFEW."""
    model = onnx.load(path)
    original, params, _ = adapt.graph()
    initializers = {item.name: item for item in model.graph.initializer}
    for tensor in params:
        tensor.CopyFrom(initializers[tensor.name])
    if model != original:
        raise ValueError("Исходный экспорт должен отличаться от AFEW только головой")
    head = np.column_stack([numpy_helper.to_array(t) for t in params])
    if head.shape != (len(video.CLASSES), adapt.FEATURES + 1):
        raise ValueError("Неверная размерность головы AFEW")
    layer = model.graph.node[-6]
    tensors = [initializers[name] for name in layer.input[1:]]
    w, b = [numpy_helper.to_array(t) for t in tensors]
    if layer.op_type != "Conv" or w.shape != (adapt.FEATURES, INPUTS, 1, 1):
        raise ValueError("Последняя свёртка отличается от ожидаемой 1×1")
    return model, tensors, head, w[:, :, 0, 0].copy(), b.copy()


class Encoder:
    """Оставляет штатные выходы adapt.Features и запоминает вход обучаемой свёртки."""

    def __init__(self, path):
        model = onnx.load(path)
        for name, shape in ((model.graph.node[-1].input[0], [None, adapt.FEATURES]),
                            (model.graph.node[-6].input[0], [None, INPUTS, 7, 7])):
            model.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])

    def run(self, names, feed):
        logits, values, conv = self.session.run(names, feed)
        self.inputs = np.ascontiguousarray(conv.reshape(len(conv), INPUTS, SITES).transpose(0, 2, 1))
        return logits, values


class Features(adapt.Features):
    def __init__(self, path, head, geometry):
        super().__init__(geometry)
        self.original = head
        self.encoder = Encoder(path)

    def extract(self, row, data):
        if row["split"] not in ("train", "validation"):
            raise ValueError("Закрытая часть не участвует в дообучении")
        self.index = -1
        return super().extract(row, data)

    def boxes(self, frame, *, eyes=None):
        self.index += 1
        # На обучении берём каждую пятую отметку, начиная с 0,4 с.
        if self.transform is not None and self.index % 5 != 2:
            return []
        return super().boxes(frame, eyes=eyes)

    def scores(self, frame, boxes, *, eyes=None):
        logits = super().scores(frame, boxes, eyes=eyes)
        self.values = self.encoder.inputs
        return logits


def forward(x, w, b):
    """Строка x — одна позиция карты признаков, столбцы — каналы."""
    z = x @ w.T
    z += b
    with np.errstate(over="ignore"):
        sigmoid = 1 / (1 + np.exp(-z))
    return z * sigmoid, sigmoid


def loss_grad(samples, labels, head, w, b):
    """Кросс-энтропия по клипам, с равным весом клипов разной длины."""
    counts = np.asarray([len(x) for x in samples])
    starts = np.cumsum(counts) - counts
    x = np.concatenate(samples)
    hidden, sigmoid = forward(x, w, b)
    pooled = np.add.reduceat(hidden, starts, axis=0)
    pooled /= counts[:, None]
    logits = pooled @ head[:, :-1].T + head[:, -1]
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    totals = probs.sum(axis=1)
    rows = np.arange(len(labels))
    loss = np.mean(np.log(totals) - logits[rows, labels])
    probs /= totals[:, None]
    probs[rows, labels] -= 1
    # d SiLU(z) / dz = sigmoid(z) + SiLU(z) × (1 − sigmoid(z)).
    delta = (probs @ head[:, :-1]) / len(labels)
    delta /= counts[:, None]
    grad = np.repeat(delta, counts, axis=0)
    grad *= sigmoid + hidden * (1 - sigmoid)
    return float(loss), grad.T @ x, grad.sum(axis=0)


def votes(validation, head, w, b):
    def pooled():
        for row, sample in validation:
            x = sample["x"]
            if not len(x):
                yield row, sample
                continue
            hidden, _ = forward(x.reshape(-1, w.shape[1]), w, b)
            values = hidden.reshape(len(x), SITES, -1).mean(axis=1)
            features = np.column_stack((values, np.ones(len(values), dtype=values.dtype)))
            yield row, dict(sample, x=features[:, None])
    return adapt.votes(pooled(), head)


def sources(manifest, fit):
    """Манифест проверяется полностью, содержимое отложенных клипов не открывается."""
    previous = json.loads((fit / "validation.json").read_text(encoding="utf-8"))
    if (previous["manifest"] != digest(manifest) or previous["weights"] != digest(fit / "best.onnx")
            or previous["best"]["predictions_sha256"] != digest(fit / "candidate.csv")):
        raise ValueError("После обучения головы изменились данные, веса или предсказания")
    rows = corpus.read_manifest(manifest)
    for row in rows:
        if row["origin"] == "https://doi.org/10.5281/zenodo.1188976":
            fields = Path(row["member"] or row["path"]).stem.split("-")
            if (len(fields) != 7 or fields[:2] != ["02", "01"] or fields[-1] != row["participant"]
                    or fields[-1] not in SPLITS[row["split"]] or LABELS.get(fields[2]) != row["expression"]):
                raise ValueError("Нарушено разбиение или разметка RAVDESS")
    selected = [row for row in rows if row["split"] in ("train", "validation")]
    validation = [row for row in selected if row["split"] == "validation"]
    reference = adapt.csv_data([("id", "participant", "expression")] +
                               [(r["id"], r["participant"], r["expression"]) for r in validation])
    if (not validation or len(selected) == len(validation)
            or previous["best"]["reference_sha256"] != digest(fit / "reference.csv")
            or (fit / "reference.csv").read_bytes() != reference):
        raise ValueError("Не совпадает состав или разметка валидационной части")
    return selected, reference, (fit / "candidate.csv").read_bytes()


def check_cache(cache, manifest, fit, create):
    files = [Path(__file__), Path(adapt.__file__), Path(video.__file__), Path(corpus.__file__),
             weights.ensure_weight(weights.EXPRESSIONS), weights.ensure_weight(weights.YUNET)]
    geometry = json.loads((fit / "validation.json").read_text(encoding="utf-8")).get("geometry", "rect")
    if geometry == "eyes":
        files.append(Path(crops.__file__))
    signature = dict(manifest=digest(manifest), head=digest(fit / "best.onnx"), geometry=geometry,
                     sha256={p.name: digest(p) for p in files}, seed=adapt.SEED, opencv=cv2.__version__,
                     ort=ort.__version__, onnx=onnx.__version__, numpy=np.__version__,
                     albumentations=adapt.A.__version__, provider="CPUExecutionProvider")
    meta = cache / "signature.json"
    if create:
        cache.mkdir(parents=True, exist_ok=True)
        if not any(cache.iterdir()):
            meta.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    if not meta.is_file() or json.loads(meta.read_text(encoding="utf-8")) != signature:
        raise ValueError("Кэш входов свёртки другой версии. Укажите новый каталог")
    return signature


def extract(rows, root, fit, cache, head, deadline, geometry="rect"):
    start = monotonic()
    model = Features(fit / "best.onnx", head, geometry)
    size = 0
    for i, row in enumerate(rows):
        if row["split"] not in ("train", "validation"):
            raise ValueError("В извлечение попал отложенный клип")
        if monotonic() >= deadline:
            raise TimeoutError("Лимит извлечения исчерпан. Признаки уже обработанных клипов сохранены")
        path = cache / (row["split"] + "-" + row["sha256"] + ".npz")
        if not path.exists():
            values = model.extract(row, corpus.clip_bytes(root, row))
            with path.with_suffix(".tmp").open("wb") as file:
                np.savez(file, **values)
            path.with_suffix(".tmp").replace(path)
        size += path.stat().st_size
        if size > MAX_CACHE_BYTES:
            raise ValueError("Превышен объём кэша входов свёртки")
        if i % 10 == 0 or i == len(rows) - 1:
            print(i + 1, len(rows), row["split"], round(monotonic() - start, 1), flush=True)


def design(train):
    # Две версии каждой последовательности получают одну и ту же метку роли.
    samples, labels = [], []
    for row, sample in train:
        if row["split"] != "train":
            raise ValueError("Для градиента разрешена только обучающая часть")
        x = sample["x"]
        if not len(x):
            continue
        if x.shape[1:] != (2, SITES, INPUTS):
            raise ValueError("Ожидались исходная и дополненная версии каждого кадра")
        samples.extend(x[:, i].reshape(-1, INPUTS) for i in range(2))
        labels.extend([video.CLASSES.index(row["expression"])] * 2)
    if len(set(labels)) < 2:
        raise ValueError("Для обучения нужны как минимум два класса с детекциями")
    return samples, np.asarray(labels)


def optimize(samples, labels, validation, head, w0, b0, baseline, deadline, epochs):
    start = monotonic()
    rng = np.random.default_rng(adapt.SEED)
    w, b = w0.copy(), b0.copy()
    best_count, best_epoch, best = -1, 0, None
    curve = []
    reason = "epochs"
    for epoch in range(epochs + 1):
        before = monotonic()
        if epoch and before + curve[-1]["epoch_s"] >= deadline:
            reason = "time"
            break
        order = rng.permutation(len(labels)) if epoch else np.arange(len(labels))
        total = 0.0
        for offset in range(0, len(order), BATCH):
            batch = order[offset:offset + BATCH]
            loss, dw, db = loss_grad([samples[i] for i in batch], labels[batch], head, w, b)
            if not np.isfinite(loss):
                raise ValueError("Неконечная функция потерь при обновлении свёртки")
            total += loss * len(batch)
            if epoch:
                w -= STEP * (dw + DECAY * (w - w0))
                b -= STEP * (db + DECAY * (b - b0))
        predicted = votes(validation, head, w, b)
        if not epoch and dict(predicted) != baseline:
            raise ValueError("До обновления свёртки не удалось воспроизвести результаты головы")
        count = sum(pred == row["expression"] for (_, pred), (row, _) in zip(predicted, validation, strict=True))
        curve.append(dict(epoch=epoch, mean_batch_ce=total / len(labels), validation_correct=count,
                          seconds=monotonic() - start, epoch_s=monotonic() - before))
        print(epoch, round(curve[-1]["mean_batch_ce"], 6), count, len(predicted),
              round(curve[-1]["seconds"], 2), flush=True)
        if count > best_count:
            best_count, best_epoch = count, epoch
            best = w.copy(), b.copy(), predicted
        if epoch - best_epoch >= PATIENCE:
            reason = "patience"
            break
    if len(curve) == 1:
        raise TimeoutError("Лимита не хватило на одну обучающую эпоху")
    return curve, reason, best_epoch, best, (w, b)


def export(model, tensors, w, b, path):
    for tensor, value in zip(tensors, (w[:, :, None, None], b), strict=True):
        tensor.CopyFrom(numpy_helper.from_array(value.copy(), tensor.name))
    onnx.checker.check_model(model)
    onnx.save(model, path)


def train(args, signature, reference, baseline, start):
    if args.out.exists():
        raise FileExistsError("Укажите новый каталог результатов")
    cache_bytes = sum(p.stat().st_size for p in args.cache.glob("*.npz"))
    if cache_bytes > MAX_CACHE_BYTES:
        raise ValueError("Превышен объём кэша входов свёртки")
    if digest(args.manifest) != signature["manifest"] or digest(args.fit / "best.onnx") != signature["head"]:
        raise ValueError("После извлечения изменились манифест или веса")
    model, tensors, head, w0, b0 = graph(args.fit / "best.onnx")
    samples, labels = design(adapt.cached(args.manifest, args.cache, "train"))
    validation = list(adapt.cached(args.manifest, args.cache, "validation"))
    if any(len(s["x"]) and s["x"].shape[1:] != (1, SITES, INPUTS) for _, s in validation):
        raise ValueError("Валидация должна содержать только исходные кадры")
    before = monotonic()
    curve, reason, epoch, best, last = optimize(
        samples, labels, validation, head, w0, b0, quality.read_rows(baseline, False),
        start + args.seconds, args.epochs)
    w, b, predicted = best
    candidate = adapt.csv_data([("id", "expression")] + predicted)
    args.out.mkdir(parents=True)
    np.savez(args.out / "last.npz", weight=last[0], bias=last[1])
    path = args.out / "best.onnx"
    if epoch:
        export(model, tensors, w, b, path)
    for name, content in (("reference", reference), ("baseline", baseline), ("candidate", candidate)):
        (args.out / f"{name}.csv").write_bytes(content)
    report = dict(signature=signature, manifest=signature["manifest"], weights=digest(path) if epoch else None,
                  geometry=signature.get("geometry", "rect"),
                  seed=adapt.SEED, batch=BATCH, learning_rate=STEP, decay=DECAY, patience=PATIENCE,
                  limit_s=args.seconds, max_epochs=args.epochs, best_epoch=epoch, stop=reason, curve=curve,
                  cache_bytes=cache_bytes, train_rows=len(samples), train_crops=sum(len(x) // SITES for x in samples),
                  train_class_counts={label: int(np.sum(labels == i)) // 2 for i, label in enumerate(video.CLASSES)},
                  validation_crops=sum(len(s["x"]) for _, s in validation),
                  conv=tensors[0].name, parameters=w.size + b.size,
                  conv_change=float(np.linalg.norm(w - w0)), bias_change=float(np.linalg.norm(b - b0)),
                  last_conv_change=float(np.linalg.norm(last[0] - w0)),
                  last_bias_change=float(np.linalg.norm(last[1] - b0)),
                  last_sha256=digest(args.out / "last.npz"), verified=False,
                  initial=quality.evaluate(reference, baseline),
                  best=quality.evaluate(reference, candidate, baseline=baseline),
                  preparation_s=before - start, total_s=monotonic() - start,
                  peak_bytes=getattr(psutil.Process().memory_info(), "peak_wset", None))
    (args.out / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("Лучшая эпоха", epoch, "Прирост", curve[epoch]["validation_correct"] - curve[0]["validation_correct"])


def verify(manifest, out):
    path = out / "validation.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report["best_epoch"]:
        print("Прироста нет. Сохраняется лучшая голова предыдущего шага")
        return
    if digest(out / "candidate.csv") != report["best"]["predictions_sha256"]:
        raise ValueError("После подбора изменились ответы валидации")
    start = monotonic()
    adapt.verify(manifest, out)
    report.update(verified=True, verify_s=monotonic() - start)
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("fit", type=Path, help="Каталог с результатами tools.adapt")
    parser.add_argument("cache", type=Path, help="Отдельный локальный кэш входов свёртки")
    parser.add_argument("out", type=Path, help="Новый каталог результатов")
    parser.add_argument("--stage", choices=("extract", "fit", "verify", "all"), default="all")
    parser.add_argument("--seconds", type=int, default=1500, help="Бюджет извлечения и обучения до проверки экспорта")
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    args = parser.parse_args()
    if args.seconds <= 0 or args.epochs <= 0:
        parser.error("Нужны положительные значения времени и числа эпох")
    if args.stage in ("fit", "all") and args.out.exists():
        parser.error("Укажите новый каталог результатов")
    cv2.setNumThreads(1)
    start = monotonic()
    rows, reference, baseline = sources(args.manifest, args.fit)
    if args.stage != "verify":
        create = args.stage in ("extract", "all")
        signature = check_cache(args.cache, args.manifest, args.fit, create)
        if create:
            _, _, head, _, _ = graph(args.fit / "best.onnx")
            extract(rows, args.manifest.parent, args.fit, args.cache, head, start + args.seconds,
                    signature["geometry"])
        if args.stage in ("fit", "all"):
            train(args, signature, reference, baseline, start)
    if args.stage in ("verify", "all"):
        verify(args.manifest, args.out)


if __name__ == "__main__":
    main()
