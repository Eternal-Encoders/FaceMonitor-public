"""Дообучить регрессию рамок YuNet на EasyPortrait или проверить зафиксированные веса."""
import argparse
import csv
import inspect
import json
import os
import platform
import re
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from queue import LifoQueue
from time import perf_counter

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import numpy as np
import onnx
from onnx import numpy_helper

from backend import video, weights
from .ravdess import digest


SOURCE = weights.DIRECTORY / weights.YUNET
STRIDES = (8, 16, 32)
SCORE = 0.75
MIN_IOU = 0.50
MIN_SAMPLES = 12
RIDGE = 0.05
STEPS = (0.25, 0.50, 0.75, 1.00)
SEED = 42
REPEATS = 2000


def save(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)


def manifest_rows(path, *, include_test=False):
    """Проверить разбиение по метаданным. Координаты и пиксели читает только image()."""
    splits = {key: [] for key in ("train", "validation", "test")}
    participants = {}
    seen = {key: set() for key in ("id", "path", "sha256")}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            part, person = row["split"], row["participant"].strip()
            if part not in splits or not person or participants.setdefault(person, part) != part:
                raise ValueError("Неизвестная часть или пересечение участников")
            row["participant"] = person
            name = Path(row["path"])
            if not name.name or name.anchor or ".." in name.parts or not re.fullmatch("[a-f0-9]{64}", row["sha256"]):
                raise ValueError("Нужны относительный путь и SHA-256 в нижнем регистре")
            for key, values in seen.items():
                value = name if key == "path" else row[key].strip()
                if not value or value in values:
                    raise ValueError(f"Пустое или повторное значение поля {key}")
                values.add(value)
            if part == "test" and not include_test:
                row = dict(id=row["id"], participant=person, split=part)
            splits[part].append(row)
    if not all(splits.values()):
        raise ValueError("Ожидались непустые части train, validation и test")
    return splits


def image(root, row):
    path = (root / row["path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Изображение вне каталога манифеста")
    data = path.read_bytes()
    if sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Изменилась контрольная сумма изображения {row['id']}")
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Не удалось прочитать изображение {row['id']}")
    h, w = frame.shape[:2]
    x, y, width, height = (int(row[k]) for k in ("x", "y", "width", "height"))
    if not (0 <= x < x + width <= w and 0 <= y < y + height <= h):
        raise ValueError(f"Некорректная рамка {row['id']}")
    return frame, (x, y, x + width, y + height)


def train_views(frame, target, seed):
    h, w = frame.shape[:2]
    ratio = min(1.0, 640 / max(h, w))
    rw, rh = max(1, round(w * ratio)), max(1, round(h * ratio))
    if min(rw, rh) < 32:
        return
    if ratio < 1:
        frame = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA)
    truth = np.asarray(target) * [rw / w, rh / h, rw / w, rh / h]
    yield frame, truth
    transform = A.Compose([
        A.Affine(scale=(0.80, 1.05), keep_ratio=True, rotate=(-5, 5), p=1),
        A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.7),
        A.GaussianBlur(blur_limit=(3, 5), p=0.25),
        A.ImageCompression(quality_range=(60, 94), p=0.5),
        A.CoarseDropout(num_holes_range=(1, 1), hole_height_range=(0.03, 0.07),
                        hole_width_range=(0.03, 0.07), p=0.15),
    ], bbox_params=A.BboxParams(format="pascal_voc", min_visibility=0.8, label_fields=["labels"]), seed=seed)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    changed = transform(image=rgb, bboxes=[truth.tolist()], labels=[0])
    if len(changed["bboxes"]):
        yield cv2.cvtColor(changed["image"], cv2.COLOR_RGB2BGR), np.asarray(changed["bboxes"][0])


def tensors(model, level):
    prefix = f"bbox_head.multi_level_bbox.{level}.conv2."
    params = {p.name: p for p in model.graph.initializer}
    return params[prefix + "weight"], params[prefix + "bias"]


def parameters(model):
    result = {}
    for level, stride in enumerate(STRIDES):
        kernel, bias = map(numpy_helper.to_array, tensors(model, level))
        if kernel.shape != (4, 1, 3, 3) or bias.shape != (4,):
            raise ValueError("Неизвестная структура последней свёртки YuNet")
        result[stride] = np.column_stack((kernel.reshape(4, 9), bias)).astype(np.float64)
    return result


def example(stride, target, weights0, features, bbox, cls, obj):
    """Самая уверенная положительная ячейка одного уровня до подавления повторов."""
    confidence = np.sqrt(np.clip(cls.ravel(), 0, 1) * np.clip(obj.ravel(), 0, 1))
    candidates = np.flatnonzero(confidence >= SCORE)
    for i in candidates[np.argsort(-confidence[candidates], kind="stable")]:
        r, c = divmod(int(i), features.shape[-1])
        center = (bbox[0, i, :2] + [c, r]) * stride
        half = np.exp(bbox[0, i, 2:]) * (stride / 2)
        iou = video.overlap(target, np.r_[center - half, center + half])
        if not np.isfinite(iou) or iou < MIN_IOU:
            continue
        # Depthwise Conv с нулевым дополнением и отдельным смещением каждого канала.
        padded = np.pad(features[0], ((0, 0), (1, 1), (1, 1)))
        patch = padded[:, r:r + 3, c:c + 3].reshape(4, 9)
        x = np.column_stack((patch, np.ones(4)))
        np.testing.assert_allclose((x * weights0).sum(axis=1), bbox[0, i], atol=1e-5, rtol=1e-5)
        size = target[2:] - target[:2]
        y = np.r_[(target[:2] + size / 2) / stride - [c, r], np.log(size / stride)]
        return x, y
    return None


def extract(root, rows, base):
    if any(row["split"] != "train" for row in rows):
        raise ValueError("Для обучения разрешена только часть train")
    net = cv2.dnn.readNetFromONNX(str(SOURCE))
    names = [name for i, s in enumerate(STRIDES)
             for name in (f"onnx_node!Conv_{60 + 2 * i}", f"bbox_{s}", f"cls_{s}", f"obj_{s}")]
    samples = {s: [] for s in STRIDES}
    log = []
    for row in rows:
        seed = (SEED + int(row["sha256"][:8], 16)) % 2**32
        for version, (frame, truth) in enumerate(train_views(*image(root, row), seed)):
            h, w = frame.shape[:2]
            padded = cv2.copyMakeBorder(frame, 0, -h % 32, 0, -w % 32, cv2.BORDER_CONSTANT)
            net.setInput(cv2.dnn.blobFromImage(padded))
            outputs = net.forward(names)
            used = []
            for i, stride in enumerate(STRIDES):
                item = example(stride, truth, base[stride], *outputs[4 * i:4 * i + 4])
                if item is not None:
                    samples[stride].append(item)
                    used.append(stride)
            log.append(dict(id=row["id"], augmented=bool(version), strides=used))
    return samples, log


def residuals(x, y, params):
    return y - np.einsum("nck,ck->nc", x, params)


def solve(x, y, params):
    """Отдельная гребневая регрессия поправки девяти весов и смещения для каждого канала."""
    error = residuals(x, y, params)
    regularizer = np.eye(x.shape[-1]) * (RIDGE * len(x))
    return np.stack([np.linalg.solve(a.T @ a + regularizer, a.T @ b)
                     for a, b in zip(x.transpose(1, 0, 2), error.T, strict=True)])


def export(path, params):
    model = onnx.load(SOURCE)
    for i, stride in enumerate(STRIDES):
        if stride not in params:
            continue
        kernel, bias = tensors(model, i)
        matrix = params[stride].astype(np.float32)
        if not np.isfinite(matrix).all():
            raise ValueError("Получены нечисловые параметры рамки")
        kernel.CopyFrom(numpy_helper.from_array(matrix[:, :-1].reshape(4, 1, 3, 3), kernel.name))
        bias.CopyFrom(numpy_helper.from_array(matrix[:, -1], bias.name))
    onnx.checker.check_model(model)
    onnx.save(model, path)


class Recorder:
    """Сохранить необработанные строки OpenCV после NMS рядом с рамками приложения."""
    def __init__(self, path):
        self.net = cv2.FaceDetectorYN.create(str(path), "", (320, 320), SCORE)

    def __getattr__(self, name):
        return getattr(self.net, name)

    def detect(self, frame):
        status, self.raw = self.net.detect(frame)
        return status, self.raw


class Localizer(video.Models):
    """Штатный Models.boxes с одним детектором, без загрузки классификатора."""
    def __init__(self, path):
        self.score_threshold = SCORE
        self.recorder = Recorder(path)
        self.detectors = LifoQueue()
        self.detectors.put(self.recorder)

    def measure(self, frame, truth):
        self.recorder.raw = None
        start = perf_counter()
        boxes = self.boxes(frame)
        ms = (perf_counter() - start) * 1000
        iou = max((video.overlap(truth, box) for box in boxes), default=0.0)
        raw = self.recorder.raw
        return dict(boxes=boxes, raw=[] if raw is None else raw.tolist(), iou=iou, ms=ms)


def metrics(frames):
    iou = np.array([f["iou"] for f in frames])
    counts = np.array([len(f["boxes"]) for f in frames])
    d50, d75 = int(sum(iou >= 0.50)), int(sum(iou >= 0.75))
    total, n = int(counts.sum()), len(frames)
    return dict(N=n, D50=d50, D75=d75, recall50=d50 / n, recall75=d75 / n,
                missed50=n - d50, missed75=n - d75, empty=int(sum(counts == 0)),
                unpaired50=total - d50, unpaired75=total - d75, mean_iou=float(iou.mean()),
                iou_p10_p50_p90=np.percentile(iou, [10, 50, 90]).tolist(),
                ms_p50_p95=np.percentile([f["ms"] for f in frames], [50, 95]).tolist())


def rank(report):
    return report["D50"], report["D75"], report["mean_iou"], -report["unpaired50"]


def intervals(rows, control, trained):
    """Одни и те же выборки участников для исходной модели, обученной и их разности."""
    participants, inverse = np.unique([r["participant"] for r in rows], return_inverse=True)
    k = len(participants)
    if k < 2:
        return dict(participants=k, ci95=None)
    keys = ("recall50", "recall75", "mean_iou", "missed50_per_frame", "missed75_per_frame",
            "empty_per_frame", "unpaired50_per_frame", "unpaired75_per_frame")
    draws = np.random.default_rng(SEED).integers(k, size=(REPEATS, k))
    totals = np.bincount(inverse)[draws].sum(axis=1)

    def bootstrap(frames):
        sums = np.zeros((k, len(keys)))
        for person, frame in zip(inverse, frames, strict=True):
            iou, n = frame["iou"], len(frame["boxes"])
            a, b = int(iou >= 0.5), int(iou >= 0.75)
            sums[person] += [a, b, iou, 1 - a, 1 - b, not n, n - a, n - b]
        return sums[draws].sum(axis=1) / totals[:, None]

    a, b = bootstrap(control), bootstrap(trained)
    ci = {key: dict(zip(keys, np.percentile(data, [2.5, 97.5], axis=0).T.tolist(), strict=True))
          for key, data in (("control", a), ("trained", b), ("trained_minus_control", b - a))}
    return dict(participants=k, ci95=ci)


def evaluate(root, rows, paths, output):
    models = [(key, Localizer(path)) for key, path in paths.items()]
    frames = {key: [] for key in paths}
    with (output / "frames.jsonl").open("x", encoding="utf-8") as log:
        for i, row in enumerate(rows):
            frame, truth = image(root, row)
            start = i % len(models)
            record = dict(id=row["id"], participant=row["participant"], target=truth, hw=frame.shape[:2])
            for key, model in models[start:] + models[:start]:
                record[key] = model.measure(frame, truth)
                frames[key].append(record[key])
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=log)
    return frames, {name: metrics(data) for name, data in frames.items()}


def signature(manifest):
    if not weights.matches(SOURCE, weights.MODELS[weights.YUNET][1]):
        raise ValueError("Не найдены проверенные исходные веса YuNet")
    functions = inspect.getsource(video.Models.boxes) + inspect.getsource(video.overlap)
    return dict(manifest=digest(manifest), control=digest(SOURCE), code=digest(Path(__file__)),
                boxes_and_overlap=sha256(functions.encode()).hexdigest(),
                python=platform.python_version(), opencv=cv2.__version__, onnx=onnx.__version__,
                numpy=np.__version__, albumentations=A.__version__)


def fit(root, parts, output, report):
    start = perf_counter()
    base = parameters(onnx.load(SOURCE))
    samples, views = extract(root, parts["train"], base)
    save(output / "positives.json", views)
    design = {s: tuple(map(np.stack, zip(*items))) for s, items in samples.items() if len(items) >= MIN_SAMPLES}
    if not design:
        raise ValueError("Недостаточно положительных ячеек для дообучения")
    delta = {s: solve(x, y, base[s]) for s, (x, y) in design.items()}
    report.update(train_n=len(parts["train"]), positives={s: len(items) for s, items in samples.items()},
                  train_images_used=len({v["id"] for v in views if set(v["strides"]) & design.keys()}),
                  min_iou=MIN_IOU, min_samples=MIN_SAMPLES, ridge=RIDGE, curve={})
    paths = {"control": SOURCE}
    for step in (0.0, *STEPS):
        name = f"step{round(step * 100)}" if step else "control"
        if step:
            paths[name] = output / f"{name}.onnx"
            export(paths[name], {s: base[s] + step * correction for s, correction in delta.items()})
        actual = parameters(onnx.load(paths[name]))
        changes = {s: int(np.count_nonzero(actual[s] != base[s])) for s in STRIDES}
        if step and not any(changes.values()):
            raise ValueError("Веса YuNet после дообучения не изменились")
        loss = {s: float(np.mean(residuals(x, y, actual[s]) ** 2)) for s, (x, y) in design.items()}
        report["curve"][name] = dict(step=step, sha256=digest(paths[name]), changed=changes, train_mse=loss)
    report["training_seconds"] = perf_counter() - start
    start = perf_counter()
    frames, scores = evaluate(root, parts["validation"], paths, output)
    report["validation_seconds"] = perf_counter() - start
    for name in paths:
        report["curve"][name]["validation"] = scores[name]
    chosen = max((name for name in paths if name != "control"), key=lambda name: rank(scores[name]))
    trained = output / "trained.onnx"
    trained.write_bytes(paths[chosen].read_bytes())
    if digest(trained) != report["curve"][chosen]["sha256"]:
        raise ValueError("Весовой файл изменился после валидации")
    index = next((i for i, frame in enumerate(frames[chosen]) if frame["boxes"]), 0)
    row = parts["validation"][index]
    detector = Localizer(trained)
    probe = detector.measure(*image(root, row))
    expected = frames[chosen][index]
    if probe["boxes"] != expected["boxes"] or probe["raw"] != expected["raw"]:
        raise ValueError("Повторная загрузка выбранных весов изменила детекции")
    report.update(reload_verified=True, probe=dict(id=row["id"], detections=len(probe["boxes"])),
                  nms=detector.recorder.getNMSThreshold(), top_k=detector.recorder.getTopK())
    report.update(selected=chosen, improved=rank(scores[chosen]) > rank(scores["control"]),
                  control=scores["control"], trained=scores[chosen],
                  paired=intervals(parts["validation"], frames["control"], frames[chosen]))


def run(mode, manifest, directory, output=None):
    start = perf_counter()
    cv2.setNumThreads(1)
    current = signature(manifest)
    report = dict(started_utc=datetime.now(timezone.utc).isoformat(), inputs=current, seed=SEED,
                  split="validation" if mode == "fit" else "test", repeats=REPEATS, score=SCORE,
                  opencv_threads=cv2.getNumThreads(), provider="OpenCV CPU")
    lock = directory / "lock.json"
    trained = directory / "trained.onnx"
    if mode == "fit":
        parts = manifest_rows(manifest)
        directory.mkdir(parents=True)
        output = directory
        fit(manifest.parent, parts, output, report)
    elif mode == "test" and output is not None:
        frozen = json.loads(lock.read_text(encoding="utf-8"))
        if frozen != dict(inputs=current, trained=digest(trained), result=digest(directory / "result.json")):
            raise ValueError("После фиксации изменились данные, веса, среда или код")
        marker = directory / "test-opened.json"
        if marker.exists():
            raise ValueError("Закрытая проверка для этих весов уже открывалась")
        output.mkdir(parents=True)
        save(marker, dict(utc=report["started_utc"], lock=digest(lock)))
        parts = manifest_rows(manifest, include_test=True)
        frames, scores = evaluate(manifest.parent, parts["test"], {"control": SOURCE, "trained": trained}, output)
        report.update(lock=digest(lock), trained_sha256=frozen["trained"], **scores,
                      paired=intervals(parts["test"], frames["control"], frames["trained"]))
    else:
        raise ValueError("Для test нужен отдельный новый каталог")
    if current != signature(manifest):
        raise ValueError("Манифест или код изменился за время эксперимента")
    report["seconds"] = perf_counter() - start
    save(output / "result.json", report)
    if mode == "fit":
        save(lock, dict(inputs=current, trained=digest(trained), result=digest(output / "result.json")))
    print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("fit", "test"):
        sub = commands.add_parser(mode)
        sub.add_argument("manifest", type=Path)
        sub.add_argument("directory", type=Path, help="Каталог обучения и фиксации модели")
        if mode == "test":
            sub.add_argument("output", type=Path, help="Новый каталог результатов закрытой проверки")
    try:
        run(**vars(parser.parse_args()))
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))
