"""Локальное сравнение рамок faceocc2 и голосования по клипам RAVDESS."""
import argparse
import csv
import json
import math
import platform
from collections import defaultdict, deque
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import av
import cv2
import numpy as np
import onnxruntime as ort
import psutil

from backend import crops, quality, video, weights
from tools import ravdess, track_eval
from tools.inputs import INPUTS


FILES = {
    "yunet": weights.YUNET, "afew": weights.EXPRESSIONS, "vgaf": weights.VGAF,
    "b2": "enet_b2_8.onnx", "mtl": "enet_b0_8_va_mtl.onnx",
    "yolo": "yolov8n-face-lindevs.onnx", "rf": "face.onnx", "scrfd": "det_500m.onnx",
}
CHECKSUMS = {
    "b2": "180a9d4845b59393de4511598a0d1d34b705034691ea32959ce5009db7cf52b7",
    "mtl": "c43e056ad388d4a8dc911832b8291435b2af537f967e5870ebd731574ec7e812",
    "yolo": "8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414",
    "rf": "5612d284ddf3b3c918632a8196e29659e864696560f9503fb6642058feaf9cc5",
    "scrfd": "5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a",
}
THRESHOLDS = {"yunet": 0.75, "yolo": 0.75, "rf": 0.30, "scrfd": 0.50}
CROPS = ("rect", "square", "margin", "eyes")
DEFAULTS = ["afew-rect", "vgaf-rect", "afew-square", "afew-margin", "afew-eyes", "b2-rect", "mtl-rect"]
WINDOWS = (1.0, 0.0, 0.5, 1.5, 2.0)


def weight_checksum(name):
    return CHECKSUMS[name] if name in CHECKSUMS else weights.MODELS[FILES[name]][1]


def load(name, data, report):
    file = FILES[name]
    path = (data / "vision" if name in CHECKSUMS else weights.DIRECTORY) / file
    expected = weight_checksum(name)
    if ravdess.digest(path) != expected:
        raise ValueError(f"Контрольная сумма {file} не совпадает.")
    report["sha256"][file] = expected
    if name == "yunet":
        report["sessions"][name] = dict(provider="OpenCV CPU", max_side=640)
        return cv2.FaceDetectorYN.create(str(path), "", (320, 320), THRESHOLDS[name])
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    session.disable_fallback()
    report["sessions"][name] = dict(provider=session.get_providers(),
                                    inputs=[i.shape for i in session.get_inputs()],
                                    outputs=[o.shape for o in session.get_outputs()])
    return session


def normalized(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    return ((rgb - video.MEAN) / video.STD).transpose(2, 0, 1)


def yunet(model, pixels):
    h, w = pixels.shape[:2]
    ratio = min(1.0, 640 / max(h, w))
    size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
    if min(size) < 32:
        return
    model.setInputSize(size)
    _, faces = model.detect(pixels if ratio == 1 else cv2.resize(pixels, size, interpolation=cv2.INTER_AREA))
    if faces is None:
        return
    sx, sy = w / size[0], h / size[1]
    for row in faces:
        x, y, width, height = row[:4]
        eyes = row[4:8].reshape(2, 2) * [sx, sy]
        yield (x * sx, y * sy, (x + width) * sx, (y + height) * sy), float(row[-1]), eyes.tolist()


def yolo(model, pixels):
    h, w = pixels.shape[:2]
    length = max(h, w)
    square = cv2.copyMakeBorder(pixels, 0, length - h, 0, length - w, cv2.BORDER_CONSTANT)
    blob = cv2.dnn.blobFromImage(square, 1 / 255, (640, 640), swapRB=True)
    output, = model.run(None, {model.get_inputs()[0].name: blob})
    threshold = THRESHOLDS["yolo"]
    boxes = output[0].T.copy()
    boxes = boxes[boxes[:, 4] >= threshold]
    boxes[:, :2] -= boxes[:, 2:4] * 0.5
    boxes[:, :4] *= length / 640
    selected = cv2.dnn.NMSBoxes(boxes[:, :4].tolist(), boxes[:, 4].tolist(), threshold, 0.7)
    for i in selected:
        x, y, width, height, score = boxes[i]
        yield (x, y, x + width, y + height), float(score), []


def rf(model, pixels):
    h, w = pixels.shape[:2]
    blob = normalized(cv2.resize(pixels, (384, 384)))[None]
    outputs = model.run(None, {model.get_inputs()[0].name: blob})
    boxes, = [o[0] for o in outputs if o.shape[-1] == 4]
    logits, = [o[0] for o in outputs if o.shape[-1] != 4]
    # Воспроизводим max(sigmoid(logits)) из LibreYOLO/use-cases/blur-faces.
    scores = 1 / (1 + np.exp(-logits.max(axis=-1)))
    for i in np.flatnonzero(scores >= THRESHOLDS["rf"]):
        x, y, dx, dy = boxes[i] * [w, h, w / 2, h / 2]
        yield (x - dx, y - dy, x + dx, y + dy), float(scores[i]), []


def scrfd(model, pixels):
    h, w = pixels.shape[:2]
    ratio = 640 / max(h, w)
    rw, rh = max(1, int(w * ratio)), max(1, int(h * ratio))
    canvas = np.zeros((640, 640, 3), np.uint8)
    canvas[:rh, :rw] = cv2.resize(pixels, (rw, rh))
    blob = cv2.dnn.blobFromImage(canvas, 1 / 128, (640, 640), (127.5,) * 3, swapRB=True)
    raw = model.run(None, {model.get_inputs()[0].name: blob})
    boxes, scores, eyes = [], [], []
    for level, stride in enumerate((8, 16, 32)):
        # По два якоря на позицию. Смещения заданы в единицах шага уровня.
        for i in np.flatnonzero(raw[level][:, 0] >= THRESHOLDS["scrfd"]):
            y, x = divmod(i // 2, 640 // stride)
            dx, dy, dr, db = raw[level + 3][i]
            scale = stride * h / rh
            boxes.append([float(v * scale) for v in (x - dx, y - dy, dx + dr, dy + db)])
            scores.append(float(raw[level][i, 0]))
            eyes.append(((raw[level + 6][i, :4].reshape(2, 2) + [x, y]) * scale).tolist())
    for i in cv2.dnn.NMSBoxes(boxes, scores, 0, 0.4):
        x, y, width, height = boxes[i]
        yield (x, y, x + width, y + height), scores[i], eyes[i]


class Detector:
    def __init__(self, name, data, report):
        self.model = load(name, data, report)
        self.detect = {"yunet": yunet, "yolo": yolo, "rf": rf, "scrfd": scrfd}[name]
        self.samples = []

    def boxes(self, pixels):
        start = perf_counter()
        h, w = pixels.shape[:2]
        faces = []
        for box, score, eyes in self.detect(self.model, pixels):
            x, y, r, b = map(round, box)
            clipped = (max(0, x), max(0, y), min(w, r), min(h, b))
            if clipped[2] > clipped[0] and clipped[3] > clipped[1]:
                faces.append(dict(xyxy=clipped, score=score, eyes=eyes))
        self.samples.append(dict(faces=faces, ms=(perf_counter() - start) * 1000))
        return [f["xyxy"] for f in faces]


def timing(values):
    return dict(n=len(values), total_ms=sum(values), p50_p95_ms=np.percentile(values, [50, 95]).tolist())


def detection(args, report):
    gt, clip = args.data / "gt.txt", args.data / "faceocc2.webm"
    for path in (gt, clip):
        checksum = INPUTS[path.name][1]
        if ravdess.digest(path) != checksum:
            raise ValueError(f"Не совпала контрольная сумма файла {path.name}.")
        report["sha256"][path.name] = checksum
    for name in args.detectors:
        detector = Detector(name, args.data, report)
        samples = track_eval.detect(clip, track_eval.read_gt(gt), detector)
        tracker = video.Tracker(5)
        ids = []
        for row, (idx, time, target, boxes, iou, match) in zip(detector.samples, samples, strict=True):
            tracks = tracker.update(boxes, time)
            ids.append(tracks[match].id if match is not None else None)
            row.update(frame=idx + 1, seconds=time, target=target, iou=iou, matched_track=ids[-1])
        overlaps = [row["iou"] for row in detector.samples]
        result = dict(threshold=THRESHOLDS[name], N=len(samples), D50=sum(x >= .5 for x in overlaps),
                      D75=sum(x >= .75 for x in overlaps), tracking=track_eval.summarize(ids),
                      unpaired=sum(len(row["faces"]) for row in detector.samples) - sum(x >= .5 for x in overlaps),
                      all_iou_p10_p50_p90=np.percentile(overlaps, [10, 50, 90]).tolist(),
                      timing=timing([row["ms"] for row in detector.samples]))
        print(name, result, flush=True)
        report["results"][name] = result
        save(args.out / f"{name}.json", detector.samples)


def crop(image, face, mode, size):
    x, y, r, b = face["xyxy"]
    if mode == "rect":
        return cv2.resize(image[y:b, x:r], (size, size))
    if mode not in CROPS:
        raise ValueError(f"Неизвестный режим вырезки {mode}.")
    return crops.square_patch(image, face["xyxy"], size, eyes=face["eyes"] if mode == "eyes" else None,
                              scale=1.2 if mode == "margin" else 1)


def predict(model, name, mode, pixels, faces):
    source, = model.get_inputs()
    size = 260 if name == "b2" else 224
    inputs = np.stack([normalized(crop(pixels, f, mode, size)) for f in faces])
    scores, = model.run(None, {source.name: inputs})
    if scores.shape != (len(faces), 10 if name == "mtl" else 8) or not np.isfinite(scores).all():
        raise ValueError(f"Некорректный выход {name} {scores.shape}.")
    return scores[:, :8]


class Capture:
    """Используем тот же декодер и расписание, что и при загрузке MP4."""
    def boxes(self, pixels):
        self.pixels = pixels
        return []


def clip_frames(content, detector, variants, timings):
    capture = Capture()
    trackers = {key: video.Tracker(ravdess.FPS) for key in variants}
    for event in video.analyze_video(BytesIO(content), capture, ravdess.FPS):
        pixels = capture.pixels
        boxes = detector.boxes(pixels)
        row = detector.samples.pop()
        timings["detector"].append(row["ms"])
        row.update(seconds=event["time"], source_fps=event["sourceFps"], shape=pixels.shape[:2])
        faces = row["faces"]
        for key, model in variants.items():
            tracks = trackers[key].update(boxes, event["time"])
            if not faces:
                continue
            start = perf_counter()
            scores = predict(model, *key.split("-"), pixels, faces)
            timings[key].append((perf_counter() - start) * 1000)
            for face, track, logits in zip(faces, tracks, scores, strict=True):
                x, y, r, b = track.box
                face.update(box=[x, y, r - x, b - y], track=track.id)
                face[key] = dict(expression=track.classify(logits), logits=logits.tolist())
        yield row


def score(frames, key):
    return ravdess.score_clip([dict(faces=[dict(box=f["box"], expression=f[key]["expression"])
                                         for f in row["faces"]]) for row in frames])


def rescore(frames, key, window_s, check=False):
    """Голосование по исходным оценкам. При смене клипа история каждого ID начинается заново."""
    if not math.isfinite(window_s) or window_s < 0:
        raise ValueError("Окно должно быть конечным и неотрицательным.")
    history = defaultdict(deque)
    window = round(window_s * 1e9)
    previous = -1
    replay = []
    for row in frames:
        now = round(row["seconds"] * 1e9)
        if now <= previous:
            raise ValueError("Нарушена последовательность временных отметок.")
        previous = now
        faces = []
        seen = set()
        for face in row["faces"]:
            track = face["track"]
            if track in seen:
                raise ValueError("Трек повторяется на одной отметке.")
            seen.add(track)
            samples = history[track]
            while samples and samples[0][0] <= now - window:
                samples.popleft()
            scores = np.asarray(face[key]["logits"], dtype=np.float32)
            if scores.shape != (len(video.CLASSES),) or not np.isfinite(scores).all():
                raise ValueError("Некорректные оценки в кэше.")
            samples.append((now, scores))
            mean = np.mean([item[1] for item in samples], axis=0)
            label = video.CLASSES[int(mean.argmax())]
            if check and label != face[key]["expression"]:
                raise ValueError("Не воспроизведено исходное сглаживание.")
            faces.append(dict(box=face["box"], expression=label))
        replay.append(dict(faces=faces))
    return ravdess.score_clip(replay)


def read_cache(path, key="afew-rect"):
    """Входы ограничены одним опытом с неизменными детектором, весами, треками и геометрией."""
    metadata = json.loads((path / "result.json").read_text(encoding="utf-8"))
    name = key.split("-")[0]
    detectors = metadata.get("detectors", [])
    if (metadata["task"] != "clips" or metadata["classes"] != list(video.CLASSES)
            or key not in metadata["results"] or metadata["fps"] != ravdess.FPS
            or len(detectors) != 1 or detectors[0] not in THRESHOLDS
            or metadata["threshold"] != THRESHOLDS[detectors[0]]
            or any(metadata["sha256"].get(FILES[item]) != weight_checksum(item) for item in (name, detectors[0]))):
        raise ValueError("Кэш относится к другой конфигурации.")
    with (path / "predictions.csv").open(encoding="utf-8", newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["model"] == key]
    expected = {r["clip"]: r for r in rows}
    actors = metadata["results"][key]["actors"]
    # В старых журналах до проверки точных повторов сохранялись все 52 имени на актёра.
    selected = metadata.get("selected")
    complete = (sorted(selected) == sorted(expected) if selected is not None
                else len(expected) == 52 * len(actors))
    if (not actors or len(rows) != len(expected) or not complete
            or {r["actor"] for r in rows} != set(actors)
            or not set(actors) <= set(ravdess.SPLITS[metadata["split"]])):
        raise ValueError("Неполная или смешанная часть выборки.")
    saved = []
    with (path / "frames.jsonl").open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            clip, frames = item["clip"], item["frames"]
            reference = expected.pop(clip, None)
            if reference is None:
                raise ValueError("Повторный или неизвестный клип в журнале кадров.")
            original = rescore(frames, key, metadata["window_s"], check=True)
            if any(str(value) != reference[k] for k, value in original.items()):
                raise ValueError("Не воспроизведено исходное голосование.")
            actor = Path(clip).stem.split("-")[-1]
            if (actor not in actors or reference["actor"] != actor
                    or reference["actual"] != ravdess.LABELS[clip.split("-")[2]]):
                raise ValueError("Метка или участник не соответствуют имени клипа.")
            saved.append((dict(clip=clip, actor=actor, actual=reference["actual"]), frames))
    if expected:
        raise ValueError("Пропущены клипы в кэше.")
    return saved


def window_rows(saved, window_s, key="afew-rect"):
    return [dict(**info, **rescore(frames, key, window_s)) for info, frames in saved]


def sweep(cache, out, report):
    saved = read_cache(cache)
    actors = sorted({info["actor"] for info, _ in saved})
    for name in ("frames.jsonl", "result.json", "predictions.csv"):
        report["sha256"][name] = ravdess.digest(cache / name)
    original = json.loads((cache / "result.json").read_text(encoding="utf-8"))
    report["detectors"] = original["detectors"]
    report["split"] = original["split"]
    report["model"] = "afew-rect"
    report["baseline_s"] = WINDOWS[0]
    results = {}
    with (out / "predictions.csv").open("x", encoding="utf-8", newline="") as file:
        writer = None
        for window in WINDOWS:
            rows = window_rows(saved, window)
            results[str(window)] = rows
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=["seconds", *rows[0]])
                writer.writeheader()
            for row in rows:
                writer.writerow(dict(seconds=window, **row))
    report["results"] = summarize(results, actors)


def predictions_csv(rows):
    return ("id,expression\n" + "".join(f"{r['clip']},{r['predicted']}\n" for r in rows)).encode()


def summarize(results, actors):
    baseline = next(iter(results))
    control = predictions_csv(results[baseline])
    expected = {r["clip"]: (r["actor"], r["actual"]) for r in results[baseline]}
    if {a for a, _ in expected.values()} != set(actors):
        raise ValueError("Состав участников отличается от контроля.")
    reference = ("id,participant,expression\n" + "".join(
        f"{r['clip']},{r['actor']},{r['actual']}\n" for r in results[baseline])).encode()
    summary = {}
    for key, rows in results.items():
        if len(rows) != len(expected) or any(expected.get(r["clip"]) != (r["actor"], r["actual"]) for r in rows):
            raise ValueError(f"Эталон или состав клипов {key} отличается от контроля.")
        metrics = quality.evaluate(reference, predictions_csv(rows), baseline=control)
        by_actor = {a: ravdess.aggregate([r for r in rows if r["actor"] == a]) for a in actors}
        totals = ravdess.aggregate(rows)
        for field in ("expressions", "tones"):
            if totals.pop(field)["confusion"] != metrics[field]["confusion"]:
                raise ValueError(f"Две оценки {field} для {key} не совпадают.")
        summary[key] = dict(actors=by_actor, baseline=baseline, **totals, **metrics)
    return summary


def clips(args, report):
    detector_name, = args.detectors
    if detector_name not in {"yunet", "scrfd"} and any(v.endswith("-eyes") for v in args.variants):
        raise ValueError("Для выравнивания по глазам нужны точки YuNet или SCRFD.")
    detector = Detector(detector_name, args.data, report)
    models = {n: load(n, args.data, report) for n in sorted({v.split("-")[0] for v in args.variants})}
    variants = {v: models[v.split("-")[0]] for v in args.variants}
    timings, results = defaultdict(list), defaultdict(list)
    with (args.out / "frames.jsonl").open("x", encoding="utf-8") as raw, (
            args.out / "predictions.csv").open("x", encoding="utf-8", newline="") as predictions:
        writer = None
        for actor in args.actors:
            path = args.data / f"actor{actor}.zip"
            selected = ravdess.verify_archive(path, actor)
            report.setdefault("selected", []).extend(clip for clip, _ in selected)
            report["sha256"][path.name] = ravdess.digest(path)
            with ZipFile(path) as archive:
                for idx, (clip, member) in enumerate(selected, 1):
                    frames = list(clip_frames(archive.read(member), detector, variants, timings))
                    print(json.dumps(dict(clip=clip, frames=frames), separators=(",", ":"), allow_nan=False),
                          file=raw, flush=True)
                    for key in variants:
                        row = dict(model=key, actor=actor, clip=clip,
                                   actual=ravdess.LABELS[clip.split("-")[2]], **score(frames, key))
                        if writer is None:
                            writer = csv.DictWriter(predictions, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        results[key].append(row)
                    if idx == 1 or idx % 10 == 0 or idx == len(selected):
                        predictions.flush()
                        print(actor, idx, {k: sum(r["actual"] == r["predicted"] for r in rows)
                                           for k, rows in results.items()}, flush=True)
    report["timing"] = {key: timing(times) for key, times in timings.items()}
    report["results"] = summarize(results, args.actors)
    report["threshold"] = THRESHOLDS[detector_name]
    report["split"] = next(key for key, group in ravdess.SPLITS.items() if args.actors[0] in group)


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["detection", "clips", "windows"])
    parser.add_argument("--cache", type=Path, help="Каталог с результатами clips для пересчёта окна AFEW")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path(".local-data"))
    parser.add_argument("--detectors", nargs="+", choices=THRESHOLDS, default=["yunet"])
    parser.add_argument("--actors", nargs="+", choices=ravdess.MD5, default=["01", "02"])
    parser.add_argument("--variants", nargs="+", choices=[f"{name}-{mode}" for mode in CROPS
                        for name in ("afew", "vgaf", "b2", "mtl")], default=DEFAULTS)
    args = parser.parse_args()
    if (args.task == "windows") != (args.cache is not None):
        parser.error("Только для windows необходимо указать --cache.")
    if args.task == "clips" and len(args.detectors) != 1:
        parser.error("Для клипов укажите один детектор.")
    if not any(set(args.actors) <= set(group) for group in ravdess.SPLITS.values()):
        parser.error("Для сравнения выберите участников одной части выборки.")
    if any(len(set(xs)) != len(xs) for xs in (args.detectors, args.variants, args.actors)):
        parser.error("Повтор участника, модели или детектора.")
    args.out.mkdir(parents=True)
    cv2.setNumThreads(1)
    start = perf_counter()
    report = dict(task=args.task, detectors=args.detectors, started=datetime.now(timezone.utc).isoformat(),
                  sha256={p.name: ravdess.digest(p) for p in map(Path, [
                      __file__, crops.__file__, video.__file__, quality.__file__, ravdess.__file__, track_eval.__file__])},
                  versions=dict(python=platform.python_version(), os=platform.platform(), opencv=cv2.__version__,
                                ort=ort.__version__, av=av.__version__, numpy=np.__version__),
                  classes=video.CLASSES, fps=ravdess.FPS, window_s=video.WINDOW_SECONDS, sessions={}, results={})
    if args.task == "clips":
        clips(args, report)
    elif args.task == "windows":
        sweep(args.cache, args.out, report)
    else:
        detection(args, report)
    memory = psutil.Process().memory_info()
    report.update(duration_s=perf_counter() - start, peak_bytes=getattr(memory, "peak_wset", None))
    save(args.out / "result.json", report)


if __name__ == "__main__":
    main()
