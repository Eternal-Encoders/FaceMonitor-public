"""Сравнить голоса за роли RAVDESS при девяти режимах JPEG на валидации."""
import argparse
import json
import math
import os
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from statistics import median
from time import monotonic_ns, perf_counter

import av
import cv2
import psutil
from av.stream import Disposition

from backend import quality, runtime, video, weights
from tools import paired_stream, ravdess


ACTORS = tuple(map(str, range(13, 19)))
MODEL = "afew-adapted"
SOURCE_FPS, ANALYSIS_FPS = 10, 5
SEED, REPEATS = 42, 2000
ENV = dict(FM_OPENVINO="1", FM_CPU_SLOTS="6", FM_DETECTORS="4", FM_PROFILE="1",
           FM_ORT_THREADS="1", FM_DML_BATCH="0")


def profile(width, quality=85, gain=1.0):
    return dict(width=width, height=width * 9 // 16, quality=quality, gain=gain)


PROFILES = {
    "base": profile(1280), "half": profile(640), "quarter": profile(320), "eighth": profile(160),
    "jpeg30": profile(1280, quality=30), "dark": profile(1280, gain=0.4), "bright": profile(1280, gain=1.6),
    "combined": profile(160, quality=60, gain=0.7), "weaker": profile(128, quality=60, gain=0.7),
}


def sample_frames(content, info):
    """Первый кадр каждого интервала по PTS. Пропущенные интервалы не сдвигают сетку."""
    with av.open(BytesIO(content)) as container:
        streams = [s for s in container.streams.video if Disposition.attached_pic not in s.disposition]
        if len(streams) != 1:
            raise ValueError("Ожидалась ровно одна видеодорожка без учёта обложек")
        stream = streams[0]
        info["ignored_audio_streams"] = len(container.streams.audio)
        if (stream.width, stream.height) != (1280, 720) or not stream.average_rate:
            raise ValueError("Нужен исходник 1280 × 720 с известной частотой")
        origin = (container.start_time or 0) / av.time_base
        last_tick = -1
        previous = -1
        for index, frame in enumerate(container.decode(stream)):
            if frame.time is None or not math.isfinite(frame.time) or frame.rotation:
                raise ValueError("Ожидались кадры с PTS без поворота")
            pts = max(0.0, frame.time - origin)
            if pts < previous:
                raise ValueError("Время кадра убывает")
            previous = pts
            tick = int(pts * SOURCE_FPS + 1e-6)
            if tick == last_tick:
                continue
            last_tick = tick
            yield tick, index, pts, frame.to_ndarray(format="bgr24")
        if last_tick < 0:
            raise ValueError("Пустая видеодорожка")
        info.update(width=stream.width, height=stream.height, fps=float(stream.average_rate),
                    decoded=index + 1, last_pts_s=previous, source_ticks=last_tick + 1,
                    analysis_ticks=last_tick * ANALYSIS_FPS // SOURCE_FPS + 1)


def encode(pixels, config):
    """Один независимый вариант. Исходный BGR-кадр остаётся без изменений."""
    if config["gain"] != 1.0:
        pixels = cv2.convertScaleAbs(pixels, alpha=config["gain"])
    size = config["width"], config["height"]
    if pixels.shape[1::-1] != size:
        pixels = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, config["quality"]])
    if not ok:
        raise ValueError("Не удалось закодировать JPEG")
    return jpeg


def measure(content, info, models):
    """Храним числовые события одного клипа. Между вариантами нет общей истории трекера."""
    tracks = {name: video.Tracker(ANALYSIS_FPS) for name in PROFILES}
    events = {name: [] for name in PROFILES}
    last_sample = -1
    for tick, index, pts, pixels in sample_frames(content, info):
        sample = tick * ANALYSIS_FPS // SOURCE_FPS
        selected = sample != last_sample
        last_sample = sample
        base_width = None
        for name, config in PROFILES.items():
            started = monotonic_ns()
            jpeg = encode(pixels, config)
            row = dict(tick=tick, index=index, timeNs=round(pts * 1e9), time=pts,
                       jpeg_bytes=jpeg.nbytes, analyzed=selected)
            if selected:
                timing = dict(detectorWait=0, classifierWait=0, decodeStart=monotonic_ns())
                image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
                if image is None or image.shape[:2] != (config["height"], config["width"]):
                    raise ValueError("Ошибка декодирования JPEG или неверный размер")
                faces = video.analyze_faces(image, pts, models, tracks[name], timing)
                if name == "base" and faces:
                    largest = max(faces, key=lambda face: face["box"][2] * face["box"][3])
                    base_width = largest["box"][2]
                row.update(analysis_tick=sample, faces=faces, profileNs=timing,
                           width_from_base_px=None if base_width is None else base_width * config["width"])
            row["processing_ns"] = monotonic_ns() - started
            events[name].append(row)
    return events


def score(source, info, name, frames):
    analyzed = [f for f in frames if f["analyzed"]]
    result = ravdess.score_clip(analyzed)
    return dict(profile=name, actor=source.actor, clip=source.name, actual=source.role,
                source_ticks=info["source_ticks"], jpeg_frames=len(frames),
                missing_source=info["source_ticks"] - len(frames),
                jpeg_bytes=sum(f["jpeg_bytes"] for f in frames),
                analysis_ticks=info["analysis_ticks"], missing_analysis=info["analysis_ticks"] - len(analyzed),
                no_face=len(analyzed) - result["with_face"], processing_ns=sum(f["processing_ns"] for f in frames),
                **result)


def counts(rows):
    fields = ("source_ticks", "jpeg_frames", "missing_source", "jpeg_bytes", "analysis_ticks",
              "missing_analysis", "samples", "no_face", "with_face", "multiple", "processing_ns")
    return dict(clips=len(rows), correct=sum(r["actual"] == r["predicted"] for r in rows),
                unanswered=sum(not r["predicted"] for r in rows), ties=sum(r["tie"] for r in rows),
                **{key: sum(r[key] for r in rows) for key in fields})


def summarize(out, rows, widths):
    """Выгрузить входные таблицы backend.quality и парные результаты на одних и тех же людях."""
    paired_stream.table(out / "clips.csv", rows)
    reference = ["id,participant,expression"]
    predictions = {name: ["id,expression"] for name in PROFILES}
    for row in rows:
        if row["profile"] == "base":
            reference.append(f"{row['clip']},{row['actor']},{row['actual']}")
        predictions[row["profile"]].append(f"{row['clip']},{row['predicted']}")
    truth = "\n".join(reference).encode()
    (out / "roles.csv").write_bytes(truth)
    ids = quality.read_rows(truth, True).keys()
    guesses = {name: "\n".join(lines).encode() for name, lines in predictions.items()}
    report, grid = {}, []
    for name, config in PROFILES.items():
        data = guesses[name]
        if quality.read_rows(data, False).keys() != ids:
            raise ValueError("Состав клипов различается между режимами")
        (out / f"{name}.csv").write_bytes(data)
        base = guesses["base"] if name != "base" else None
        result = quality.evaluate(truth, data, SEED, REPEATS, baseline=base)
        if name == "weaker":
            combined = guesses["combined"]
            paired = quality.evaluate(truth, data, SEED, REPEATS, baseline=combined)
            result["versus_combined"] = paired_stream.paired_results(truth, data, combined, paired)
        subset = [r for r in rows if r["profile"] == name]
        totals = counts(subset)
        totals["jpeg_mbps"] = totals["jpeg_bytes"] * 8e-6 * SOURCE_FPS / totals["source_ticks"]
        pixels = widths[name]
        totals.update(width_samples=len(pixels), width_missing=totals["analysis_ticks"] - len(pixels),
                      width_min_px=min(pixels, default=None), width_median_px=median(pixels) if pixels else None,
                      width_max_px=max(pixels, default=None))
        actors = sorted({r["actor"] for r in subset})
        result["by_actor"] = {actor: counts([r for r in subset if r["actor"] == actor]) for actor in actors}
        result["totals"] = totals
        report[name] = result
        metrics = result["expressions"]
        delta = metrics.get("candidate_minus_baseline", {})
        d_acc = delta.get("accuracy_ci95", [None, None])
        d_f1 = delta.get("macro_f1_ci95", [None, None])
        grid.append(dict(profile=name, **config, **totals, accuracy=metrics["accuracy"],
                         accuracy_low=metrics["accuracy_ci95"][0], accuracy_high=metrics["accuracy_ci95"][1],
                         macro_f1=metrics["macro_f1_supported"], macro_low=metrics["macro_f1_ci95"][0],
                         macro_high=metrics["macro_f1_ci95"][1], delta_accuracy=delta.get("accuracy"),
                         delta_accuracy_low=d_acc[0], delta_accuracy_high=d_acc[1],
                         delta_macro_f1=delta.get("macro_f1"), delta_macro_low=d_f1[0], delta_macro_high=d_f1[1]))
    paired_stream.table(out / "grid.csv", grid)
    return report


def snapshot(models):
    profile = models.profile
    providers = models.classifier.get_providers()
    env = {key: os.getenv(key) for key in ENV}
    if (profile != runtime.expected_profile(MODEL, "cpu") or providers != ["OpenVINO-CPU"]
            or env != ENV or cv2.getNumThreads() != 2):
        raise ValueError("Профиль обработки не соответствует настройкам OpenVINO для сравнения JPEG")
    files = [Path(module.__file__) for module in (paired_stream, ravdess)] + [Path(__file__)]
    files += [p for p in Path("backend").glob("*.py") if not p.name.startswith("test_")]
    files += [weights.DIRECTORY / name for name in profile["sha256"]]
    hashes = {p.name: ravdess.digest(p) for p in files}
    if any(hashes[name] != value for name, value in profile["sha256"].items()):
        raise ValueError("Весовые файлы не соответствуют профилю загруженной модели")
    return dict(selection=dict(model=MODEL, device="cpu"), profile=profile, providers=providers,
                env=env, opencv_threads=cv2.getNumThreads(), sha256=hashes,
                python=platform.python_version(), opencv=cv2.__version__,
                versions={p: version(p) for p in ("av", "numpy", "openvino", "psutil", "opencv-python-headless")})


def save(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)


def run(args):
    started = perf_counter()
    start_utc = datetime.now(timezone.utc).isoformat()
    if args.out.exists():
        raise FileExistsError("Укажите новый каталог для результатов")
    if ACTORS != ravdess.SPLITS["validation"] or len(ravdess.LABELS) != 7:
        raise ValueError("Изменились условия разбиения или набор ролей")
    os.environ.update(ENV)
    cv2.setNumThreads(args.threads)
    for name, checksum in runtime.expected_profile(args.model, "cpu")["sha256"].items():
        if not weights.matches(weights.DIRECTORY / name, checksum):
            raise ValueError(f"Отсутствуют локальные веса или не совпадает SHA-256 файла {name}")
    models = runtime.Runtime().get(args.model, "cpu")
    models.include_scores = True
    before = snapshot(models)
    clips = list(paired_stream.select(args.data, ACTORS))
    expected = {(actor, role) for actor in ACTORS for role in ravdess.LABELS.values()}
    if len(clips) != 42 or {(c.actor, c.role) for c in clips} != expected:
        raise ValueError("Ожидалось 42 клипа по семи ролям участников 13–18")
    args.out.mkdir(parents=True)
    save(args.out / "config.json", dict(start_utc=start_utc, **before, seed=SEED, repeats=REPEATS,
         unit=paired_stream.UNIT, split="validation", actors=ACTORS, profiles=PROFILES,
         source_fps=SOURCE_FPS, analysis_fps=ANALYSIS_FPS, md5={a: ravdess.MD5[a] for a in ACTORS},
         clips={c.name: dict(actor=c.actor, role=c.role, sha256=c.sha256) for c in clips}))
    rows, sources = [], {}
    widths = {name: [] for name in PROFILES}
    with (args.out / "frames.jsonl").open("xb") as raw:
        for i, source in enumerate(clips, 1):
            info = {}
            events = measure(source.read(), info, models)
            sources[source.name] = info
            for name, frames in events.items():
                rows.append(score(source, info, name, frames))
                widths[name].extend(f["width_from_base_px"] for f in frames if f.get("width_from_base_px") is not None)
                raw.write(paired_stream.jsonl([dict(profile=name, actor=source.actor, clip=source.name, frames=frames)]))
            raw.flush()
            print(i, "/", len(clips), source.name, round(perf_counter() - started, 2), flush=True)
    results = summarize(args.out, rows, widths)
    if snapshot(models) != before:
        raise ValueError("Изменились исходники, параметры или веса во время прогона")
    hashes = {p.name: ravdess.digest(p) for p in sorted(args.out.iterdir()) if p.is_file()}
    memory = psutil.Process().memory_info()
    save(args.out / "summary.json", dict(start_utc=start_utc, end_utc=datetime.now(timezone.utc).isoformat(),
         seconds=perf_counter() - started, peak_bytes=getattr(memory, "peak_wset", None), rss_bytes=memory.rss,
         unchanged=True, sha256=hashes, sources=sources, results=results))


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=Path(".local-data"))
    parser.add_argument("--model", default=MODEL, choices=[MODEL])
    parser.add_argument("--threads", type=int, default=2, choices=[2])
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(arguments())
