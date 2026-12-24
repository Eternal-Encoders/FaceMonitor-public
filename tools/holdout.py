"""Фиксация вариантов и однократное сравнение на отложенных участниках RAVDESS."""
import argparse
import csv
import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from zipfile import ZipFile

import cv2

from backend import runtime, video, weights
from . import ravdess, vision_pilot


def snapshot(models, actors, evidence, threads, split="test"):
    paths = [p for p in Path("backend").glob("*.py") if not p.name.startswith("test_")]
    paths.extend([Path(__file__), Path(ravdess.__file__), Path(vision_pilot.__file__), *evidence])
    paths.extend(weights.ensure_weight(w) for w in {weights.YUNET, weights.EXPRESSIONS,
                                                   *(runtime.detector_weight(m) for m in models),
                                                   *(runtime.CATALOG[m] for m in models)})
    if not actors or not set(actors) <= set(ravdess.SPLITS[split]) or len(set(actors)) != len(actors):
        raise ValueError("Ожидались уникальные участники одной части")
    return dict(models=models, actors=actors, split=split, opencv_threads=threads,
                md5={a: ravdess.MD5[a] for a in actors},
                profiles={m: runtime.expected_profile(m, "cpu") for m in sorted({"afew", *models})},
                baseline="afew CPUExecutionProvider", seed=42, repeats=2000, fps=5,
                sha256={p.resolve().relative_to(Path.cwd().resolve()).as_posix(): ravdess.digest(p)
                        for p in sorted(paths)}, python=platform.python_version(),
                versions={p: version(p) for p in ("av", "opencv-python-headless", "openvino",
                                                   "onnxruntime-directml", "numpy")},
                env={key: os.getenv(key) for key in ("FM_OPENVINO", "FM_CPU_SLOTS", "FM_ORT_THREADS",
                                                      "FM_DETECTORS", "FM_PROFILE", "FM_DML_BATCH")})


def freeze(args, split="test"):
    if len(set(args.models)) != len(args.models):
        raise ValueError("Повтор модели")
    if not 1 <= args.threads <= 64:
        raise ValueError("Число потоков OpenCV должно быть от 1 до 64.")
    lock = snapshot(args.models, args.actors, args.evidence, args.threads, split)
    lock.update(utc=datetime.now(timezone.utc).isoformat(), evidence=[p.as_posix() for p in args.evidence])
    with args.lock.open("x", encoding="utf-8") as file:
        json.dump(lock, file, indent=2)


def validate(args):
    args.actors = list(ravdess.SPLITS["validation"])
    freeze(args, "validation")
    evaluate(args, "validation")


def mark_opening(lock, out, digest):
    """Метка сохраняется и при аварии после первого обращения к тестовым клипам."""
    record = dict(sha256_lock=digest, utc=datetime.now(timezone.utc).isoformat(),
                  output=out.name)
    with (lock.parent / "test-opened.json").open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)


def evaluate(args, split="test"):
    start = perf_counter()
    original = args.lock.read_bytes()
    digest = hashlib.sha256(original).hexdigest()
    lock = json.loads(original)
    evidence = list(map(Path, lock.pop("evidence")))
    lock.pop("utc")
    models, actors = lock["models"], lock["actors"]
    cv2.setNumThreads(lock["opencv_threads"])
    if snapshot(models, actors, evidence, cv2.getNumThreads(), split) != lock:
        raise ValueError("Версия изменилась после фиксации")
    with patch.dict(os.environ, FM_OPENVINO="0"):
        sessions = {"control": runtime.Runtime().get("afew", "cpu")}
    service = runtime.Runtime()
    sessions.update({name: service.get(name, "cpu") for name in models})
    for session in sessions.values():
        session.include_scores = True
    providers = {name: m.classifier.get_providers() for name, m in sessions.items()}
    profiles = {name: m.profile for name, m in sessions.items()}
    for name, profile in profiles.items():
        if profile != lock["profiles"]["afew" if name == "control" else name]:
            raise ValueError("Загруженные веса или параметры отличаются от зафиксированных.")
    if providers["control"][0] != "CPUExecutionProvider" or any(providers[m][0] != "OpenVINO-CPU" for m in models):
        raise ValueError("Провайдер отличается от протокола")
    if args.lock.read_bytes() != original:
        raise ValueError("До начала испытания изменился файл фиксации.")
    args.out.mkdir(parents=True)
    if split == "test":
        mark_opening(args.lock, args.out, digest)
    results = {name: [] for name in sessions}
    elapsed = dict.fromkeys(sessions, 0.0)
    with (args.out / "predictions.csv").open("x", newline="", encoding="utf-8") as file, (
            args.out / "frames.jsonl").open("x", encoding="utf-8") as raw:
        writer = None
        for actor in actors:
            path = args.data / f"actor{actor}.zip"
            clips = ravdess.verify_archive(path, actor)
            with ZipFile(path) as archive:
                for clip, member in clips:
                    content = archive.read(member)
                    for name, session in sessions.items():
                        before = perf_counter()
                        frames = list(video.analyze_video(BytesIO(content), session, 5))
                        elapsed[name] += perf_counter() - before
                        row = dict(model=name, actor=actor, clip=clip, actual=ravdess.LABELS[clip.split("-")[2]],
                                   **ravdess.score_clip(frames))
                        if writer is None:
                            writer = csv.DictWriter(file, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        results[name].append(row)
                        print(json.dumps(dict(model=name, clip=clip, frames=frames), separators=(",", ":"),
                                         allow_nan=False), file=raw)
                raw.flush()
                file.flush()
                print(actor, len(results["control"]), round(perf_counter() - start, 2), flush=True)
    if args.lock.read_bytes() != original:
        raise ValueError("Во время испытания изменился файл фиксации.")
    if snapshot(models, actors, evidence, cv2.getNumThreads(), split) != lock:
        raise ValueError("Во время испытания изменились файлы или настройки")
    result = dict(sha256_lock=digest, providers=providers, profiles=profiles, seconds=elapsed,
                  results=vision_pilot.summarize(results, actors), total_seconds=perf_counter() - start)
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("lock", type=Path)
    common.add_argument("--models", nargs="+", required=True, choices=runtime.CATALOG)
    common.add_argument("--threads", type=int, default=2)
    common.add_argument("--evidence", required=True, nargs="+", type=Path)
    save = commands.add_parser("freeze", parents=[common])
    save.add_argument("--actors", nargs="+", default=list(ravdess.SPLITS["test"]))
    save.set_defaults(action=freeze)
    check = commands.add_parser("validate", parents=[common])
    check.add_argument("out", type=Path)
    check.add_argument("--data", type=Path, default=Path(".local-data"))
    check.set_defaults(action=validate)
    run = commands.add_parser("evaluate")
    run.add_argument("lock", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("--data", type=Path, default=Path(".local-data"))
    run.set_defaults(action=evaluate)
    command = parser.parse_args()
    command.action(command)
