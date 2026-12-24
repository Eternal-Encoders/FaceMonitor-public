"""Сравнить пороги YuNet на кадрах faceocc2 при 5 FPS. Сначала выполните python -m tools.track_eval."""

import argparse
import csv
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import av
import cv2
import numpy as np
import onnxruntime as ort

from backend import video
from backend.weights import DIRECTORY, EXPRESSIONS, MODELS, YUNET
from tools import track_eval


THRESHOLDS = (0.50, 0.60, 0.70, 0.75, 0.80, 0.90)
BASELINE = 0.75
STEP = 5


def measure(model, clip, truth, threshold):
    model.score_threshold = threshold
    samples = track_eval.detect(clip, truth, model=model)
    if [row[0] for row in samples] != list(range(0, track_eval.FRAME_COUNT, STEP)):
        raise ValueError("Набор контрольных кадров не соответствует частоте 5 FPS.")

    frames = []
    for index, seconds, target, boxes, best, match in samples:
        frames.append(dict(frame_1based=index + 1, seconds=seconds, target_xyxy=list(target),
                           detections_xyxy=[list(box) for box in boxes], box_count=len(boxes),
                           best_iou=best, match_index_0based=match))
    n = len(frames)
    d = sum(row["match_index_0based"] is not None for row in frames)
    empty = sum(row["box_count"] == 0 for row in frames)
    return dict(score_threshold=threshold, N=n, D=d, coverage=d / n, missed=n - d,
                no_boxes=empty, below_iou=n - d - empty,
                extra_boxes=sum(row["box_count"] for row in frames) - d, frames=frames)


def compare_baseline(baseline, previous):
    expected = previous["by_fps"]["5"]["current"]
    with (track_eval.DEFAULT_OUTPUT / "frames.csv").open(newline="", encoding="utf-8-sig") as source:
        rows = [row for row in csv.DictReader(source) if row["fps"] == "5"]
    differences = []
    for row, current in zip(rows, baseline["frames"], strict=True):
        index = row["match_index_0based"]
        if (int(row["frame_1based"]) != current["frame_1based"]
                or float(row["seconds"]) != current["seconds"]
                or json.loads(row["target_xyxy"]) != current["target_xyxy"]
                or json.loads(row["detections_xyxy"]) != current["detections_xyxy"]
                or float(row["best_iou"]) != current["best_iou"]
                or (int(index) if index else None) != current["match_index_0based"]):
            differences.append(current["frame_1based"])
    same = (baseline["N"] == expected["samples"] and baseline["D"] == expected["matches"]
            and baseline["coverage"] == expected["coverage"])
    return dict(score_threshold=BASELINE, expected_N=expected["samples"], expected_D=expected["matches"],
                summary_equal=same, differing_frames=differences, reproduced=same and not differences)


def run(data, output):
    if output.exists():
        raise FileExistsError(f"Укажите новый каталог для результатов. Уже существует {output}")
    clip, gt = data / "faceocc2.webm", data / "gt.txt"
    reference = track_eval.DEFAULT_OUTPUT
    previous = json.loads((reference / "result.json").read_text(encoding="utf-8"))
    paths = [clip, gt, DIRECTORY / YUNET, DIRECTORY / EXPRESSIONS, Path(video.__file__),
             Path(track_eval.__file__), Path(__file__), reference / "frames.csv", reference / "result.json"]
    hashes = {p.name: track_eval.sha256(p) for p in paths}
    for name in (clip.name, gt.name, YUNET):
        if hashes[name] != previous["sha256"][name]:
            raise ValueError(f"Контрольная сумма {name} отличается от сохранённой в tools.track_eval.")
    for name in (YUNET, EXPRESSIONS):
        if hashes[name] != MODELS[name][1]:
            raise ValueError(f"Проверьте локальный файл весов {name}.")

    report = dict(started_utc=datetime.now(timezone.utc).isoformat(), sha256=hashes,
                  versions=dict(python=platform.python_version(), system=platform.platform(),
                                opencv=cv2.__version__, pyav=av.__version__, numpy=np.__version__, ort=ort.__version__),
                  detector="YuNet CPU", opencv_threads=cv2.getNumThreads(), source=clip.name,
                  target_count=1, source_fps=track_eval.SOURCE_FPS, source_frames=track_eval.FRAME_COUNT,
                  first_frame_1based=1, step_frames=STEP, sample_fps=track_eval.SOURCE_FPS / STEP,
                  match_iou_min=track_eval.MATCH_IOU,
                  scope="D/N измеряет покрытие одной размеченной цели. Выражения лиц не оценивались.",
                  extra_boxes_definition="Рамки без пары с размеченной целью. Другие лица не размечены.")
    truth = track_eval.read_gt(gt)
    # У этого процесса свой экземпляр YuNet. Классификатор только инициализируется в Models.
    model = video.Models()
    series = {}
    for threshold in THRESHOLDS:
        result = measure(model, clip, truth, threshold)
        series[f"{threshold:.2f}"] = result
        print(f"Порог {threshold:.2f} — совпадений {result['D']} из {result['N']}, "
              f"дополнительных рамок {result['extra_boxes']}", flush=True)
    report["thresholds"] = series
    report["baseline_e15"] = compare_baseline(series[f"{BASELINE:.2f}"], previous)
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    output.mkdir(parents=True)
    with (output / "result.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
    return report["baseline_e15"]["reproduced"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".local-data"), help="Каталог с faceocc2.webm и gt.txt")
    parser.add_argument("--output", type=Path, required=True, help="Новый каталог для result.json")
    args = parser.parse_args()
    try:
        if not run(args.data, args.output):
            parser.error("Базовый результат отличается от результата tools.track_eval. Подробности сохранены в result.json.")
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))
