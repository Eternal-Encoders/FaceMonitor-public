"""Compare FaceMonitor track retention on OpenCV's single-target faceocc2 sequence.

Run from the root with python -m tools.track_eval. Input GT rows start at frame 1.
"""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import av
import cv2

from backend.video import Models, Tracker, overlap
from backend.weights import DIRECTORY, YUNET


SOURCE_FPS = 25
FRAME_COUNT = 812
MATCH_IOU = 0.5
DEFAULT_OUTPUT = Path(".local-data/track-eval")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_gt(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = [tuple(map(int, row)) for row in csv.reader(file)]
    if len(rows) != FRAME_COUNT or any(w <= 0 or h <= 0 for x, y, w, h in rows):
        raise ValueError("Expected 812 valid (x,y,w,h) target boxes")
    return [(x, y, x + w, y + h) for x, y, w, h in rows]


def detect(path, truth, model=None):
    if model is None:
        model = Models()
    samples = []
    with av.open(str(path)) as clip:
        stream = clip.streams.video[0]
        if stream.average_rate != SOURCE_FPS:
            raise ValueError("Expected 25 fps")
        count = 0
        for index, frame in enumerate(clip.decode(stream)):
            if not index:
                origin = frame.time
            time = frame.time - origin
            if abs(time - index / SOURCE_FPS) > 0.001:
                raise ValueError(f"Unexpected time at frame {index + 1}")
            count += 1
            if index % (SOURCE_FPS // 5):
                continue
            target = truth[index]
            boxes = model.boxes(frame.to_ndarray(format="bgr24"))
            ious = [overlap(box, target) for box in boxes]
            best = max(ious, default=0.0)
            samples.append((index, time, target, boxes, best,
                            ious.index(best) if best >= MATCH_IOU else None))
        if count != len(truth):
            raise ValueError(f"Decoded {count} frames for {len(truth)} targets")
    return samples


def summarize(ids):
    hits = [value for value in ids if value is not None]
    adjacent = [(a, b) for a, b in zip(ids, ids[1:]) if a is not None and b is not None]
    segments = len(hits) - len(adjacent)
    return {
        "samples": len(ids), "matches": len(hits), "coverage": len(hits) / len(ids),
        "distinct_matched_ids": len(set(hits)),
        "adjacent_matched_pairs": len(adjacent),
        "adjacent_id_changes": sum(a != b for a, b in adjacent),
        "id_changes_including_gaps": sum(a != b for a, b in zip(hits, hits[1:])),
        "matched_segments": segments,
        "fragmentations": max(0, segments - 1),
    }


def compare(samples, fps, writer):
    trackers = {"old": Tracker(fps), "current": Tracker(fps)}
    trackers["old"].timeout = 0.8
    ids = {key: [] for key in trackers}
    for index, time, target, boxes, best, match in samples:
        if index % (SOURCE_FPS // fps):
            continue
        for key, tracker in trackers.items():
            tracks = tracker.update(boxes, time)
            ids[key].append(tracks[match].id if match is not None else None)
        writer.writerow([fps, index + 1, time, json.dumps(target), json.dumps(boxes),
                         best, match, ids["old"][-1], ids["current"][-1]])
    return {name: {"timeout_s": tracker.timeout, **summarize(ids[name])}
            for name, tracker in trackers.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".local-data"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    video, gt = args.data / "faceocc2.webm", args.data / "gt.txt"
    samples = detect(video, read_gt(gt))
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "sha256": {path.name: sha256(path) for path in
                   (video, gt, DIRECTORY / YUNET, Path("backend/video.py"), Path(__file__))},
        "python": platform.python_version(), "opencv": cv2.__version__, "pyav": av.__version__,
        "frames": FRAME_COUNT, "source_fps": SOURCE_FPS, "target_count": 1,
        "detector": "YuNet CPU, score >= 0.75", "match_iou_min": MATCH_IOU,
        "sampling": "Frame 1 and every 25th or 5th frame thereafter. Shared detections.",
        "fragmentations": "Number of recoveries after at least one unmatched sample.",
        "adjacent_id_changes": "Changed IDs between consecutive sampled frames with two matches.",
        "id_changes_including_gaps": "Changed IDs in matched samples after dropping misses.",
    }
    with (args.output / "frames.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["fps", "frame_1based", "seconds", "target_xyxy", "detections_xyxy",
                         "best_iou", "match_index_0based", "old_id", "current_id"])
        report["by_fps"] = {fps: compare(samples, fps, writer) for fps in (1, 5)}
    with (args.output / "result.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(json.dumps(report["by_fps"], indent=2))


if __name__ == "__main__":
    main()
