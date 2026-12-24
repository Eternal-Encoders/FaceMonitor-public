"""Проверка устойчивости YuNet на одной размеченной цели faceocc2 и её копиях."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import av
import cv2
import numpy as np

from backend import matching, video, weights
from .inputs import INPUTS
from .ravdess import digest
from .track_eval import read_gt


PROFILES = {
    "base": {}, "upscale": {"width": 640}, "half": {"width": 160}, "small": {"width": 120},
    "tiny": {"width": 96}, "low": {"width": 80}, "jpeg60": {"quality": 60},
    "jpeg30": {"quality": 30}, "source5": {"source": 5}, "source25": {"source": 25},
    "analysis1": {"fps": 1}, "analysis10": {"fps": 10}, "dark": {"gain": 0.4},
    "bright": {"gain": 1.6}, "roll": {"angle": 15}, "cover": {"cover": 0.25},
    "copies": {"copies": 2}, "blank": {"empty": True},
    "combined": {"width": 160, "source": 5, "quality": 60, "gain": 0.7},
    "weaker": {"width": 120, "source": 5, "quality": 60, "gain": 0.7},
}
BASE = dict(width=320, quality=85, source=10, fps=5, gain=1.0, angle=0, cover=0, copies=1, empty=False)


def transform(pixels, box, config):
    x, y, r, b = box
    image = cv2.convertScaleAbs(pixels, alpha=config["gain"])
    if config["cover"]:
        image[y:y + round((b - y) * config["cover"]), x:r] = 96
    if config["angle"]:
        matrix = cv2.getRotationMatrix2D(((x + r) / 2, (y + b) / 2), config["angle"], 1)
        image = cv2.warpAffine(image, matrix, (320, 240), borderMode=cv2.BORDER_REPLICATE)
        corners = np.array([[x, y, 1], [x, b, 1], [r, y, 1], [r, b, 1]]) @ matrix.T
        x, y = corners.min(axis=0)
        r, b = corners.max(axis=0)
    width, copies = config["width"], config["copies"]
    small = cv2.resize(image, (width, width * 3 // 4), interpolation=cv2.INTER_AREA)
    if config["empty"]:
        return np.full_like(small, 96), []
    boxes = [[(i + x / 320) / copies, y / 240, (r - x) / (320 * copies), (b - y) / 240] for i in range(copies)]
    return np.tile(small, (1, copies, 1)), boxes


def lines(rows):
    return "".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in rows).encode()


def measure(images, targets, detector, config, folder):
    start = perf_counter()
    folder.mkdir()
    events, truth, widths, total = [], [], [], 0
    source, fps = config["source"], config["fps"]
    tracker = video.Tracker(fps)
    for tick in range(32 * source + 1):
        # При 10 Гц часть кадров источника 25 Гц приходится на полутакт.
        index = round(tick * 25 / source)
        pixels, boxes = transform(images[index], targets[index], config)
        ok, jpeg = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, config["quality"]])
        if not ok:
            raise ValueError("Ошибка JPEG")
        total += len(jpeg)
        t = tick / source
        h, w = pixels.shape[:2]
        if tick % source == 0:
            truth.append(dict(time=t, faces=[dict(box=box, id=f"{tick}-{j}", participant=f"copy{j}")
                                             for j, box in enumerate(boxes)]))
            widths.extend(box[2] * w for box in boxes)
        if tick % (source // fps):
            continue
        tracks = tracker.update(detector.boxes(cv2.imdecode(jpeg, cv2.IMREAD_COLOR)), t)
        faces = []
        for track in tracks:
            x, y, r, b = track.box
            faces.append(dict(trackId=track.id, box=[x / w, y / h, (r - x) / w, (b - y) / h]))
        events.append(dict(time=t, source_frame=index + 1, bytes=len(jpeg), faces=faces))
    reference, predictions = lines(truth), lines(events)
    (folder / "targets.jsonl").write_bytes(reference)
    (folder / "events.jsonl").write_bytes(predictions)
    result = matching.match(reference, predictions, geometry_only=True)
    (folder / "matches.json").write_text(json.dumps(result, indent=2))
    n, d = result["N"], result["D"]
    return dict(**config, pixels_min=min(widths, default=None), pixels_max=max(widths, default=None),
                source_frames=tick + 1, bytes=total, jpeg_mbps=8e-6 * total * source / (tick + 1),
                N=n, D=d, coverage=d / n if n else None, extra=result["extra"],
                extra_per_minute=result["extra_per_minute_at_1hz"], C=None, accuracy=None,
                seconds=perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    clip, gt = (Path(".local-data") / p for p in ("faceocc2.webm", "gt.txt"))
    if any(digest(path) != INPUTS[path.name][1] for path in (clip, gt)):
        raise ValueError("Не совпали контрольные суммы входных данных faceocc2")
    images = []
    with av.open(str(clip)) as source:
        for index, frame in enumerate(source.decode(video=0)):
            if abs(frame.time - index / 25) > 0.001:
                raise ValueError("Нарушена шкала времени")
            images.append(frame.to_ndarray(format="bgr24"))
    targets = read_gt(gt)
    if len(images) != len(targets):
        raise ValueError("Число рамок и кадров различается")
    detector = video.Models()
    args.out.mkdir(parents=True)
    with (args.out / "grid.csv").open("x", encoding="utf-8", newline="") as file:
        writer = None
        for name, changes in PROFILES.items():
            row = dict(profile=name, **measure(images, targets, detector, BASE | changes, args.out / name))
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            print(name, row["D"], row["N"], flush=True)
    paths = [clip, gt, weights.ensure_weight(weights.YUNET), Path(__file__), Path(video.__file__),
             Path(matching.__file__)]
    (args.out / "sha256.json").write_text(json.dumps({p.name: digest(p) for p in paths}, indent=2))


if __name__ == "__main__":
    main()
