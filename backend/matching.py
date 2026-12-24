"""Pair annotated faces and analysis events at 1 Hz, then export backend.quality inputs.

Input JSONL rows have time (seconds), optional session and faces. Each face has
box [x, y, width, height] in normalized coordinates and expression. Reference
faces also have unique id and participant strings. Include empty control frames.
Split clock resets into separate sessions and synchronize times before matching.
"""
import argparse
import csv
import hashlib
import json
import math
from bisect import bisect_left
from pathlib import Path

from .assignment import assignment
from .quality import ABSTAIN
from .video import CLASSES, overlap


NS_PER_SECOND = 1_000_000_000
TIME_LIMIT_NS = NS_PER_SECOND // 2
MIN_IOU = 0.5
IOU_TOLERANCE = 1e-12


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def read_frames(data, reference, *, geometry_only=False):
    sessions = {}
    ids = set()
    for line in data.decode("utf-8-sig").splitlines():
        event = json.loads(line)
        kind = event.get("type", "frame")
        if not reference:
            if kind in ("done", "skipped_frame", "reconnecting"):
                continue
            if kind == "live_frame" and event.get("analyzed") is False:
                continue
            if kind not in ("frame", "live_frame") or (kind == "live_frame" and event.get("analyzed") is not True):
                raise ValueError("Invalid or failed analysis event")
        name, t = event.get("session", "default"), event["time"]
        if not isinstance(name, str) or not name.strip() or not number(t) or t < 0:
            raise ValueError("Expected a session and a finite nonnegative timestamp")
        frames = sessions.setdefault(name, {})
        if frames:
            step = t - next(reversed(frames))
            if step <= 0 or (reference and not math.isclose(step, 1, abs_tol=1e-8)):
                raise ValueError("Times must increase within each session, at 1 Hz for annotations")
        if not isinstance(event["faces"], list):
            raise ValueError("Expected a list of faces")
        people = set()
        for face in event["faces"]:
            x, y, w, h = face["box"]
            if (not all(map(number, (x, y, w, h))) or min(x, y) < 0 or w * h <= 0 or min(w, h) <= 0
                    or max(x + w, y + h) > 1 + 1e-9
                    or (not geometry_only and face["expression"] not in CLASSES
                        and (reference or face["expression"] is not None))):
                raise ValueError("Недопустимая рамка или класс выражения лица.")
            face["corners"] = (x, y, x + w, y + h)
            if reference:
                key, person = face["id"], face["participant"]
                if (not all(isinstance(s, str) and s and s.strip() == s for s in (key, person))
                        or key in ids or person in people):
                    raise ValueError("Invalid or repeated observation or participant")
                ids.add(key)
                people.add(person)
        frames[t] = event["faces"]
    if reference and not sessions:
        raise ValueError("Empty annotation file")
    return sessions


def match(reference, events, *, geometry_only=False):
    truth = read_frames(reference, True, geometry_only=geometry_only)
    predictions = read_frames(events, False, geometry_only=geometry_only)
    if predictions.keys() - truth.keys():
        raise ValueError("Unannotated session")
    marks, observations = [], []
    extras = 0
    for session, ticks in truth.items():
        frames = predictions.get(session, {})
        times = list(frames)
        used = set()
        for tick, faces in ticks.items():
            idx = bisect_left(times, tick)
            # Округляем отметки до вычитания, чтобы равные интервалы давали одинаковое число наносекунд.
            tick_ns = round(tick * NS_PER_SECOND)
            candidates = [(abs(round(t * NS_PER_SECOND) - tick_ns), t)
                          for t in times[max(idx - 1, 0):idx + 1] if t not in used]
            # При равенстве расстояний берём ранний кадр и закрепляем его за первой отметкой.
            nearest = min(candidates, default=None)
            chosen = nearest[1] if nearest is not None and nearest[0] <= TIME_LIMIT_NS else None
            if chosen is not None:
                used.add(chosen)
            found = frames.get(chosen, [])
            scores = [[overlap(a["corners"], b["corners"]) for b in found] for a in faces]
            pairs = assignment([[w if w >= MIN_IOU - IOU_TOLERANCE else 0 for w in row] for row in scores])
            extra = len(found) - len(pairs)
            extras += extra
            marks.append(dict(session=session, time=tick, selected=chosen, extra=extra))
            for i, face in enumerate(faces):
                j = pairs.get(i)
                predicted = "" if j is None else found[j].get("expression") or ABSTAIN
                observations.append(dict(id=face["id"], participant=face["participant"], session=session,
                                         time=tick, actual=None if geometry_only else face["expression"], index=j,
                                         predicted=None if geometry_only else predicted,
                                         iou=scores[i][j] if j is not None else None))
    n = len(observations)
    d = sum(row["index"] is not None for row in observations)
    return dict(reference_sha256=hashlib.sha256(reference).hexdigest(),
                events_sha256=hashlib.sha256(events).hexdigest(), N=n, D=d, missed=n - d,
                missing_frames=sum(mark["selected"] is None for mark in marks),
                extra=extras, extra_per_minute_at_1hz=60 * extras / len(marks),
                marks=marks, observations=observations)


def group_codes(rows):
    """Связанные через общие сеансы люди перевыбираются целиком."""
    parent = {}
    first = {}

    def root(person):
        while parent[person] != person:
            parent[person] = parent[parent[person]]
            person = parent[person]
        return person

    for row in rows:
        person = row["participant"]
        parent.setdefault(person, person)
        other = first.setdefault(row["session"], person)
        a, b = root(person), root(other)
        parent[max(a, b)] = min(a, b)
    return {p: root(p) for p in parent}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", type=Path)
    parser.add_argument("events", type=Path)
    parser.add_argument("output", type=Path, help="Новый каталог для matches.json и трёх CSV")
    args = parser.parse_args()
    try:
        report = match(args.truth.read_bytes(), args.events.read_bytes())
        args.output.mkdir(parents=True)
        groups = group_codes(report["observations"])
        for name, keys in [("reference", ["id", "participant", "actual"]),
                           ("reference_by_group", ["id", "participant", "actual"]),
                           ("predictions", ["id", "predicted"])]:
            with (args.output / f"{name}.csv").open("x", encoding="utf-8", newline="") as out:
                writer = csv.writer(out)
                writer.writerow([*keys[:-1], "expression"])
                for row in report["observations"]:
                    if name == "reference_by_group":
                        row = {**row, "participant": groups[row["participant"]]}
                    writer.writerow([row[key] for key in keys])
        (args.output / "matches.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
