"""Локальная разметка лиц, сравнение до арбитража и подготовка эталона."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import av
import cv2
import numpy as np
from av.stream import Disposition

from backend import matching
from backend.assignment import assignment
from backend.video import CLASSES, overlap


CODE = r"[A-Z]{1,4}[0-9]{1,6}"
VERSION = 1


def check(condition, message):
    if not condition:
        raise ValueError(message)


def identifier(value):
    return isinstance(value, str) and re.fullmatch(CODE, value)


def encoded(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def fingerprint(data):
    return hashlib.sha256(encoded(data).encode()).hexdigest()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, allow_nan=False, indent=2)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def controls(frames):
    """Ближайший уникальный кадр к целой секунде вплоть до последнего PTS."""
    tick = 0
    before = None
    previous_ns = -1
    for seconds, frame in frames:
        ns = round(seconds * matching.NS_PER_SECOND)
        check(ns >= previous_ns, "Видеовремя пошло назад. Экспортируйте отдельные сеансы.")
        previous_ns = ns
        while ns >= tick * matching.NS_PER_SECOND:
            target = tick * matching.NS_PER_SECOND
            earlier = before is not None and target - before[0] <= ns - target
            selected, image = before if earlier else (ns, frame)
            check(abs(selected - target) <= matching.TIME_LIMIT_NS,
                  f"Нет исходного кадра в пределах ±0,5 с от {tick} с. Разделите запись.")
            yield tick, selected / matching.NS_PER_SECOND, image
            before = None
            tick += 1
            if not earlier:
                break
        else:
            before = (ns, frame)


def export(video, output, session, limit=None):
    check(identifier(session), "Ожидается обезличенный код сеанса, например S01")
    check(limit is None or limit > 0, "Количество отметок должно быть положительным")
    check(video.is_file(), "Нужен локальный MP4")
    output.mkdir(parents=True)
    marks = []
    with video.open("rb") as file, av.open(file, format="mov",
                                           options={"enable_drefs": "0", "protocol_whitelist": "pipe"}) as media:
        stream = next((s for s in media.streams.video if Disposition.attached_pic not in s.disposition), None)
        check(stream is not None, "В MP4 нет видеодорожки")
        origin = (media.start_time or 0) / av.time_base
        frames = ((max(0, f.time - origin), f) for f in media.decode(stream) if f.time is not None)
        for tick, pts, frame in controls(frames):
            image = frame.to_ndarray(format="bgr24")
            if frame.rotation:
                image = np.ascontiguousarray(np.rot90(image, round(frame.rotation / 90)))
            success, png = cv2.imencode(".png", image)
            check(success, f"Не удалось сохранить кадр {tick}")
            (output / f"{tick}.png").write_bytes(png.tobytes())
            marks.append(dict(time=tick, pts=pts, sha256=hashlib.sha256(png).hexdigest()))
            if len(marks) == limit:
                break
    check(marks, "Нет кадров с временными отметками")
    manifest = dict(version=VERSION, session=session, source_sha256=digest(video), marks=marks)
    save(output / "manifest.json", manifest)
    config = dict(bundle=fingerprint(manifest), session=session, code=CODE, pts=[m["pts"] for m in marks])
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    (output / "index.html").write_text(template.replace("__CONFIG__", encoded(config)), encoding="utf-8")
    return manifest


def open_bundle(path):
    manifest = load(path / "manifest.json")
    check(manifest["version"] == VERSION and identifier(manifest["session"]) and manifest["marks"],
          "Неизвестный формат или пустой набор")
    for tick, mark in enumerate(manifest["marks"]):
        check(mark["time"] == tick and abs(mark["pts"] - tick) <= .5 and
              digest(path / f"{tick}.png") == mark["sha256"], f"Изменена отметка {tick}")
    return manifest


def validate(manifest, labels, review=None):
    check(isinstance(labels, dict) and labels.keys() == {"author", "bundle", "review", "rows"},
          "Ожидается файл ответов разметчика")
    check(labels["bundle"] == fingerprint(manifest) and labels["review"] == review,
          "Другой набор кадров или этап разметки")
    check(identifier(labels["author"]), "Ожидается код разметчика, например R01")
    rows = labels["rows"]
    check(isinstance(rows, list) and len(rows) == len(manifest["marks"]), "Неполная шкала отметок")
    for tick, row in enumerate(rows):
        check(isinstance(row, dict) and row.keys() == {"time", "faces"} and
              type(row["time"]) is int and row["time"] == tick and isinstance(row["faces"], list),
              f"Отметка {tick} с пропущена или не подтверждена")
        people = set()
        for face in row["faces"]:
            check(isinstance(face, dict) and face.keys() == {"participant", "visibility", "expression", "box"},
                  f"Неверные поля лица на {tick} с")
            code = face["participant"]
            check(identifier(code) and code not in people, f"Неверный или повторный код лица на {tick} с")
            people.add(code)
            x, y, w, h = face["box"]
            check(isinstance(face["box"], list) and all(map(matching.number, (x, y, w, h))) and
                  min(x, y) >= 0 and w * h > 0 and x + w > x and y + h > y and max(x + w, y + h) <= 1 + 1e-9,
                  f"Неверная рамка на {tick} с")
            visibility, label = face["visibility"], face["expression"]
            check((visibility == "hidden" and label is None) or
                  (visibility in ("visible", "partial") and label in (*CLASSES, "ambiguous")),
                  f"Неверная видимость или класс на {tick} с")


def corners(face):
    x, y, w, h = face["box"]
    return x, y, x + w, y + h


def agreement(manifest, left, right):
    for labels in (left, right):
        validate(manifest, labels)
    check(left["author"] != right["author"], "Нужны разные коды независимых разметчиков")
    disputes = []
    n_left = n_right = pairs = visible_equal = disputes_count = 0
    iou_sum = 0.
    classes = Counter()
    for tick, (a, b) in enumerate(zip(left["rows"], right["rows"], strict=True)):
        first, second = a["faces"], b["faces"]
        n_left += len(first)
        n_right += len(second)
        scores = [[overlap(corners(x), corners(y)) for y in second] for x in first]
        mapping = assignment([[w if w >= matching.MIN_IOU - matching.IOU_TOLERANCE else 0
                               for w in row] for row in scores])
        pairs += len(mapping)
        disputed = len(first) + len(second) - 2 * len(mapping)
        for i, j in mapping.items():
            x, y = first[i], second[j]
            iou_sum += scores[i][j]
            visible_equal += x["visibility"] == y["visibility"]
            if x["expression"] in CLASSES and y["expression"] in CLASSES:
                classes[x["expression"], y["expression"]] += 1
            disputed += any(x[field] != y[field] for field in ("expression", "visibility", "participant"))
        disputes_count += disputed
        if disputed:
            disputes.append(tick)
    total = classes.total()
    matched = sum(classes[label, label] for label in CLASSES)
    expected = sum(sum(classes[a, b] for a in CLASSES) * sum(classes[b, c] for c in CLASSES) for b in CLASSES)
    union = n_left + n_right - pairs
    stats = dict(left=n_left, right=n_right, pairs=pairs, mean_iou=iou_sum / pairs if pairs else None,
                 box_f1=2 * pairs / (n_left + n_right) if union else None,
                 visibility_equal=visible_equal, visibility_agreement=visible_equal / pairs if pairs else None,
                 comparable=total, equal_classes=matched, class_agreement=matched / total if total else None,
                 kappa=(matched * total - expected) / (total * total - expected) if total * total > expected else None,
                 union=union, disputed=disputes_count, disputed_fraction=disputes_count / union if union else None)
    return dict(bundle=fingerprint(manifest), review=fingerprint([left, right]), left=left, right=right,
                stats=stats, disputes=disputes)


def adjudicate(manifest, comparison, final, output):
    check(comparison == agreement(manifest, comparison["left"], comparison["right"]),
          "Изменились исходные ответы или сравнение")
    validate(manifest, final, comparison["review"])
    session = manifest["session"]
    rows, excluded = [], []
    for row in final["rows"]:
        faces = []
        for face in row["faces"]:
            participant = face["participant"]
            if face["expression"] not in CLASSES:
                excluded.append(dict(time=row["time"], participant=participant,
                                     reason=face["expression"] or "hidden"))
                continue
            faces.append(dict(id=f"{session}-{row['time']}-{participant}", participant=participant,
                              expression=face["expression"], box=face["box"], visibility=face["visibility"]))
        rows.append(dict(session=session, time=row["time"], faces=faces))
    data = "".join(encoded(row) + "\n" for row in rows).encode()
    matching.read_frames(data, reference=True)
    output.mkdir(parents=True)
    (output / "truth.jsonl").write_bytes(data)
    save(output / "audit.json", dict(session=session, bundle=final["bundle"], review=comparison["review"],
                                    reviewers=[comparison[key]["author"] for key in ("left", "right")],
                                    arbiter=final["author"], N=sum(len(r["faces"]) for r in rows),
                                    empty_marks=sum(not r["faces"] for r in final["rows"]),
                                    decision=fingerprint(final), stats=comparison["stats"], excluded=excluded,
                                    truth_sha256=hashlib.sha256(data).hexdigest()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("export", help="Подготовить кадры и автономную страницу")
    prepare.add_argument("video", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--session", required=True)
    prepare.add_argument("--limit", type=int, help="Ограничить число отметок для пробного запуска")
    for action, paths in {"check": ("answers",), "compare": ("left", "right", "output"),
                          "import": ("comparison", "final", "output")}.items():
        command = commands.add_parser(action)
        command.add_argument("bundle", type=Path)
        for path in paths:
            command.add_argument(path, type=Path)
    args = parser.parse_args()
    try:
        if args.action == "export":
            result = export(args.video, args.output, args.session, args.limit)
            print("Подготовлено отметок", len(result["marks"]))
            return
        manifest = open_bundle(args.bundle)
        if args.action == "check":
            validate(manifest, load(args.answers))
            print("Все отметки заполнены")
        elif args.action == "compare":
            report = agreement(manifest, load(args.left), load(args.right))
            save(args.output, report)
            print(encoded(report["stats"]))
        else:
            adjudicate(manifest, load(args.comparison), load(args.final), args.output)
            print("Подготовлены truth.jsonl и audit.json")
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
