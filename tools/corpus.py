"""Импорт локальных клипов с проверкой происхождения и разбиения по людям и сценам."""
import argparse
import csv
import hashlib
import re
from pathlib import Path
from zipfile import ZipFile

from backend.video import CLASSES


FIELDS = ("id", "participant", "scene", "split", "origin", "rights", "path", "member", "sha256", "expression")
SPLITS = ("train", "validation", "test")


def clip_bytes(root, row):
    path = (root / row["path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Клип вне каталога корпуса")
    if row["member"]:
        with ZipFile(path) as archive:
            data = archive.read(row["member"])
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("Изменилось содержимое клипа " + row["id"])
    return data


def validate(rows):
    ids, hashes, parts = set(), set(), {}
    for row in rows:
        if set(row) != set(FIELDS) or any(not row[key] or row[key].strip() != row[key]
                                         for key in FIELDS if key != "member"):
            raise ValueError("Заполните все поля, кроме необязательного member")
        if row["expression"] not in CLASSES or row["split"] not in SPLITS:
            raise ValueError("Неизвестный класс или часть выборки")
        if not re.fullmatch("[0-9a-f]{64}", row["sha256"]):
            raise ValueError("Неверная контрольная сумма SHA-256")
        if row["id"] in ids or row["sha256"] in hashes:
            raise ValueError("Повтор ID или содержимого клипа")
        ids.add(row["id"])
        hashes.add(row["sha256"])
        for field in ("participant", "scene"):
            if parts.setdefault((field, row[field]), row["split"]) != row["split"]:
                raise ValueError("Пересечение частей выборки по " + field)
    if not ids:
        raise ValueError("Пустой манифест")


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file, strict=True))
    validate(rows)
    return rows


def ravdess(root, actors):
    from .ravdess import LABELS, SPLITS as ACTORS, verify_archive
    for actor in actors:
        split = next((name for name in SPLITS if actor in ACTORS[name]), None)
        if not split:
            raise ValueError("Участник вне обучаемого протокола " + actor)
        path = root / f"actor{actor}.zip"
        clips = verify_archive(path, actor)
        with ZipFile(path) as archive:
            for clip, member in clips:
                yield dict(id=clip, participant=actor, scene=clip, split=split,
                           origin="https://doi.org/10.5281/zenodo.1188976", rights="CC BY-NC-SA 4.0",
                           path=path.name, member=member, sha256=hashlib.sha256(archive.read(member)).hexdigest(),
                           expression=LABELS[clip.split("-")[2]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--ravdess", nargs="+", help="Создать манифест рядом с архивами указанных актёров")
    args = parser.parse_args()
    root = args.manifest.parent
    if args.ravdess:
        rows = list(ravdess(root, args.ravdess))
        validate(rows)
        with args.manifest.open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    else:
        rows = read_manifest(args.manifest)
        for row in rows:
            clip_bytes(root, row)
    for split in SPLITS:
        subset = [r for r in rows if r["split"] == split]
        print(split, len(subset), len({r["participant"] for r in subset}))


if __name__ == "__main__":
    main()
