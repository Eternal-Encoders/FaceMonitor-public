"""Подготовить локальную выборку EasyPortrait v2 для обучения регрессии рамок YuNet."""

import argparse
import csv
import hashlib
import io
import json
import random
import zlib
from pathlib import Path
from time import perf_counter, sleep
from urllib.request import Request, urlopen
from zipfile import ZipFile

import cv2
import numpy as np


SOURCE = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/easyportrait/v2/"
META_SHA256 = "a90a38545480ada30660ef386634d72c1006bca1c9e34bdd534f83f39d4d5aa5"
ARCHIVES = {
    "images": (91781064579, "f0c87fd68e5bc60ade7c146c0ef22178-9726"),
    "annotations": (657142345, "30f2daf7a76c98bf390d764ccb121272-126"),
}
COUNTS = {"train": 240, "val": 80, "test": 80}
SEED = 42


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class ArchiveReader(io.RawIOBase):
    """Чтение диапазонов без загрузки всего 92-гигабайтного архива."""

    def __init__(self, name):
        self.url = SOURCE + name + ".zip"
        self.size, self.etag = ARCHIVES[name]
        self.offset = self.start = 0
        self.buffer = b""

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        pos = (0, self.offset, self.size)[whence] + offset
        if pos < 0:
            raise OSError("Запрошено отрицательное смещение.")
        self.offset = pos
        return pos

    def fetch(self, start, length):
        if not 0 <= start < self.size or not 0 < length <= 32 * 1024**2:
            raise ValueError("Недопустимый диапазон ZIP.")
        end = min(start + length, self.size) - 1
        request = Request(self.url, headers={"Range": f"bytes={start}-{end}", "If-Match": f'"{self.etag}"'})
        for attempt in range(4):
            try:
                with urlopen(request, timeout=40) as response:
                    if (response.status != 206 or response.headers["ETag"] != f'"{self.etag}"'
                            or response.headers["Content-Range"] != f"bytes {start}-{end}/{self.size}"):
                        raise ValueError("Сервер изменил архив или не поддерживает запрошенный диапазон.")
                    data = response.read(end - start + 2)
                    if len(data) != end - start + 1:
                        raise OSError("Ответ неполный.")
                    self.start, self.buffer = start, data
                    return
            except OSError:
                if attempt == 3:
                    raise
                sleep(2**attempt)

    def read(self, size=-1):
        remaining = self.size - self.offset
        size = min(size, remaining) if size >= 0 else remaining
        if size <= 0:
            return b""
        if self.offset < self.start or self.offset + size > self.start + len(self.buffer):
            self.fetch(self.offset, max(size, 4096))
        i = self.offset - self.start
        self.offset += size
        return self.buffer[i:i + size]


def choose(rows, counts=COUNTS):
    """Выбираем по одному изображению каждого участника внутри авторской части."""
    split_by_person = {}
    seen = set()
    for row in rows:
        person, split = row["user_id"], row["set"]
        if not person or split_by_person.setdefault(person, split) != split:
            raise ValueError("Не задан участник или его изображения попали в разные части.")
        if row["image_name"] in seen or split not in counts:
            raise ValueError("Повтор файла или неизвестная часть.")
        seen.add(row["image_name"])
    shuffled = sorted(rows, key=lambda row: row["image_name"])
    random.Random(SEED).shuffle(shuffled)
    chosen = {}
    for split, limit in counts.items():
        group = {}
        for row in shuffled:
            if row["set"] == split:
                group.setdefault(row["user_id"], row)
                if len(group) == limit:
                    break
        if len(group) != limit:
            raise ValueError("Недостаточно независимых участников.")
        chosen[split] = list(group.values())
    return chosen, len(split_by_person)


def rectangle(mask):
    # 0 — фон, 1 — человек. Кожа лица, брови, глаза, губы и зубы имеют коды 2–8.
    if mask is None or mask.ndim != 2 or mask.max() > 8:
        raise ValueError("Ожидалась одноканальная разметка EasyPortrait.")
    x, y, w, h = cv2.boundingRect((mask >= 2).astype(np.uint8))
    if not w or not h:
        raise ValueError("В исходной маске нет отмеченной области лица.")
    return x, y, w, h


def catalog(archive, wanted):
    result = {}
    for entry in archive.infolist():
        name = Path(entry.filename).stem
        if not entry.is_dir() and name in wanted:
            if name in result or entry.file_size > 32 * 1024**2:
                raise ValueError("Повтор имени или чрезмерный размер файла.")
            result[name] = entry
    if set(result) != wanted:
        raise ValueError("Не все выбранные файлы доступны в архиве.")
    return result


def read_member(directory, archive, entry, local_name):
    target = directory / local_name
    if target.exists():
        content = target.read_bytes()
        if len(content) != entry.file_size or zlib.crc32(content) != entry.CRC:
            raise ValueError("Контрольная сумма локального файла не совпала с ZIP.")
        return content
    archive.fp.fetch(entry.header_offset, entry.compress_size + 1024)
    content = archive.read(entry)
    temporary = target.with_suffix(".partial")
    temporary.write_bytes(content)
    temporary.replace(target)
    return content


def prepare(directory):
    start = perf_counter()
    directory.mkdir(exist_ok=True, parents=True)
    meta = directory / "meta.zip"
    if not meta.exists():
        with urlopen(SOURCE + "meta.zip", timeout=40) as response:
            data = response.read(2_000_000)
        if sha256(data) != META_SHA256:
            raise ValueError("Изменилась версия метаданных.")
        meta.write_bytes(data)
    if sha256(meta.read_bytes()) != META_SHA256:
        raise ValueError("Проверьте контрольную сумму meta.zip.")
    with ZipFile(meta) as archive, archive.open("meta.tsv") as file:
        rows = list(csv.DictReader(io.TextIOWrapper(file, encoding="utf-8-sig")))
    groups, persons = choose(rows)
    wanted = {r["image_name"] for group in groups.values() for r in group}
    print("Выбрано", len(wanted), "из", len(rows), "файлов,", persons, "ID в исходнике", flush=True)
    manifest, evidence, unique = [], [], set()
    with ZipFile(ArchiveReader("images")) as images, ZipFile(ArchiveReader("annotations")) as annotations:
        photos, masks = catalog(images, wanted), catalog(annotations, wanted)
        for split, group in groups.items():
            for idx, row in enumerate(group, 1):
                name = row["image_name"]
                key = f"{split}-{idx:03}"
                image_name = key + Path(photos[name].filename).suffix.lower()
                content = read_member(directory, images, photos[name], image_name)
                mask_data = read_member(directory, annotations, masks[name], key + "-mask.png")
                digest = sha256(content)
                if digest in unique:
                    raise ValueError("Одинаковые байты изображений у разных участников.")
                unique.add(digest)
                mask = cv2.imdecode(np.frombuffer(mask_data, np.uint8), cv2.IMREAD_UNCHANGED)
                x, y, w, h = rectangle(mask)
                shape = int(float(row["height"])), int(float(row["width"]))
                image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
                # В meta.tsv размеры могут быть нормированы к 1920 и переставлены.
                if image is None or image.shape[:2] != mask.shape:
                    raise ValueError(f"Геометрия кадра {key} расходится с его маской.")
                manifest.append(dict(id=key, participant=key, split="validation" if split == "val" else split,
                                     path=image_name, sha256=digest, x=x, y=y, width=w, height=h))
                evidence.append(dict(id=key, sha256=digest, mask_sha256=sha256(mask_data),
                                     actual_size=mask.shape, meta_size=shape))
                if idx == 1 or idx % 10 == 0:
                    print(key, round(perf_counter() - start, 1), flush=True)
    dest = directory / "manifest.csv"
    with dest.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    report = dict(source=SOURCE, archives=ARCHIVES, meta_sha256=META_SHA256, people=persons, total=len(rows),
                  script_sha256=sha256(Path(__file__).read_bytes()), manifest_sha256=sha256(dest.read_bytes()),
                  seed=SEED, split=COUNTS, files=evidence, seconds=perf_counter() - start)
    (directory / "source.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    cv2.setNumThreads(1)
    prepare(parser.parse_args().directory)
