"""RAVDESS speech pilot. Score the acted clip label, not individual frame labels.

Livingstone & Russo (2018), https://zenodo.org/records/1188976
Each analyzed timestamp contributes at most one vote, from the largest face.
Ties follow backend.video.CLASSES. A clip with no votes counts as a miss.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import av
import cv2
import numpy as np
import onnxruntime as ort

from backend.quality import GROUP, TONES, summarize
from backend.video import CLASSES, Models, analyze_video
from backend.weights import DIRECTORY, EXPRESSIONS, VGAF, YUNET


# Контрольные суммы Video_Speech_Actor_NN.zip из https://zenodo.org/api/records/1188976.
MD5 = {
    "01": "3c8ececaf392b4a9b11b32271f4f6d01", "02": "a6f40d413b2e6ef25b3a595099e59abb",
    "03": "68fa240ddd8a3cc410c64efe5fb2b0e4", "04": "013eed832af1f7e97082aae398a00dbe",
    "05": "b00e17d61374ef6ba86fef35d50a20fb", "06": "3c42877921cc08cfb5c841a0f2cb94a7",
    "07": "bdd29bfe082f80361ec6b589845c283d", "08": "bed5f43d9c18e177e34d4bc1ed9b6d77",
    "09": "775da349c50bf915a1bbcb37379bd092", "10": "70199d1c6902f76e17df308d5c41fa01",
    "11": "824504aa41a8fd575e5459d5701dd378", "12": "2a1f0ddc0ca207beedee6ce2ea863ad7",
    "13": "c5f2fd4fd77941636947620368c612b5", "14": "466d31f4cce92a14b1f4ee884bbdf7d7",
    "15": "4b3b9bc8473e86f884630f2506684887", "16": "a63c54570ebbe6bd616d0dced5630f7e",
    "17": "8b7ae3e5a85d2874ac8e1195e722e047", "18": "fef2131ac361da182c0cb85f3d8e8a6c",
    "19": "abb97d97d8c4e88c866cee1cea9d06d6", "20": "5ddfb22770093bafebdefe8faa449f48",
    "21": "d810cf2ff6863ef91306fc7a16d74fbb", "22": "fee55f72c9871401f23d4b167de3217d",
    "23": "b31e8c8904e66102e7a951694db752d6", "24": "eef90e806c9179bc5b4b098d03647ae3",
}
SPLITS = {
    "pilot": ("01", "02"),
    "train": tuple(f"{actor:02d}" for actor in range(3, 13)),
    "validation": tuple(str(actor) for actor in range(13, 19)),
    "test": tuple(str(actor) for actor in range(19, 25)),
}
LABELS = {"01": "neutral", "03": "happiness", "04": "sadness", "05": "anger",
          "06": "fear", "07": "disgust", "08": "surprise"}
PROVIDERS = {"cpu": "CPUExecutionProvider", "gpu": "DmlExecutionProvider"}
WEIGHTS = {"afew": EXPRESSIONS, "vgaf": VGAF}
FPS = 5


def digest(path, algorithm="sha256"):
    with path.open("rb") as file:
        return hashlib.file_digest(file, algorithm).hexdigest()


def select_clips(archive, actor):
    """Verify every statement, repetition and intensity combination before scoring."""
    expected = {f"02-01-{label}-{level}-{statement}-{rep}-{actor}.mp4"
                for label in LABELS for level in ("01", "02") if label != "01" or level == "01"
                for statement in ("01", "02") for rep in ("01", "02")}
    clips = sorted((Path(name).name, name) for name in archive.namelist() if Path(name).name in expected)
    if [name for name, _ in clips] != sorted(expected):
        raise ValueError(f"Для актёра {actor} ожидаются 52 разных совместимых видеоклипа без звука")
    return clips


def inspect_archive(path, actor, seen):
    """Сначала сверяем все имена. Только затем исключаем идентичные исполнения одной роли."""
    if digest(path, "md5") != MD5[actor]:
        raise ValueError(f"Контрольная сумма архива {path} не совпадает с Zenodo")
    clips, hashes, excluded = [], {}, []
    with ZipFile(path) as archive:
        for clip, member in select_clips(archive, actor):
            with archive.open(member) as stream:
                value = hashlib.file_digest(stream, "sha256").hexdigest()
            if value in seen:
                kept = seen[value]
                # Сортировка select_clips ставит повтор 01 перед 02. Остальные поля обязаны совпасть.
                a, b = kept.split("-"), clip.split("-")
                if not (a[:5] == b[:5] and (a[5], b[5]) == ("01", "02") and a[6] == b[6]):
                    raise ValueError(f"Совпало содержимое {kept} и {clip}")
                excluded.append(dict(kept=kept, kept_sha256=hashes[kept], dropped=clip, dropped_sha256=value))
                continue
            seen[value] = clip
            hashes[clip] = value
            clips.append((clip, member))
    return clips, hashes, excluded


def verify_archive(path, actor):
    clips, _, _ = inspect_archive(path, actor, {})
    return clips


def verify_data(data, actors):
    """Поиск побайтных дубликатов по всему списку, включая разные части выборки."""
    seen, report, excluded = {}, {}, []
    for actor in actors:
        path = data / f"actor{actor}.zip"
        _, hashes, repeats = inspect_archive(path, actor, seen)
        excluded.extend(repeats)
        report[actor] = dict(split=next(key for key, group in SPLITS.items() if actor in group),
                             bytes=path.stat().st_size, md5=MD5[actor], sha256=digest(path),
                             clips_sha256=hashes)
    return dict(source="https://zenodo.org/records/1188976", modality="02-01",
                labels=LABELS, excluded="02 calm", excluded_repeats=excluded,
                unique_clips=len(seen), actors=report)


def score_clip(frames):
    votes = Counter()
    multiple = 0
    for frame in frames:
        faces = frame["faces"]
        largest = max(faces, key=lambda face: face["box"][2] * face["box"][3], default=None)
        multiple += int(len(faces) > 1)
        if largest:
            votes[largest["expression"]] += 1
    winner = max(CLASSES, key=lambda name: votes[name]) if votes else ""
    tie = bool(votes and sum(count == votes[winner] for count in votes.values()) > 1)
    return dict(predicted=winner, samples=len(frames), with_face=votes.total(), multiple=multiple, tie=tie,
                **{f"votes_{name}": votes[name] for name in CLASSES})


def aggregate(rows):
    expressions = np.zeros((len(CLASSES), len(CLASSES) + 1), dtype=np.int64)
    tones = np.zeros((len(TONES), len(TONES) + 1), dtype=np.int64)
    for row in rows:
        actual, predicted = row["actual"], row["predicted"]
        expressions[CLASSES.index(actual), CLASSES.index(predicted) if predicted else -1] += 1
        tones[TONES.index(GROUP[actual]), TONES.index(GROUP[predicted]) if predicted else -1] += 1
    return dict(expressions=summarize(expressions, CLASSES), tones=summarize(tones, TONES),
                samples=sum(r["samples"] for r in rows), with_face=sum(r["with_face"] for r in rows),
                multiple=sum(r["multiple"] for r in rows), ties=sum(r["tie"] for r in rows))


def run(data, out, actors, devices):
    if len(set(actors)) != len(actors) or len(set(devices)) != len(devices):
        raise ValueError("Повтор актёра или устройства")
    if not any(set(actors) <= set(group) for group in SPLITS.values()):
        raise ValueError("Для сравнения выберите участников одной части выборки")
    sources, seen, excluded = {}, {}, []
    for actor in actors:
        path = data / f"actor{actor}.zip"
        clips, _, repeats = inspect_archive(path, actor, seen)
        sources[actor] = (path, clips)
        excluded.extend(repeats)
    out.mkdir(parents=True)
    report = dict(source="https://zenodo.org/records/1188976", modality="02-01", labels=LABELS,
                  excluded="02 calm", excluded_repeats=excluded, md5={a: MD5[a] for a in actors}, fps=FPS,
                  versions=dict(opencv=cv2.__version__, av=av.__version__, ort=ort.__version__),
                  sha256={p: digest(DIRECTORY / p) for p in (YUNET, *WEIGHTS.values())},
                  code={p: digest(Path(p)) for p in ("backend/video.py", "tools/ravdess.py", "backend/quality.py")},
                  rule="largest box per sample, plurality per clip, ties in CLASSES order, no votes = miss",
                  models={}, agreement={})
    predictions = {}
    with (out / "predictions.csv").open("x", encoding="utf-8", newline="") as file, (
            out / "frames.jsonl").open("x", encoding="utf-8") as raw:
        writer = None
        for device in devices:
            for name, weight in WEIGHTS.items():
                key = f"{name}_{device}"
                model = Models(weight, PROVIDERS[device])
                rows = []
                by_actor = {}
                for actor, (path, clips) in sources.items():
                    with ZipFile(path) as archive:
                        for clip, member in clips:
                            frames = list(analyze_video(BytesIO(archive.read(member)), model, FPS))
                            actual = LABELS[clip.split("-")[2]]
                            row = dict(model=name, device=device, actor=actor, clip=clip,
                                       actual=actual, **score_clip(frames))
                            if writer is None:
                                writer = csv.DictWriter(file, fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                            rows.append(row)
                            print(json.dumps(dict(model=name, device=device, clip=clip, frames=frames),
                                             allow_nan=False, separators=(",", ":")), file=raw)
                    by_actor[actor] = aggregate([r for r in rows if r["actor"] == actor])
                    file.flush()
                    raw.flush()
                    print(key, actor, by_actor[actor]["expressions"]["C"], "/", len(clips), flush=True)
                predictions[key] = {r["clip"]: r["predicted"] for r in rows}
                report["models"][key] = dict(providers=model.classifier.get_providers(),
                                             actors=by_actor, **aggregate(rows))
                del model
    if len(devices) == 2:
        for name in WEIGHTS:
            cpu, gpu = predictions[name + "_cpu"], predictions[name + "_gpu"]
            both_missed = sum(not cpu[k] and not gpu[k] for k in cpu)
            same = sum(cpu[k] == gpu[k] for k in cpu)
            report["agreement"][name] = dict(equal_including_misses=same, both_missed=both_missed, total=len(cpu))
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".local-data"))
    parser.add_argument("--out", type=Path, required=True, help="New results directory")
    parser.add_argument("--actors", nargs="+", choices=MD5, default=SPLITS["pilot"])
    parser.add_argument("--devices", nargs="+", choices=PROVIDERS, default=list(PROVIDERS))
    parser.add_argument("--verify-only", action="store_true",
                        help="Сверить архивы и SHA-256 клипов без запуска моделей")
    args = parser.parse_args()
    if args.verify_only:
        manifest = verify_data(args.data, args.actors)
        args.out.mkdir(parents=True)
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    else:
        run(args.data, args.out, args.actors, args.devices)
