"""Сравнить оценки ONNX Runtime и OpenVINO на общих рамках двух лиц."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from backend.runtime import Runtime
from .inputs import INPUTS
from .ravdess import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["afew", "vgaf"])
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--raw", type=Path, help="Сохранить логиты на общих рамках в новый файл JSONL")
    args = parser.parse_args()
    if args.frames <= 0:
        parser.error("Нужно положительное число кадров.")
    log = args.raw.open("x", encoding="utf-8") if args.raw else nullcontext()
    with log as raw:
        compare(args, raw)


def compare(args, raw):
    path = Path(".local-data/pair.mp4")
    if digest(path) != INPUTS[path.name][1]:
        raise ValueError("Проверьте контрольную сумму pair.mp4")
    cv2.setNumThreads(1)
    for model in args.models:
        with patch.dict(os.environ, FM_OPENVINO="0"):
            control = Runtime().get(model, "cpu")
        with patch.dict(os.environ, FM_OPENVINO="1"):
            candidate = Runtime().get(model, "cpu")
        source = cv2.VideoCapture(str(path))
        x, y = [], []
        try:
            for frame in range(args.frames):
                ok, pixels = source.read()
                if not ok:
                    raise ValueError("Недостаточно кадров в pair.mp4")
                options = {"eyes": []} if control.geometry == "eyes" else {}
                boxes = control.boxes(pixels, **options)
                if boxes:
                    x.extend(control.scores(pixels, boxes, **options))
                    y.extend(candidate.scores(pixels, boxes, **options))
                    if raw:
                        print(json.dumps(dict(model=model, frame=frame, boxes=boxes,
                                              ort=np.array(x[-len(boxes):]).tolist(),
                                              openvino=np.array(y[-len(boxes):]).tolist()),
                                         allow_nan=False, separators=(",", ":")), file=raw)
        finally:
            source.release()
        if not x:
            raise ValueError("Нет лиц для сравнения")
        print(json.dumps(dict(model=model, providers=[m.classifier.get_providers() for m in (control, candidate)],
                              frames=args.frames, faces=len(x), max_abs_error=float(abs(np.array(x)-np.array(y)).max()),
                              label_agreement=int(sum(np.argmax(x, axis=1) == np.argmax(y, axis=1))))))


if __name__ == "__main__":
    main()
