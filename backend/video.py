import os
from base64 import b64encode
from collections import deque
from collections.abc import Generator
from contextlib import closing
from dataclasses import dataclass, field
from queue import LifoQueue
from threading import Semaphore
from time import monotonic_ns
from types import SimpleNamespace
from typing import BinaryIO

import av
import cv2
import numpy as np
import onnxruntime as ort
from av.stream import Disposition

from .assignment import assignment
from .batching import Batcher
from .crops import square_patch
from .latest import latest_packets
from .weights import EXPRESSIONS, YUNET, ensure_weight


ANALYSIS_FPS = 5
MAX_ANALYSIS_FPS = 30
WINDOW_SECONDS = 1.0
TRACK_TIMEOUT = 0.8
TRACK_MIN_IOU = 0.3
CLASSES = ("anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
Box = tuple[int, int, int, int]


class InvalidVideo(ValueError):
    pass


def _nanoseconds(seconds: float) -> int:
    # Округляем отметки до вычитания, чтобы погрешность float не меняла результат на границе.
    return round(seconds * 1_000_000_000)


def parallelism(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if not 1 <= value <= 64:
        raise ValueError(f"{name} должен быть от 1 до 64.")
    return value


class Models:
    def __init__(self, weight: str = EXPRESSIONS, provider: str = "CPUExecutionProvider",
                 *, detector: str = YUNET, geometry: str = "rect") -> None:
        if geometry not in ("rect", "eyes"):
            raise ValueError("Неизвестный режим вырезки лица.")
        self.geometry = geometry
        path = str(ensure_weight(detector))
        self.score_threshold = 0.75
        self.detectors = LifoQueue()
        for _ in range(parallelism("FM_DETECTORS", 1)):
            self.detectors.put(cv2.FaceDetectorYN.create(path, "", (320, 320), self.score_threshold))
        slots = parallelism("FM_CPU_SLOTS", 2) if provider == "CPUExecutionProvider" else 1
        self.classifier_slots = Semaphore(slots)
        if provider == "CPUExecutionProvider" and os.getenv("FM_OPENVINO") == "1":
            from .intel import IntelClassifier
            self.classifier = IntelClassifier(ensure_weight(weight), slots)
            self.input_name = self.classifier.name
            self.image_size = self.classifier.size
        else:
            options = ort.SessionOptions()
            options.intra_op_num_threads = parallelism("FM_ORT_THREADS", 2)
            if provider == "DmlExecutionProvider":
                options.enable_mem_pattern = False
                options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            self.classifier = ort.InferenceSession(
                str(ensure_weight(weight)), options, providers=[provider],
            )
            if self.classifier.get_providers()[0] != provider:
                raise RuntimeError(f"Не удалось инициализировать {provider}.")
            self.classifier.disable_fallback()
            model_input, = self.classifier.get_inputs()
            self.input_name = model_input.name
            self.image_size = model_input.shape[-1]
        self.batcher = None
        if provider == "DmlExecutionProvider" and os.getenv("FM_DML_BATCH") == "1":
            self.batcher = Batcher(self._infer)
        sample = np.zeros((1, 3, self.image_size, self.image_size), dtype=np.float32)
        self._infer(sample)

    def boxes(self, frame: np.ndarray, *, profile: dict | None = None,
              eyes: list[np.ndarray] | None = None, confidence: list[float] | None = None) -> list[Box]:
        height, width = frame.shape[:2]
        ratio = min(1.0, 640 / max(height, width))
        size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
        if min(size) < 32:
            return []

        image = frame if ratio == 1 else cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        # У каждого экземпляра YuNet свой изменяемый размер входа.
        started = monotonic_ns() if profile is not None else 0
        detector = self.detectors.get()
        try:
            if profile is not None:
                profile["detectorWait"] = monotonic_ns() - started
            detector.setInputSize(size)
            detector.setScoreThreshold(self.score_threshold)
            _, faces = detector.detect(image)
        finally:
            self.detectors.put(detector)
        if faces is None:
            return []

        scale_x, scale_y = width / size[0], height / size[1]
        boxes = []
        for detection in faces:
            x, y, w, h = detection[:4]
            left = max(0, round(x * scale_x))
            top = max(0, round(y * scale_y))
            right = min(width, round((x + w) * scale_x))
            bottom = min(height, round((y + h) * scale_y))
            if right > left and bottom > top:
                boxes.append((left, top, right, bottom))
                if confidence is not None:
                    confidence.append(float(detection[-1]))
                if eyes is not None:
                    eyes.append(detection[4:8].reshape(2, 2) * [scale_x, scale_y])
        return boxes

    def scores(self, frame: np.ndarray, boxes: list[Box], *, profile: dict | None = None,
               eyes: list[np.ndarray] | None = None) -> np.ndarray:
        if self.geometry == "eyes" and (eyes is None or len(eyes) != len(boxes)):
            raise ValueError("Для каждой вырезки нужны две точки глаз.")
        faces = []
        for i, box in enumerate(boxes):
            left, top, right, bottom = box
            if eyes is None:
                patch = cv2.resize(frame[top:bottom, left:right], (self.image_size, self.image_size))
            else:
                patch = square_patch(frame, box, self.image_size, eyes=eyes[i])
            rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            faces.append(((rgb - MEAN) / STD).transpose(2, 0, 1))
        inputs = np.stack(faces)
        started = monotonic_ns() if profile is not None else 0
        if self.batcher is not None:
            result = self.batcher.run(inputs)
            if profile is not None:
                # Для DirectML сюда входит и выполнение общего пакета.
                profile["classifierWait"] = monotonic_ns() - started
            return result
        with self.classifier_slots:
            if profile is not None:
                profile["classifierWait"] = monotonic_ns() - started
            return self._infer(inputs)

    def _infer(self, inputs: np.ndarray) -> np.ndarray:
        scores = self.classifier.run(None, {self.input_name: inputs})[0]
        if not isinstance(scores, np.ndarray) or scores.shape != (len(inputs), len(CLASSES)):
            raise RuntimeError("Классификатор вернул неверное число лиц или классов.")
        if not np.isfinite(scores).all():
            raise RuntimeError("Классификатор вернул неконечные оценки выражений лиц.")
        return scores


def overlap(first: Box, second: Box) -> float:
    a, b, c, d = first
    x, y, u, v = second
    intersection = max(0, min(c, u) - max(a, x)) * max(0, min(d, v) - max(b, y))
    return intersection / ((c - a) * (d - b) + (u - x) * (v - y) - intersection)


@dataclass
class Track:
    id: int
    box: Box
    time: float
    history: deque[tuple[float, np.ndarray]] = field(default_factory=deque)

    def classify(self, scores: np.ndarray) -> str:
        self.history.append((self.time, scores))
        cutoff_ns = _nanoseconds(self.time) - _nanoseconds(WINDOW_SECONDS)
        while _nanoseconds(self.history[0][0]) <= cutoff_ns:
            self.history.popleft()
        average = np.mean([values for _, values in self.history], axis=0)
        return CLASSES[int(average.argmax())]


class Tracker:
    def __init__(self, fps: float = ANALYSIS_FPS) -> None:
        # При 1 FPS даём запас 25% на колебания интервала.
        # Для редких кадров ограничиваем паузу, чтобы не объединять разные лица.
        self.timeout = max(TRACK_TIMEOUT, 1.25 / max(1.0, fps))
        self.tracks: dict[int, Track] = {}
        self.next_id = 1

    def _match(self, boxes: list[Box]) -> dict[int, Track]:
        if not boxes or not self.tracks:
            return {}
        tracks = list(self.tracks.values())
        if len(boxes) == len(tracks) == 1:
            return {0: tracks[0]} if overlap(tracks[0].box, boxes[0]) >= TRACK_MIN_IOU else {}

        def weight(track: Track, box: Box) -> float:
            iou = overlap(track.box, box)
            return iou if iou >= TRACK_MIN_IOU else 0.0

        # Фиксируем порядок рамок для разрешения равных сумм IoU.
        # Меньшую сторону размещаем в строках, чтобы не дополнять матрицу до квадрата.
        indices = sorted(range(len(boxes)), key=boxes.__getitem__)
        if len(boxes) <= len(tracks):
            weights = [[weight(track, boxes[i]) for track in tracks] for i in indices]
            return {indices[i]: tracks[j] for i, j in assignment(weights).items()}
        weights = [[weight(track, boxes[i]) for i in indices] for track in tracks]
        return {indices[j]: tracks[i] for i, j in assignment(weights).items()}

    def update(self, boxes: list[Box], time: float) -> list[Track]:
        cutoff_ns = _nanoseconds(time) - _nanoseconds(self.timeout)
        self.tracks = {key: track for key, track in self.tracks.items() if _nanoseconds(track.time) >= cutoff_ns}
        matched = self._match(boxes)

        result = []
        for index, box in enumerate(boxes):
            track = matched.get(index)
            if track is None:
                track = Track(self.next_id, box, time)
                self.tracks[track.id] = track
                self.next_id += 1
            track.box, track.time = box, time
            result.append(track)
        return result


def analyze_faces(pixels: np.ndarray, time: float, models: Models, tracker: Tracker,
                  profile: dict | None = None) -> list[dict]:
    height, width = pixels.shape[:2]
    # Точки живут только в рамках вызова, параллельные камеры не делят координаты.
    options = {}
    diagnostics = getattr(models, "include_scores", False) is True
    confidence = []
    if getattr(models, "geometry", "rect") == "eyes":
        options["eyes"] = []
    if profile is not None:
        options["profile"] = profile
        profile["detectStart"] = monotonic_ns()
    if diagnostics:
        boxes = models.boxes(pixels, confidence=confidence, **options)
    else:
        boxes = models.boxes(pixels, **options)
    if profile is not None:
        profile["detectEnd"] = monotonic_ns()
    tracks = tracker.update(boxes, time)
    if profile is not None:
        profile["classifyStart"] = monotonic_ns()
    if not boxes:
        if profile is not None:
            profile["classifyEnd"] = profile["classifyStart"]
        return []

    faces = []
    predictions = models.scores(pixels, boxes, **options)
    if profile is not None:
        profile["classifyEnd"] = monotonic_ns()
    for i, (track, scores) in enumerate(zip(tracks, predictions, strict=True)):
        left, top, right, bottom = track.box
        faces.append({
            "trackId": track.id,
            "expression": track.classify(scores),
            "box": [left / width, top / height, (right - left) / width, (bottom - top) / height],
        })
        if diagnostics:
            faces[-1].update(detectorScore=confidence[i], logits=scores.tolist())
    return faces


def analyze_video(media: BinaryIO, models: Models, fps: int = ANALYSIS_FPS) -> Generator[dict, None, None]:
    last_sample = -1
    # FFmpeg требуется имя, даже если загруженный файл ещё хранится в памяти.
    upload = SimpleNamespace(name="upload.mp4", read=media.read, seek=media.seek, tell=media.tell)
    with av.open(upload, format="mov", options={"enable_drefs": "0", "protocol_whitelist": "pipe"}) as container:
        stream = next((item for item in container.streams.video if Disposition.attached_pic not in item.disposition), None)
        if stream is None:
            raise InvalidVideo("В файле нет видеодорожки.")
        stream_rate = stream.average_rate or stream.guessed_rate
        source_fps = float(stream_rate) if stream_rate and stream_rate > 0 else None
        analysis_fps = min(fps, source_fps) if source_fps is not None else fps
        tracker = Tracker(analysis_fps)
        origin = (container.start_time or 0) / av.time_base
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            time = max(0.0, frame.time - origin)
            sample = int(time * analysis_fps + 1e-6)
            if sample <= last_sample:
                continue
            last_sample = sample
            pixels = frame.to_ndarray(format="bgr24")
            if frame.rotation:
                pixels = np.ascontiguousarray(np.rot90(pixels, round(frame.rotation / 90)))
            event = {
                "type": "frame",
                "time": round(time, 4),
                "sourceFps": source_fps,
                "analysisFps": analysis_fps,
                "faces": analyze_faces(pixels, time, models, tracker),
            }
            if getattr(models, "include_timing", False) is True or getattr(models, "include_scores", False) is True:
                # Для повторного расчёта окна нужна та же точность, что в Track.classify.
                event["timeNs"] = _nanoseconds(time)
            yield event

    if last_sample < 0:
        raise InvalidVideo("В файле нет кадров с временными метками.")


def analyze_mjpeg(url: str, models: Models | None, fps: int, limit_preview: bool) -> Generator[dict, None, None]:
    # Пауза в потоке не должна продлевать время жизни треков.
    tracker = Tracker(fps)
    dropped = 0
    faces = []
    last_sample = -1
    profiling = os.getenv("FM_PROFILE") == "1"
    options = {
        "protocol_whitelist": "http,https,tcp,tls",
        "analyzeduration": "100000",
        "probesize": "32768",
        "tls_verify": "1",
    }
    with closing(latest_packets(url, options)) as packets:
        for jpeg, received_ns, time, source_fps, skipped in packets:
            dropped += skipped
            analysis_fps = min(fps, source_fps) if source_fps is not None else fps
            sample = int(time * fps)
            # Низкая оценка входной частоты после паузы может скрыть всплеск кадров.
            selected = sample > last_sample
            if limit_preview and not selected:
                continue
            profile = None
            if selected:
                if models is not None:
                    if profiling:
                        profile = {"detectorWait": 0, "classifierWait": 0, "decodeStart": monotonic_ns()}
                    try:
                        pixels = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    except cv2.error:
                        pixels = None
                    if pixels is None or not pixels.size:
                        yield {"type": "skipped_frame"}
                        continue
                    faces = analyze_faces(pixels, time, models, tracker, profile)
                last_sample = sample
            yield {
                "type": "live_frame",
                **({"profileNs": profile} if profile is not None else {}),
                "receivedNs": received_ns,
                "superseded": dropped,
                "time": round(time, 4),
                "analyzed": selected and models is not None,
                "sourceFps": source_fps,
                "analysisFps": analysis_fps,
                "jpeg": b64encode(jpeg).decode("ascii"),
                "faces": faces,
            }

