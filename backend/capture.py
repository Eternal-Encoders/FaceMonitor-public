"""Приём отдельных JPEG с веб-камеры или из выбранной вкладки браузера."""

from struct import unpack_from
from time import monotonic

import cv2
import numpy as np
from anyio import CapacityLimiter, create_task_group, sleep, to_thread
from fastapi import WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from .runtime import Device, ModelId
from .video import MAX_ANALYSIS_FPS, Models, Tracker, analyze_faces


MAX_JPEG_BYTES = 2 * 1024 * 1024
MAX_SIDE = 1280


class CaptureSettings(BaseModel, extra="forbid", strict=True):
    fps: int = Field(ge=1, le=MAX_ANALYSIS_FPS)
    model: ModelId
    device: Device


class CaptureError(ValueError):
    """Ошибка протокола с сообщением для оператора."""


def jpeg_dimensions(data: bytes) -> tuple[int, int]:
    """Проверяем размеры по заголовку до выделения памяти под пиксели."""
    if len(data) > MAX_JPEG_BYTES:
        raise CaptureError("Размер JPEG превышает 2 МиБ.")
    if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        raise CaptureError("Ожидается целый кадр JPEG.")

    position = 2
    dimensions = None
    while position + 4 <= len(data) and data[position] == 0xFF:
        # Между сегментами JPEG допустимы дополнительные байты заполнения FF.
        while position < len(data) and data[position] == 0xFF:
            position += 1
        if position + 3 > len(data):
            break
        marker, size = unpack_from(">BH", data, position)
        position += 1
        end = position + size
        if size < 2 or end > len(data) - 2:
            break
        if marker in (0xC0, 0xC1, 0xC2):
            # В сегменте SOF хранятся точность, высота, ширина и число компонентов.
            if dimensions is not None or size < 11:
                break
            precision, height, width, count = unpack_from(">BHHB", data, position + 2)
            if precision != 8 or count not in (1, 3, 4) or size != 8 + 3 * count:
                break
            if not (1 <= width <= MAX_SIDE and 1 <= height <= MAX_SIDE):
                raise CaptureError("Сторона кадра должна быть от 1 до 1280 пикселей.")
            dimensions = height, width
        elif marker == 0xDA:
            # Начало сжатых данных. Разрешаем один кадр на сообщение.
            if dimensions and size >= 8 and end < len(data) - 2 and data.find(b"\xff\xd9", end) == len(data) - 2:
                return dimensions
            break
        elif marker not in (0xC4, 0xDB, 0xDD, 0xFE) and not 0xE0 <= marker <= 0xEF:
            break
        position = end
    raise CaptureError("Некорректный заголовок JPEG.")


def decode_jpeg(data: bytes) -> np.ndarray:
    dimensions = jpeg_dimensions(data)
    try:
        pixels = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error:
        pixels = None
    if pixels is None or pixels.shape[:2] != dimensions:
        raise CaptureError("Не удалось прочитать кадр JPEG.")
    return pixels


class CaptureSession:
    def __init__(self, models: Models, fps: int):
        self.models = models
        self.tracker = Tracker(fps)
        self.interval = 1 / fps
        self.origin: float | None = None
        self.next_start = 0.0
        self.frame_id = 0

    def _analyze(self, data: bytes, elapsed: float) -> list[dict]:
        # Учитываем реальный старт после ожидания свободного рабочего потока.
        self.next_start = monotonic() + self.interval
        return analyze_faces(decode_jpeg(data), elapsed, self.models, self.tracker)

    async def process(self, data: bytes, received: float, limiter: CapacityLimiter) -> dict:
        if self.origin is None:
            self.origin = received
        elapsed = received - self.origin
        while (delay := self.next_start - monotonic()) > 0:
            await sleep(delay)
        faces = await to_thread.run_sync(self._analyze, data, elapsed, limiter=limiter)
        self.frame_id += 1
        return {"type": "frame", "frameId": self.frame_id, "time": round(elapsed, 4), "faces": faces}


async def receive_frames(socket: WebSocket, models: Models, fps: int) -> None:
    session = CaptureSession(models, fps)
    limiter = socket.app.state.camera_threads
    busy = False
    failure = None
    async with create_task_group() as tasks:
        async def process(data: bytes, received: float):
            nonlocal busy, failure
            try:
                event = await session.process(data, received, limiter)
                if not tasks.cancel_scope.cancel_called:
                    await socket.send_json(event)
                busy = False
                return
            except WebSocketDisconnect:
                tasks.cancel_scope.cancel()
                return
            except CaptureError as error:
                reason = error
            except Exception:
                reason = CaptureError("Не удалось выполнить анализ кадра.")
            if not tasks.cancel_scope.cancel_called:
                failure = reason
                tasks.cancel_scope.cancel()

        # Продолжаем слушать отключение во время синхронного анализа. Очереди кадров нет.
        try:
            while True:
                message = await socket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if busy:
                    failure = CaptureError("Дождитесь результата предыдущего кадра.")
                    break
                if message.get("bytes") is None:
                    failure = CaptureError("Отправьте JPEG двоичным сообщением.")
                    break
                busy = True
                tasks.start_soon(process, message["bytes"], monotonic())
                del message
        finally:
            tasks.cancel_scope.cancel()
    if failure is not None:
        raise failure
