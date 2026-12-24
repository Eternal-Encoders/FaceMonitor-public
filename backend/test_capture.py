import asyncio
import json
from threading import Event
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np
from anyio import CapacityLimiter, fail_after
from fastapi import HTTPException

from .app import app
from .capture import MAX_JPEG_BYTES, CaptureError, decode_jpeg


SETTINGS = {"model": "afew", "device": "cpu", "fps": 5}


def jpeg(height=64, width=64, progressive=False):
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    return cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_PROGRESSIVE, int(progressive)])[1].tobytes()


class JpegTest(TestCase):
    def test_baseline_and_progressive_at_dimension_limit(self):
        for height, width in ((64, 1280), (1280, 64)):
            for progressive in (False, True):
                with self.subTest(height=height, width=width, progressive=progressive):
                    self.assertEqual(decode_jpeg(jpeg(height, width, progressive)).shape, (height, width, 3))

    def test_invalid_size_and_structure_rejected_before_decode(self):
        data = jpeg()
        oversized = data[:-2] + bytes(MAX_JPEG_BYTES + 1 - len(data)) + data[-2:]
        invalid = [b"", data[:-1], data + data, b"\xff\xd8\xff\xe0\x00\x01\xff\xd9",
                   b"\xff\xd8\xff\xc0\xff\xff\xff\xd9", oversized, jpeg(1281, 64), jpeg(64, 1281)]
        with patch("backend.capture.cv2.imdecode") as decoder:
            for index, frame in enumerate(invalid):
                with self.subTest(index=index), self.assertRaises(CaptureError):
                    decode_jpeg(frame)
            decoder.assert_not_called()

    def test_decoder_failure_and_inconsistent_dimensions(self):
        data = jpeg()
        for result in (None, np.zeros((3, 5, 3), dtype=np.uint8)):
            with patch("backend.capture.cv2.imdecode", return_value=result), self.assertRaises(CaptureError):
                decode_jpeg(data)


class CaptureSocketTest(IsolatedAsyncioTestCase):
    def setUp(self):
        self.models = Mock()
        self.models.boxes.return_value = [(0, 0, 32, 32)]
        self.models.scores.return_value = np.eye(8)[[4]]
        self.select = self.enterContext(patch("backend.app.selected_models", return_value=self.models))

    async def exchange(self, packets=(), *, settings=SETTINGS, origin=b"http://localhost:5173",
                       during_read=None, burst=False):
        incoming = asyncio.Queue()
        incoming.put_nowait({"type": "websocket.connect"})
        if settings is not None:
            incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(settings)})
        pending = iter(packets)
        events = []
        disconnect = {"type": "websocket.disconnect", "code": 1000}

        async def receive():
            if incoming.empty():
                if settings is None:
                    raise TimeoutError
                if during_read:
                    await during_read()
                    return disconnect
            return await incoming.get()

        async def send(message):
            if message["type"] == "websocket.close":
                events.append({"type": "close", "code": message["code"]})
            if message["type"] != "websocket.send":
                return
            event = json.loads(message["text"])
            events.append(event)
            if event["type"] in ("ready", "frame"):
                packet = next(pending, None)
                if packet is None:
                    incoming.put_nowait(disconnect)
                    return
                key = "bytes" if isinstance(packet, bytes) else "text"
                incoming.put_nowait({"type": "websocket.receive", key: packet})
                if burst:
                    incoming.put_nowait({"type": "websocket.receive", key: packet})

        scope = {"type": "websocket", "scheme": "ws", "path": "/api/ws/capture",
                 "query_string": b"", "headers": [(b"host", b"localhost:5173"), (b"origin", origin)]}
        limiter = CapacityLimiter(1)
        with patch.object(app.state, "camera_threads", limiter, create=True), fail_after(2):
            await app(scope, receive, send)
        self.assertEqual(limiter.borrowed_tokens, 0)
        return events

    async def test_ready_frame_order_tracking_and_rate_limit(self):
        now = 15.0
        starts = []

        def detect(_):
            nonlocal now
            starts.append(now)
            now += 0.05
            return [(0, 0, 32, 32)]

        async def advance(seconds):
            nonlocal now
            now += seconds

        self.models.boxes.side_effect = detect
        with patch("backend.capture.monotonic", side_effect=lambda: now), patch("backend.capture.sleep", advance):
            events = await self.exchange([jpeg()] * 3)
        self.assertEqual(self.select.await_args.args[1:], ("afew", "cpu"))
        self.assertEqual(events[0], {"type": "ready"})
        self.assertEqual([e["frameId"] for e in events[1:]], [1, 2, 3])
        self.assertEqual([e["time"] for e in events[1:]], [0, 0.05, 0.25])
        self.assertEqual([round(t - starts[0], 4) for t in starts], [0, 0.2, 0.4])
        for event in events[1:]:
            self.assertEqual(set(event), {"type", "frameId", "time", "faces"})
            self.assertEqual(event["faces"], [{"trackId": 1, "expression": "happiness", "box": [0, 0, 0.5, 0.5]}])

    async def test_reject_origin_and_invalid_settings_before_model_selection(self):
        self.assertEqual(await self.exchange(origin=b"http://localhost:5174"), [{"type": "close", "code": 1008}])
        for settings in (None, {}, dict(SETTINGS, url="private"), dict(SETTINGS, fps=True),
                         dict(SETTINGS, fps=31), dict(SETTINGS, fps=0), dict(SETTINGS, model="private")):
            with self.subTest(settings=settings):
                events = await self.exchange(settings=settings)
                self.assertEqual([event["type"] for event in events], ["error", "close"])
                self.assertNotIn("private", str(events))
        self.select.assert_not_awaited()

    async def test_invalid_jpeg_text_and_unexpected_second_frame_close_session(self):
        for packet, burst in ((b"broken", False), ("private", False), (jpeg(), True)):
            events = await self.exchange([packet], burst=burst)
            self.assertEqual([event["type"] for event in events], ["ready", "error", "close"])
            self.assertNotIn("private", str(events))

    async def test_model_load_and_inference_failure_are_terminal(self):
        self.select.side_effect = HTTPException(503, "Модель недоступна.")
        events = await self.exchange()
        self.assertEqual([event["type"] for event in events], ["error", "close"])
        self.select.side_effect = None
        self.models.scores.side_effect = RuntimeError("private")
        events = await self.exchange([jpeg()])
        self.assertEqual([event["type"] for event in events], ["ready", "error", "close"])
        self.assertNotIn("private", str(events))
        self.models.scores.assert_called_once()

    async def test_disconnect_during_inference_discards_late_result(self):
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = Event()

        def detect(_):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(2):
                raise TimeoutError("Не поступил сигнал завершения анализа")
            return []

        async def disconnect():
            await started.wait()
            loop.call_soon(release.set)

        self.models.boxes.side_effect = detect
        events = await self.exchange([jpeg()], during_read=disconnect)
        self.assertEqual(events, [{"type": "ready"}])
