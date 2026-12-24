import asyncio
import json
from threading import Event
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import av
from anyio import CapacityLimiter, fail_after

from .app import app, stream_analysis


class CameraSocketTest(IsolatedAsyncioTestCase):
    async def subscribe(self, config, origin=b"http://localhost:5173", *, disconnect=None):
        inbox = asyncio.Queue()
        inbox.put_nowait({"type": "websocket.connect"})
        inbox.put_nowait({"type": "websocket.receive", "text": json.dumps(config)})
        sent = []

        async def receive():
            if disconnect is not None and inbox.empty():
                await disconnect()
                return {"type": "websocket.disconnect", "code": 1000}
            return await inbox.get()

        async def send(message):
            sent.append(message)
            if message["type"] == "websocket.send":
                inbox.put_nowait({"type": "websocket.disconnect", "code": 1000})

        scope = {"type": "websocket", "scheme": "ws", "path": "/api/ws/mjpeg",
                 "query_string": b"", "headers": [(b"host", b"localhost:5173"), (b"origin", origin)]}
        with patch.object(app.state, "camera_threads", CapacityLimiter(1), create=True), fail_after(0.8):
            await app(scope, receive, send)
        return sent

    async def test_origin_and_sanitized_validation(self):
        denied = await self.subscribe({}, origin=b"http://localhost:5174")
        self.assertEqual(denied[0]["type"], "websocket.close")
        for url in ("invalid?secret", "http://secret:pwd@camera.invalid/"):
            sent = await self.subscribe({"url": url, "previewOnly": True})
            self.assertEqual(json.loads(sent[1]["text"])["type"], "error")
            self.assertNotIn("secret", str(sent))

    async def test_preview_disconnect_interrupts_retry(self):
        with patch("backend.app.analyze_mjpeg", return_value=(item for item in ())) as camera:
            sent = await self.subscribe({"url": "http://camera.invalid/", "previewOnly": True})
        self.assertEqual(json.loads(sent[1]["text"]), {"type": "reconnecting"})
        camera.assert_called_once_with("http://camera.invalid/", None, 5, True)

    async def test_disconnect_during_read_discards_frame_and_closes_generator(self):
        loop = asyncio.get_running_loop()
        reading = asyncio.Event()
        release = Event()
        stages = []

        def frames():
            try:
                loop.call_soon_threadsafe(reading.set)
                if not release.wait(2):
                    raise TimeoutError("Не поступил сигнал завершения чтения")
                stages.append("кадр")
                yield {"type": "live_frame", "analyzed": False}
            finally:
                stages.append("закрытие")

        async def disconnect():
            await reading.wait()
            # Чтение завершится только после обработки отключения в текущей задаче.
            loop.call_soon(release.set)

        with patch("backend.app.analyze_mjpeg", return_value=frames()) as camera:
            sent = await self.subscribe({"url": "http://camera.invalid/", "previewOnly": True},
                                        disconnect=disconnect)
        camera.assert_called_once()
        self.assertEqual(stages, ["кадр", "закрытие"])
        self.assertEqual([event["type"] for event in sent], ["websocket.accept"])

    async def test_analysis_disconnect_closes_camera(self):
        closed = []

        def frames():
            try:
                while True:
                    yield {"type": "live_frame", "analyzed": True}
            finally:
                closed.append(True)

        with patch("backend.app.selected_models", new_callable=AsyncMock) as models, \
                patch("backend.app.analyze_mjpeg", return_value=frames()) as camera:
            sent = await self.subscribe({"url": "http://camera.invalid/", "previewOnly": False})
        self.assertTrue(json.loads(sent[1]["text"])["analyzed"])
        camera.assert_called_once_with("http://camera.invalid/", models.return_value, 5, True)
        self.assertEqual(closed, [True])


class MjpegReconnectTest(IsolatedAsyncioTestCase):
    async def test_tries_again_after_eof_and_connection_failure(self):
        attempts = 0
        closed = []

        def camera_frames():
            nonlocal attempts
            attempts += 1
            try:
                if 2 <= attempts <= 6:
                    raise av.FFmpegError(1, "Camera unavailable")
                yield {"type": "live_frame", "attempt": attempts}
            finally:
                closed.append(attempts)

        response = stream_analysis(camera_frames, CapacityLimiter(1), "Camera unavailable", reconnect=True)
        events = response.body_iterator
        with patch("backend.app.sleep", new_callable=AsyncMock) as delay:
            try:
                received = [json.loads(await anext(events)) for _ in range(4)]
            finally:
                await events.aclose()

        self.assertEqual(received, [
            {"type": "live_frame", "attempt": 1},
            {"type": "reconnecting"},
            {"type": "live_frame", "attempt": 7},
            {"type": "reconnecting"},
        ])
        self.assertEqual([call.args[0] for call in delay.await_args_list], [1, 2, 4, 8, 10, 10])
        self.assertEqual(closed, list(range(1, 8)))
