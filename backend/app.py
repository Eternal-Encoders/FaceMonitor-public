import json
import logging
from collections.abc import Callable, Generator
from contextlib import aclosing, asynccontextmanager
from time import monotonic_ns
from typing import Annotated

import av
from anyio import CancelScope, CapacityLimiter, create_task_group, fail_after, sleep, to_thread
from fastapi import FastAPI, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, HttpUrl, StrictBool, ValidationError

from .capture import CaptureError, CaptureSettings, receive_frames
from .runtime import Device, ModelId, Runtime, RuntimeModels
from .video import ANALYSIS_FPS, MAX_ANALYSIS_FPS, InvalidVideo, analyze_mjpeg, analyze_video


logger = logging.getLogger(__name__)


class RuntimeSelection(BaseModel):
    model: ModelId = "afew"
    device: Device = "cpu"


class MjpegSource(RuntimeSelection):
    url: HttpUrl
    fps: Annotated[int, Field(ge=1, le=MAX_ANALYSIS_FPS)] = ANALYSIS_FPS
    limit_preview: bool = True

    def camera_url(self) -> str:
        if self.url.username is not None or self.url.password is not None:
            raise HTTPException(422, "Введите адрес без имени пользователя и пароля.")
        return str(self.url)


class CameraSubscription(MjpegSource):
    previewOnly: StrictBool


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.runtime = Runtime()
    await to_thread.run_sync(app.state.runtime.get, "afew", "cpu")
    app.state.analysis_threads = CapacityLimiter(2)
    app.state.camera_threads = CapacityLimiter(20)
    yield


app = FastAPI(title="FaceMonitor", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, error: RequestValidationError):
    if request.url.path.endswith("/mjpeg"):
        return JSONResponse({"detail": "Проверьте параметры MJPEG-потока."}, status_code=422)
    return await request_validation_exception_handler(request, error)


def line(event: dict) -> str:
    if "profileNs" in event:
        profile = event["profileNs"]
        payload = {key: value for key, value in event.items() if key != "profileNs"}
        profile["serializeStart"] = monotonic_ns()
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        profile["serializeEnd"] = monotonic_ns()
        return body[:-1] + ',"profileNs":' + json.dumps(profile, separators=(",", ":")) + "}\n"
    return json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"


@app.get("/api/health")
async def health():
    return {"status": "ready"}


async def selected_models(request: Request | WebSocket, model: ModelId, device: Device) -> RuntimeModels:
    runtime: Runtime = request.app.state.runtime
    if device == "gpu" and not await to_thread.run_sync(runtime.probe_gpu):
        raise HTTPException(503, "Проверка GPU не прошла. Выберите CPU или проверьте установку ONNX Runtime и драйвер.")
    try:
        return await to_thread.run_sync(runtime.get, model, device)
    except Exception as error:
        logger.exception("Не удалось загрузить модель %s на %s", model, device)
        raise HTTPException(503, "Не удалось загрузить модель. Проверьте доступ к файлам весов и повторите попытку.") from error


@app.get("/api/runtime")
async def runtime_status(request: Request):
    return await to_thread.run_sync(request.app.state.runtime.status)


@app.post("/api/runtime/load")
async def load_runtime(request: Request, selection: RuntimeSelection):
    models = await selected_models(request, selection.model, selection.device)
    return {"provider": models.classifier.get_providers()[0], "profile": models.profile}


def stream_analysis(open_frames: Callable[[], Generator[dict, None, None]], limiter: CapacityLimiter,
                    media_error: str, *, reconnect: bool = False):
    async def events():
        retry_delay = 1
        while True:
            frames = open_frames()
            try:
                while (frame := await to_thread.run_sync(next, frames, None, limiter=limiter)) is not None:
                    if frame["type"] == "live_frame":
                        retry_delay = 1
                    yield line(frame)
                if not reconnect:
                    yield line({"type": "done"})
                    return
            except InvalidVideo as error:
                yield line({"type": "error", "message": str(error)})
                return
            except av.FFmpegError:
                if not reconnect:
                    yield line({"type": "error", "message": media_error})
                    return
            except Exception as error:
                logger.error("Video analysis failed (%s)", type(error).__name__)
                yield line({"type": "error", "message": "Не удалось завершить анализ видео."})
                return
            finally:
                with CancelScope(shield=True):
                    await to_thread.run_sync(frames.close)

            if retry_delay == 1:
                yield line({"type": "reconnecting"})
            await sleep(retry_delay)
            retry_delay = min(retry_delay * 2, 10)

    return StreamingResponse(events(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})


@app.post("/api/analysis/file")
async def analyze_file(request: Request, video: UploadFile, fps: Annotated[int, Query(ge=1, le=MAX_ANALYSIS_FPS)] = ANALYSIS_FPS,
                       model: ModelId = "afew", device: Device = "cpu"):
    if video.size == 0:
        raise HTTPException(422, "Выберите непустой MP4-файл.")

    models = await selected_models(request, model, device)
    return stream_analysis(lambda: analyze_video(video.file, models, fps), request.app.state.analysis_threads,
                           "Не удалось прочитать MP4-файл.")


async def camera_stream(request: Request | WebSocket, source: MjpegSource, preview_only: bool):
    url = source.camera_url()
    models = None if preview_only else await selected_models(request, source.model, source.device)
    return stream_analysis(lambda: analyze_mjpeg(url, models, source.fps, source.limit_preview),
                           request.app.state.camera_threads, "Сервис анализа не смог прочитать MJPEG-поток камеры.",
                           reconnect=True)


@app.post("/api/analysis/mjpeg")
async def analyze_camera(request: Request, source: MjpegSource):
    return await camera_stream(request, source, False)


@app.post("/api/preview/mjpeg")
async def preview_camera(request: Request, source: MjpegSource):
    return await camera_stream(request, source, True)


async def accept_local_socket(socket: WebSocket) -> bool:
    scheme = "https" if socket.scope["scheme"] == "wss" else "http"
    host = socket.headers.get("host")
    if not host or socket.headers.getlist("origin") != [f"{scheme}://{host}"]:
        await socket.close(code=1008)
        return False
    await socket.accept()
    return True


@app.websocket("/api/ws/capture")
async def capture_socket(socket: WebSocket):
    if not await accept_local_socket(socket):
        return
    try:
        try:
            with fail_after(5):
                message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                return
            settings = CaptureSettings.model_validate_json(message.get("text") or "")
            models = await selected_models(socket, settings.model, settings.device)
            await socket.send_json({"type": "ready"})
            await receive_frames(socket, models, settings.fps)
            return
        except (TimeoutError, ValidationError):
            detail = "За первые 5 секунд укажите частоту анализа, модель и устройство."
        except HTTPException as error:
            detail = error.detail
        except CaptureError as error:
            detail = str(error)
        await socket.send_json({"type": "error", "message": detail})
        await socket.close(code=1008)
    except WebSocketDisconnect:
        pass


@app.websocket("/api/ws/mjpeg")
async def camera_socket(socket: WebSocket):
    if not await accept_local_socket(socket):
        return
    try:
        with fail_after(5):
            message = await socket.receive()
        if message["type"] == "websocket.disconnect":
            return
        source = CameraSubscription.model_validate_json(message.get("text") or "")
        response = await camera_stream(socket, source, source.previewOnly)
    except (TimeoutError, ValueError, HTTPException) as error:
        detail = error.detail if isinstance(error, HTTPException) else "Проверьте параметры MJPEG-потока."
        try:
            await socket.send_text(line({"type": "error", "message": detail}))
            await socket.close(code=1008)
        except WebSocketDisconnect:
            pass
        return

    extra_request = False
    async with create_task_group() as tasks:
        async def watch_disconnect():
            # Подписка принимает один запрос. При отключении прерываем ожидание повтора.
            nonlocal extra_request
            extra_request = (await socket.receive())["type"] != "websocket.disconnect"
            tasks.cancel_scope.cancel()

        tasks.start_soon(watch_disconnect)
        try:
            async with aclosing(response.body_iterator) as events:
                async for event in events:
                    # Отмена ждёт конца синхронного next(). Полученный за это время кадр уже не нужен.
                    if tasks.cancel_scope.cancel_called:
                        break
                    await socket.send_text(event)
            if not tasks.cancel_scope.cancel_called:
                await socket.close()
        except WebSocketDisconnect:
            pass
        finally:
            tasks.cancel_scope.cancel()
    if extra_request:
        try:
            await socket.close(code=1008)
        except WebSocketDisconnect:
            pass
