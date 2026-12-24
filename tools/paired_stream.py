"""Сравнить POST MP4 и WebSocket MJPEG на тех же клипах RAVDESS без сохранения изображений."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import socket
import struct
import time
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from threading import Event, Thread
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener
from zipfile import ZipFile

import av
import cv2
import numpy as np
import onnxruntime as ort
import uvicorn
from websockets.sync.client import connect

from backend import matching, quality, weights
from backend.assignment import assignment
from backend.runtime import CATALOG, detector_weight
from backend.video import CLASSES, overlap
from tools import load, ravdess


LOCAL = "127.0.0.1"
HTTP = build_opener(ProxyHandler({}))
FPS = 10
JPEG_QUALITY = 85
MARKER = struct.Struct(">HH4sIIIQQ")
UNIT = dict(source="RAVDESS 02-01", unit="clip", sample="first_per_actor_and_role",
            vote="largest_face_per_analyzed_frame", tie_order=list(CLASSES), no_votes="miss")
# В старых журналах отсутствуют профиль и единица оценки.
E39_SCRIPT = "1a1594bde6227d1b1228f54f80ed70cbca23f28b45717fa28fd881ec58f0cc13"


def jsonl(rows):
    return "".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in rows).encode()


def table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@dataclass(frozen=True)
class Clip:
    actor: str
    role: str
    name: str
    archive: Path
    member: str
    sha256: str

    def read(self):
        with ZipFile(self.archive) as source:
            content = source.read(self.member)
        if hashlib.sha256(content).hexdigest() != self.sha256:
            raise ValueError(f"Изменились байты клипа {self.name} после сверки")
        return content


def select(data, actors):
    if len(set(actors)) != len(actors) or not any(set(actors) <= set(group) for group in ravdess.SPLITS.values()):
        raise ValueError("Нужны разные участники одной части выборки")
    seen = {}
    for actor in actors:
        path = data / f"actor{actor}.zip"
        clips, hashes, _ = ravdess.inspect_archive(path, actor, seen)
        for label, role in ravdess.LABELS.items():
            clip, member = next(pair for pair in clips if pair[0].split("-")[2] == label)
            yield Clip(actor, role, clip, path, member, hashes[clip])


def encode(content):
    frames = []
    with av.open(BytesIO(content)) as video:
        stream = video.streams.video[0]
        origin = (video.start_time or 0) / av.time_base
        rate = float(stream.average_rate)
        for i, frame in enumerate(video.decode(stream)):
            if frame.time is None:
                raise ValueError("Для сравнения нужна временная метка каждого кадра")
            pts = max(0, frame.time - origin)
            if int(pts * FPS + 1e-6) < len(frames):
                continue
            pixels = frame.to_ndarray(format="bgr24")
            if frame.rotation:
                pixels = np.rot90(pixels, round(frame.rotation / 90))
            ok, jpeg = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                raise ValueError("Не удалось закодировать кадр")
            frames.append((i, round(pts * 1e9), jpeg.tobytes()))
        if not frames:
            raise ValueError("Нет кадров для воспроизведения")
        info = dict(width=stream.width, height=stream.height, fps=rate, duration_s=pts + 1 / rate,
                    decoded=i + 1, jpeg_frames=len(frames), jpeg_bytes=sum(len(f[2]) for f in frames))
    return frames, info


def stamp(frame, connection, tick, now):
    index, pts, jpeg = frame
    header = MARKER.pack(0xffef, MARKER.size - 2, b"FM39", connection, tick, index, pts, now)
    return jpeg[:2] + header + jpeg[2:]


class Camera(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path not in self.server.requests:
            return self.send_error(404)
        attempts = self.server.requests[self.path]
        attempts.append(time.monotonic_ns())
        connection = len(attempts)
        fault = self.path == "/fault"
        if fault and connection not in (1, 3):
            return self.send_error(503)
        self.connection.settimeout(3)
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        frames = self.server.frames
        started = time.monotonic()
        tick = 0
        try:
            while self.path == "/peer" or tick < (12 if fault else len(frames)):
                # После небольшой паузы повреждённый JPEG гарантированно попадёт в новый слот анализа.
                broken = fault and connection == 1 and tick == 4
                if broken:
                    started += 0.3
                time.sleep(max(0, started + tick / FPS - time.monotonic()))
                jpeg = b"\xff\xd8\xff\xd9" if broken else stamp(
                    frames[tick % len(frames)], connection, tick, time.monotonic_ns())
                header = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
                self.wfile.write(header.encode("ascii") + jpeg + b"\r\n")
                tick += 1
        except (ConnectionError, TimeoutError):
            pass


@contextmanager
def services():
    with socket.socket() as sock, ThreadingHTTPServer((LOCAL, 0), Camera) as camera:
        sock.bind((LOCAL, 0))
        server = uvicorn.Server(uvicorn.Config("backend.app:app", access_log=False, log_level="error",
                                                timeout_graceful_shutdown=4))
        api = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        replay = Thread(target=camera.serve_forever, daemon=True)
        api.start()
        replay.start()
        try:
            deadline = time.monotonic() + 60
            while not server.started:
                if not api.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("Не удалось запустить сервис анализа")
                time.sleep(0.05)
            yield f"{LOCAL}:{sock.getsockname()[1]}", camera
        finally:
            server.should_exit = True
            camera.shutdown()
            replay.join()
            api.join(10)
            if api.is_alive():
                raise RuntimeError("Сервис не завершился вовремя")


def check_runtime(snapshot, report):
    selection = report.get("selection")
    if (not isinstance(selection, dict) or selection.get("model") not in CATALOG
            or selection.get("device") not in ravdess.PROVIDERS):
        raise ValueError("Неизвестная модель или устройство в настройках прогона")
    if not isinstance(snapshot, dict):
        raise ValueError("Отсутствует паспорт загруженного обработчика")
    load.check_profile(selection["model"], selection["device"], snapshot.get("profile"))
    if any(report["sha256"].get(k) != v for k, v in snapshot["profile"]["sha256"].items()):
        raise ValueError("Хеши файлов весов не соответствуют профилю загруженной модели")
    server = dict(openvino=report["env"]["FM_OPENVINO"] == "1",
                  openvino_version=report["versions"].get("openvino"))
    if snapshot.get("provider") not in load.providers_for(selection["device"], server):
        raise ValueError("Обработчик не соответствует устройству и настройкам сервера")


def runtime_snapshot(api, report):
    selection = report["selection"]
    request = Request(f"http://{api}/api/runtime/load", json.dumps(selection).encode(),
                      {"Content-Type": "application/json"})
    with HTTP.open(request, timeout=60) as response:
        loaded = json.load(response)
    check_runtime(loaded, report)
    return dict(provider=loaded["provider"], profile=loaded["profile"])


def sanitize(event, session):
    kind = event["type"]
    if kind in ("done", "skipped_frame", "reconnecting"):
        return dict(session=session, type=kind)
    if kind not in ("frame", "live_frame"):
        raise ValueError("Ошибка анализа или неизвестный ответ сервера")
    faces = [{key: face[key] for key in ("trackId", "expression", "box")} for face in event["faces"]]
    return dict(session=session, type=kind, time=event["time"], faces=faces,
                sourceFps=event["sourceFps"], analysisFps=event["analysisFps"])


def file_events(api, selection, clip, content):
    query = urlencode(dict(selection, fps=ravdess.FPS))
    body = (b'--FM39\r\nContent-Disposition: form-data; name="video"; filename="clip.mp4"\r\n'
            b'Content-Type: video/mp4\r\n\r\n' + content + b'\r\n--FM39--\r\n')
    request = Request(f"http://{api}/api/analysis/file?{query}", body,
                      {"Content-Type": "multipart/form-data; boundary=FM39"})
    with HTTP.open(request, timeout=30) as response:
        events = [sanitize(json.loads(line), clip) for line in response if line.strip()]
    if not events or events[-1]["type"] != "done":
        raise ValueError("Анализ записи не завершён")
    return events


def restore(event, session, frames, now):
    row = sanitize(event, session)
    row["client_ns"] = now
    if row["type"] == "live_frame":
        marker, size, magic, conn, tick, index, pts, emit = MARKER.unpack_from(b64decode(event["jpeg"]), 2)
        if (marker, size, magic) != (0xffef, MARKER.size - 2, b"FM39") or not emit <= event["receivedNs"] <= now:
            raise ValueError("Отсутствует маркер или нарушен порядок времени")
        loop, slot = divmod(tick, len(frames))
        if (index, pts) != frames[slot][:2]:
            raise ValueError("Неверная привязка кадра к исходнику")
        # В обычном сравнении одна подписка на один проход. Сбой и цикл разделяем по сессиям.
        if conn != 1 or loop:
            row["session"] = f"{session}-{conn}-{loop}"
        row.update(time=pts / 1e9, elapsed=event["time"], connection=conn, tick=tick, index=index,
                   analyzed=event["analyzed"], superseded=event["superseded"], emit_ns=emit,
                   received_ns=event["receivedNs"])
    return row


def live_events(api, camera, selection, session, path="/clip", stop=None, ready=None):
    settings = dict(selection, url=f"http://{LOCAL}:{camera.server_port}{path}", fps=ravdess.FPS,
                    limit_preview=path != "/clip", previewOnly=False)
    with connect(f"ws://{api}/api/ws/mjpeg", origin=f"http://{api}", proxy=None,
                 compression=None, max_size=4_000_000) as client:
        client.send(json.dumps(settings))
        events = []
        remaining = 2 if path == "/fault" else 1
        while stop is None or not stop.is_set():
            message = client.recv(timeout=8)
            now = time.monotonic_ns()
            row = restore(json.loads(message), session, camera.frames, now)
            events.append(row)
            if row["type"] == "reconnecting":
                remaining -= 1
                if not remaining:
                    break
            if ready is not None and row.get("analyzed"):
                ready.set()
        return events


def fault_test(api, camera, selection, out):
    camera.requests = {"/fault": [], "/peer": []}
    stop, ready = Event(), Event()
    with ThreadPoolExecutor(1) as pool:
        other = pool.submit(live_events, api, camera, selection, "peer", "/peer", stop, ready)
        try:
            if not ready.wait(8):
                raise TimeoutError("Не запущена вторая камера")
            events = live_events(api, camera, selection, "fault", "/fault")
            cancelled = time.monotonic_ns()
            time.sleep(1.5)
        finally:
            stop.set()
        peer = other.result()
    (out / "fault.jsonl").write_bytes(jsonl(events))
    (out / "peer.jsonl").write_bytes(jsonl(peer))
    attempts = camera.requests["/fault"]
    control = [row for row in events if row["type"] == "reconnecting"]
    damaged = [row for row in events if row["type"] == "skipped_frame"]
    resumed = next((row for row in events if row.get("connection") == 3), None)
    during = sum(control[0]["client_ns"] < row["client_ns"] < resumed["client_ns"] and row.get("analyzed", False)
                 for row in peer) if control and resumed else 0
    after = sum(row["client_ns"] > cancelled and row.get("analyzed", False) for row in peer)
    valid_after_damage = any(row.get("connection") == 1 and row.get("analyzed") and row["tick"] > 4
                             for row in events)
    passed = bool(len(attempts) == 3 and len(control) == 2 and len(damaged) == 1 and valid_after_damage
                  and resumed and resumed["tick"] == 0 and resumed["analyzed"] and during and after
                  and len(camera.requests["/peer"]) == 1)
    return dict(passed=passed, attempts_ns=attempts, skipped=len(damaged), reconnecting=len(control),
                analyzed_after_damage=valid_after_damage, first_after_reconnect=resumed,
                cancelled_ns=cancelled, observation_s=1.5, peer_during=during, peer_after=after)


def mark_agreement(clip, duration, mp4, mjpeg):
    """Согласие двух наборов прогнозов. Временная сетка служит только для выбора кадров."""
    grid = jsonl(dict(session=clip, time=t, faces=[]) for t in range(math.ceil(duration)))
    selected = []
    for events in (mp4, mjpeg):
        data = jsonl(events)
        times = matching.match(grid, data)["marks"]
        frames = matching.read_frames(data, False).get(clip, {})
        selected.append([(row["selected"], frames.get(row["selected"], [])) for row in times])
    for t, ((first, left), (second, right)) in enumerate(zip(*selected, strict=True)):
        scores = [[overlap(a["corners"], b["corners"]) for b in right] for a in left]
        pairs = assignment([[v if v >= matching.MIN_IOU - matching.IOU_TOLERANCE else 0 for v in row]
                            for row in scores])
        yield dict(session=clip, time=t, mp4_time=first, mjpeg_time=second, mp4_faces=len(left),
                   mjpeg_faces=len(right), paired=len(pairs),
                   same=sum(left[i]["expression"] == right[j]["expression"] for i, j in pairs.items()),
                   min_iou=min((scores[i][j] for i, j in pairs.items()), default=None))


def read_baseline(folder, clips, threads):
    """До декодирования сверяем состав, единицу оценки и оба ряда базовых ответов."""
    try:
        data = (folder / "summary.json").read_bytes()
        report = json.loads(data)
        predictions = verify_baseline(folder, report, clips, threads)
        info = dict(summary_sha256=hashlib.sha256(data).hexdigest(), selection=report["selection"],
                    provider=report["provider"], profile=report.get("profile"), legacy_e39="unit" not in report)
    except (OSError, KeyError, TypeError, AttributeError, csv.Error, json.JSONDecodeError) as error:
        raise ValueError("Нужен каталог paired_stream с полным summary.json, roles.csv, mp4.csv и mjpeg.csv") from error
    return info, predictions


def verify_baseline(folder, report, clips, threads):
    if report.get("unchanged") is not True:
        raise ValueError("У контрольного прогона нет подтверждения неизменности стенда")
    expected = dict(fps=ravdess.FPS, replay_fps=FPS, jpeg_quality=JPEG_QUALITY, opencv_threads=threads)
    for key, value in expected.items():
        if type(report.get(key)) is not int or report[key] != value:
            raise ValueError(f"Контрольный прогон несовместим по {key}, ожидалось {value}")
    legacy = report["sha256"].get("paired_stream.py") == E39_SCRIPT and not (
        {"unit", "profile", "runtime_after"} & report.keys())
    if not legacy:
        if report.get("unit") != UNIT:
            raise ValueError("Различаются единицы оценки или порядок голосования за роль")
        for snapshot in (report, report.get("runtime_after")):
            check_runtime(snapshot, report)
        if report["runtime_after"]["provider"] != report["provider"]:
            raise ValueError("Обработчик контрольного прогона сменился")
    truth = {c.name: (c.actor, c.role) for c in clips}
    roles = (folder / "roles.csv").read_bytes().replace(b"\r\n", b"\n")
    if (sorted(report["actors"]) != sorted({c.actor for c in clips})
            or report["clips"].keys() != truth.keys() or quality.read_rows(roles, True) != truth):
        raise ValueError("Не совпадают участники, состав клипов или метки ролей")
    for c in clips:
        if report["clips"][c.name].get("sha256") != c.sha256:
            raise ValueError(f"У контрольного прогона отличается SHA-256 клипа {c.name}")
    predictions = {}
    for mode in ("mp4", "mjpeg"):
        values = (folder / f"{mode}.csv").read_bytes().replace(b"\r\n", b"\n")
        metrics = report["clip_roles"][mode]
        if (quality.read_rows(values, False).keys() != truth.keys()
                or metrics["predictions_sha256"] != hashlib.sha256(values).hexdigest()
                or metrics["reference_sha256"] != hashlib.sha256(roles).hexdigest()):
            raise ValueError(f"Состав или SHA-256 контрольных таблиц {mode} расходится с отчётом")
        predictions[mode] = values
    return predictions


def paired_results(truth, candidate, baseline, metrics):
    """Интервалы считаются перевыборкой людей. Для одного человека приводим только счётчики."""
    by_actor = {}
    control, current = (quality.read_rows(data, False) for data in (baseline, candidate))
    for clip, (actor, role) in quality.read_rows(truth, True).items():
        row = by_actor.setdefault(actor, dict(clips=0, baseline_correct=0, candidate_correct=0,
                                             gained_roles=[], lost_roles=[], changed_votes={},
                                             equal_votes_including_misses=0))
        before, after = control[clip] == role, current[clip] == role
        row["clips"] += 1
        row["baseline_correct"] += before
        row["candidate_correct"] += after
        if control[clip] == current[clip]:
            row["equal_votes_including_misses"] += 1
        else:
            row["changed_votes"][role] = dict(baseline=control[clip], candidate=current[clip])
        if before != after:
            row["gained_roles" if after else "lost_roles"].append(role)
    totals = {key: sum(row[key] for row in by_actor.values())
              for key in ("clips", "baseline_correct", "candidate_correct", "equal_votes_including_misses")}
    return dict(difference="candidate_minus_baseline", totals=totals, by_actor=by_actor,
                bootstrap=metrics["bootstrap"], baseline_sha256=metrics["baseline_sha256"],
                expressions=metrics["expressions"]["candidate_minus_baseline"],
                tones=metrics["tones"]["candidate_minus_baseline"])


def summarize(out, rows, marks, baseline=None):
    table(out / "marks.csv", marks)
    table(out / "clips.csv", rows)
    reference = ["id,participant,expression"]
    predictions = {mode: ["id,expression"] for mode in ("mp4", "mjpeg")}
    for row in rows:
        if row["mode"] == "mp4":
            reference.append(f"{row['clip']},{row['actor']},{row['actual']}")
        predictions[row["mode"]].append(f"{row['clip']},{row['predicted']}")
    truth = "\n".join(reference).encode()
    (out / "roles.csv").write_bytes(truth)
    results, comparisons = {}, {}
    for mode, lines in predictions.items():
        guesses = "\n".join(lines).encode()
        (out / f"{mode}.csv").write_bytes(guesses)
        file_votes = (out / "mp4.csv").read_bytes() if mode == "mjpeg" else None
        metrics = quality.evaluate(truth, guesses, baseline=file_votes)
        if file_votes is not None:
            metrics["versus_mp4"] = paired_results(truth, guesses, file_votes, metrics)
        if baseline is not None:
            control = baseline[1][mode]
            paired = quality.evaluate(truth, guesses, baseline=control)
            comparisons[mode] = paired_results(truth, guesses, control, paired)
        subset = [r for r in rows if r["mode"] == mode]
        metrics["by_actor"] = {}
        for actor in sorted({r["actor"] for r in subset}):
            part = [r for r in subset if r["actor"] == actor]
            metrics["by_actor"][actor] = dict(clips=len(part), correct=sum(r["actual"] == r["predicted"] for r in part))
        metrics["samples"] = sum(r["samples"] for r in subset)
        metrics["with_face"] = sum(r["with_face"] for r in subset)
        results[mode] = metrics
    agreement = results["mjpeg"]["versus_mp4"]["totals"]["equal_votes_including_misses"]
    report = dict(clip_roles=results, equal_clip_votes_including_misses=agreement, marks=len(marks),
                  paired_faces=sum(r["paired"] for r in marks), agreement=sum(r["same"] for r in marks),
                  missing_marks={m: sum(r[m + "_time"] is None for r in marks) for m in predictions})
    if baseline is not None:
        report["comparison"] = dict(baseline=baseline[0], **comparisons)
    return report


def run(args):
    start = time.monotonic()
    if not 1 <= args.threads <= 64:
        raise ValueError("Число потоков OpenCV должно быть от 1 до 64")
    cv2.setNumThreads(args.threads)
    if cv2.getNumThreads() != args.threads:
        raise ValueError("OpenCV не применил запрошенное число потоков")
    out = args.out
    if out.exists():
        raise FileExistsError("Укажите новый каталог для результатов")
    clips = list(select(args.data, args.actors))
    baseline = read_baseline(args.baseline, clips, args.threads) if args.baseline else None
    out.mkdir(parents=True)
    selection = dict(model=args.model, device=args.device)
    files = [Path(__file__), Path(ravdess.__file__), Path(load.__file__)]
    files += [p for p in Path("backend").glob("*.py") if not p.name.startswith("test_")]
    files += [weights.ensure_weight(w) for w in (detector_weight(args.model), CATALOG[args.model])]
    packages = ["av", "fastapi", "numpy", "uvicorn", "websockets"]
    if os.getenv("FM_OPENVINO") == "1":
        packages.append("openvino")
    report = dict(start_utc=datetime.now(timezone.utc).isoformat(), selection=selection, unit=UNIT,
                  scope="Метка роли относится к ролику. На отметках 1 Гц измеряется только согласие двух путей.",
                  sha256={p.name: ravdess.digest(p) for p in files}, actors=args.actors,
                  md5={a: ravdess.MD5[a] for a in args.actors}, fps=ravdess.FPS, replay_fps=FPS,
                  jpeg_quality=JPEG_QUALITY, python=platform.python_version(), opencv=cv2.__version__,
                  opencv_threads=cv2.getNumThreads(), ort=ort.__version__, versions={p: version(p) for p in packages},
                  env={k: os.getenv(k) for k in ("FM_OPENVINO", "FM_CPU_SLOTS", "FM_DETECTORS", "FM_PROFILE",
                                                "FM_ORT_THREADS", "FM_DML_BATCH")}, clips={})
    rows, marks = [], []
    with services() as (api, camera), (out / "mp4.jsonl").open("xb") as mp4, (out / "mjpeg.jsonl").open("xb") as mjpeg:
        before = runtime_snapshot(api, report)
        report.update(before)
        (out / "config.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        for source in clips:
            actor, role, clip, content = source.actor, source.role, source.name, source.read()
            camera.frames, info = encode(content)
            camera.requests = {"/clip": []}
            file = file_events(api, selection, clip, content)
            mp4.write(jsonl(file))
            mp4.flush()
            live = live_events(api, camera, selection, clip)
            mjpeg.write(jsonl(live))
            mjpeg.flush()
            if len(camera.requests["/clip"]) != 1:
                raise ValueError("При сравнении клипа ожидалось одно подключение")
            marks.extend(mark_agreement(clip, info["duration_s"], file, live))
            for mode, events in (("mp4", file), ("mjpeg", live)):
                analyzed = [e for e in events if e["type"] == "frame" or e.get("analyzed")]
                rows.append(dict(mode=mode, actor=actor, clip=clip, actual=role, **ravdess.score_clip(analyzed)))
            delivered = [e for e in live if e["type"] == "live_frame"]
            info.update(sha256=source.sha256, received=len(delivered),
                        superseded=delivered[-1]["superseded"] if delivered else None,
                        skipped=sum(e["type"] == "skipped_frame" for e in live))
            report["clips"][clip] = info
            print(clip, rows[-2]["samples"], rows[-1]["samples"], flush=True)
        report.update(summarize(out, rows, marks, baseline))
        report["fault_clip"] = clip
        report["fault"] = fault_test(api, camera, selection, out)
        report["runtime_after"] = runtime_snapshot(api, report)
        if report["runtime_after"] != before or cv2.getNumThreads() != args.threads:
            raise ValueError("Изменился профиль, обработчик или число потоков OpenCV во время прогона")
    report["duration_s"] = time.monotonic() - start
    report["unchanged"] = report["sha256"] == {p.name: ravdess.digest(p) for p in files}
    (out / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
                                      encoding="utf-8")
    if not report["unchanged"]:
        raise RuntimeError("Изменились файлы стенда во время сравнения")
    if not report["fault"]["passed"]:
        raise RuntimeError("Проверка обрыва не пройдена")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path(".local-data"))
    parser.add_argument("--actors", nargs="+", choices=ravdess.MD5, default=ravdess.SPLITS["pilot"])
    parser.add_argument("--model", choices=CATALOG, default="afew")
    parser.add_argument("--device", choices=ravdess.PROVIDERS, default="cpu")
    parser.add_argument("--threads", type=int, default=1, help="Число потоков OpenCV, по умолчанию 1")
    parser.add_argument("--baseline", type=Path, help="Каталог контрольного прогона на тех же клипах")
    return parser.parse_args(argv)


if __name__ == "__main__":
    try:
        run(arguments())
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, csv.Error) as error:
        raise SystemExit(f"Сравнение прервано. Проверьте конфигурацию и входные таблицы. {error}") from error
