"""Loopback MJPEG load probe. Only run with the backend on the same host clock."""
import argparse
import base64
import struct
import asyncio
import csv
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path
from time import monotonic_ns
from urllib.request import Request, urlopen

import numpy as np
import psutil
from websockets.asyncio.client import connect

from tools.gpu import gpu_meter


NS = 1_000_000_000
API = "127.0.0.1:18002"
STAGES = ("queue", "decode", "detect", "track", "classify", "prepare", "serialize", "deliver")
WAIT = ("detectorWait", "classifierWait")
STAGE_COLUMNS = tuple(f"{name}_ns" for name in (*STAGES, *WAIT))


def stats(values):
    if not values:
        return None
    return dict(zip(("p50", "p95", "p99"), np.percentile(values, [50, 95, 99]).tolist()))


def providers_for(device, server):
    from backend.runtime import GPU_PROVIDERS

    if device == "gpu":
        return GPU_PROVIDERS
    if server.get("openvino"):
        if not server.get("openvino_version"):
            raise ValueError("Для OpenVINO требуется версия пакета на сервере")
        return ("OpenVINO-CPU",)
    return ("CPUExecutionProvider",)


def pinned_inputs(model_id):
    from backend.runtime import CATALOG, detector_weight
    from backend.weights import DIRECTORY, MODELS
    from tools.inputs import INPUTS

    weights = {DIRECTORY / name: MODELS[name][1] for name in (detector_weight(model_id), CATALOG[model_id])}
    videos = {Path(".local-data") / name: INPUTS[name][1] for name in ("faceocc2.webm", "pair.mp4")}
    return weights | videos


def check_profile(model, device, profile):
    from backend.runtime import expected_profile

    # В Python True равно 1.0, но логический флаг не может задавать окно сглаживания.
    expected = expected_profile(model, device)
    if json.dumps(profile, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True):
        raise ValueError(f"Профиль загруженной модели не соответствует настройкам {model} на {device}")


def stand_snapshot(args):
    """Проверить реальную загрузку модели до прогрева и после окна наблюдения."""
    from backend.runtime import CATALOG, detector_weight

    selection = json.dumps(dict(model=args.model, device=args.device)).encode()
    request = Request(f"http://{API}/api/runtime/load", data=selection, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        loaded = json.load(response)
    provider = loaded["provider"]
    profile = loaded.get("profile")
    check_profile(args.model, args.device, profile)
    server = json.loads((args.out.parent / "server.json").read_text(encoding="utf-8"))
    if provider not in providers_for(args.device, server):
        raise ValueError(f"Устройство {args.device} не соответствует провайдеру {provider}")
    checked = pinned_inputs(args.model)
    code = [p for p in Path("backend").glob("*.py") if not p.name.startswith("test_")]
    code += [Path("tools") / f"{name}.py" for name in ("replay", "series", "load", "probe_server", "gpu", "assess")]
    hashes = {}
    for path in [*checked, *code]:
        with path.open("rb") as source:
            digest = file_digest(source, "sha256").hexdigest()
        if path in checked and digest != checked[path]:
            raise ValueError(f"Отличается SHA-256 файла {path.name}")
        hashes[path.name if path in checked else path.as_posix()] = digest
    return dict(provider=provider, profile=profile, model_file=CATALOG[args.model],
                detector_file=detector_weight(args.model), sha256=hashes, server=server)


def stage_times(event, now):
    profile = event["profileNs"]
    stamps = [event["receivedNs"], profile["decodeStart"], profile["detectStart"], profile["detectEnd"],
              profile["classifyStart"], profile["classifyEnd"], profile["serializeStart"], profile["serializeEnd"], now]
    durations = [right - left for left, right in zip(stamps, stamps[1:])]
    waits = [profile[name] for name in WAIT]
    if (min(durations) < 0 or not 0 <= waits[0] <= durations[2] or not 0 <= waits[1] <= durations[4]):
        raise ValueError("Нарушена хронология анализа кадра")
    return durations + waits


async def resources(out, begin, end, gpu_sample):
    samples = []
    with (out / "resources.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        fields = ["cpu_pct", "ram_used_mib", "gpu0_pct", "vram0_mib", "gpu_shared_mib"]
        writer.writerow(["client_ns", *fields])
        psutil.cpu_percent()
        while monotonic_ns() < end:
            await asyncio.sleep(1)
            gpu, vram, shared = await asyncio.to_thread(gpu_sample)
            now = monotonic_ns()
            row = [psutil.cpu_percent(), psutil.virtual_memory().used / 2**20, gpu, vram, shared]
            writer.writerow([now, *row])
            file.flush()
            if begin <= now < end:
                samples.append(row)
    return {name: stats([s[i] for s in samples if s[i] is not None]) for i, name in enumerate(fields)}


async def channel(index, args, begin, end, profile):
    request = dict(url=f"http://127.0.0.1:8766/{index}.mjpg", previewOnly=False,
                   fps=args.fps, model=args.model, device=args.device, limit_preview=args.limit_preview)
    counters = Counter()
    latency = []
    age = []
    last_tick = {}
    previous = begin
    max_gap = 0
    total_bytes = faces = with_faces = 0
    failure = None
    with (args.out / f"camera-{index:02}.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["client_ns", "received_ns", "type", "analyzed", "faces", "payload_bytes",
                         "connection", "tick", "emit_ns", "superseded", *(STAGE_COLUMNS if profile else ())])
        try:
            async with asyncio.timeout(max(0, (end - monotonic_ns()) / NS)):
                async with connect(f"ws://{API}/api/ws/mjpeg", origin=f"http://{API}", proxy=None,
                                   close_timeout=1, max_size=16 * 1024**2) as ws:
                    await ws.send(json.dumps(request))
                    while True:
                        raw = await ws.recv(decode=False)
                        now = monotonic_ns()
                        if now >= end:
                            break
                        event = json.loads(raw)
                        kind = event["type"]
                        stamp = event.get("receivedNs")
                        analyzed = kind == "live_frame" and event.get("analyzed") is True
                        n = len(event.get("faces", []))
                        connection = tick = emitted = None
                        if kind == "live_frame":
                            prefix = base64.b64decode(event["jpeg"][:48])
                            if prefix[:10] != b"\xff\xd8\xff\xef\x00\x1eFM01":
                                raise ValueError("Missing replay clock")
                            connection, tick, emitted = struct.unpack_from(">QQQ", prefix, 10)
                        stages = []
                        if profile:
                            stages = stage_times(event, now) if analyzed else [None] * len(STAGE_COLUMNS)
                        writer.writerow([now, stamp, kind, int(analyzed), n, len(raw), connection, tick, emitted,
                                         event.get("superseded"), *stages])
                        if kind == "reconnecting" or (analyzed and counters["analyzed"] % 50 == 0):
                            file.flush()
                        if now >= begin:
                            total_bytes += len(raw)
                            counters[kind] += 1
                            if tick is not None and not args.limit_preview:
                                if connection in last_tick:
                                    counters["tick_gaps"] += max(0, tick-last_tick[connection]-1)
                                last_tick[connection] = tick
                            if analyzed:
                                age.append((now-emitted)/1e6)
                                counters["analyzed"] += 1
                                max_gap = max(max_gap, now - previous)
                                previous = now
                                faces += n
                                with_faces += int(n > 0)
                                if isinstance(stamp, int) and 0 < stamp <= now:
                                    latency.append((now - stamp) / 1e6)
                        if kind == "error":
                            failure = "server_error"
                            break
        except TimeoutError:
            if monotonic_ns() < end:
                failure = "timeout"
        except Exception as exc:
            failure = type(exc).__name__
        if failure:
            print(f"camera {index}: {failure}", flush=True)
    count = counters["analyzed"]
    return dict(camera=index, frames=count, fps=count / args.seconds, faces=faces,
                frames_with_faces=with_faces, payload_bytes=total_bytes, events=dict(counters),
                max_gap_ms=max(max_gap, end - previous) / 1e6, latency_ms=stats(latency),
                age_ms=stats(age), missing_stamps=count - len(latency), failure=failure)


async def run(args, meter, gpu_sample):
    args.out.mkdir(parents=True, exist_ok=False)
    stand = stand_snapshot(args) if args.check_stand else None
    profile = bool(stand and stand["server"]["profile"])
    begin = monotonic_ns() + args.warmup * NS
    end = begin + args.seconds * NS
    config = dict(vars(args), out=str(args.out), start_ns=begin, end_ns=end,
                  launch_utc=datetime.now(timezone.utc).isoformat(), host=platform.platform(),
                  latency="backend receivedNs to client recv, age from replay emit, analyzed only, same host",
                  bytes="all decoded WebSocket messages, before JSON parsing",
                  resources=f"Система, {meter}, примерно раз в секунду", stand=stand)
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"warming up {args.warmup}s, measuring {args.seconds}s", flush=True)
    system, *channels = await asyncio.gather(resources(args.out, begin, end, gpu_sample),
                                           *(channel(i, args, begin, end, profile) for i in range(1, args.channels + 1)))
    worst = min(channels, key=lambda row: row["fps"])
    after = stand_snapshot(args) if args.check_stand else None
    result = dict(config=config, stand_after=after, resources=system, channels=channels, worst_camera=worst["camera"],
                  worst_fps=worst["fps"], total_frames=sum(c["frames"] for c in channels),
                  total_faces=sum(c["faces"] for c in channels),
                  payload_mbps=sum(c["payload_bytes"] for c in channels) * 8 / 1e6 / args.seconds)
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    if stand != after:
        raise ValueError("Во время испытания изменились код, веса, входные данные, провайдер или настройки")
    print(json.dumps(worst), flush=True)
    return int(any(c["failure"] or not c["frames"] or c["missing_stamps"] for c in channels))


if __name__ == "__main__":
    from backend.runtime import CATALOG

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=CATALOG, default="afew")
    parser.add_argument("--check-stand", action="store_true", help="Сверить веса, провайдер и стенд tools.series")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--seconds", type=int, default=1800)
    parser.add_argument("--warmup", type=int, default=120)
    parser.add_argument("--channels", type=int, choices=range(1, 21), default=20)
    parser.add_argument("--fps", type=int, choices=range(1, 31), default=5)
    parser.add_argument("--limit-preview", action="store_true")
    options = parser.parse_args()
    if options.warmup < 0 or options.seconds < 1:
        parser.error("Use --seconds >= 1 and --warmup >= 0")
    with gpu_meter() as (meter, sample):
        raise SystemExit(asyncio.run(run(options, meter, sample)))
