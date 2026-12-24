"""Run one dedicated loopback backend and replay source for the entire series."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen

from backend.runtime import CATALOG


def start(*args):
    return subprocess.Popen([sys.executable, "-B", "-m", *args],
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def run(root, configs, warmup, seconds, fault, threads):
    root.mkdir(parents=True, exist_ok=False)
    marker = Path(".local-data/pause-first")
    if marker.exists():
        raise FileExistsError(marker)
    services = []
    try:
        services.append(start("tools.replay"))
        services.append(start("tools.probe_server", str(threads), str(root / "server.json")))
        for _ in range(60):
            time.sleep(0.5)
            if any(s.poll() is not None for s in services):
                raise RuntimeError("Проверьте порты 8766 и 18002 и входные видео.")
            try:
                with urlopen("http://127.0.0.1:18002/api/health", timeout=1) as r:
                    if json.load(r)["status"] == "ready":
                        with urlopen("http://127.0.0.1:8766/1.mjpg", timeout=1) as stream:
                            if stream.read(7) == b"--frame":
                                break
            except OSError:
                continue
        else:
            raise TimeoutError("Не удалось запустить локальные сервисы.")
        for i, config in enumerate(configs, 1):
            model, device = config.rsplit("-", 1)
            out = root / f"{i:02}-{config}"
            print(out, flush=True)
            client = start("tools.load", "--out", str(out), "--model", model, "--device", device,
                           "--warmup", str(warmup), "--seconds", str(seconds), "--check-stand")
            try:
                if fault:
                    while client.poll() is None and not (out / "config.json").exists():
                        time.sleep(0.5)
                    time.sleep(0.2)
                    if not (out / "config.json").exists():
                        raise RuntimeError(f"Стенд не прошёл проверку перед прогревом {out}")
                    begin = json.loads((out / "config.json").read_text(encoding="utf-8"))["start_ns"]
                    target = begin + seconds * 500_000_000
                    while client.poll() is None and time.monotonic_ns() < target:
                        time.sleep(0.25)
                    if client.poll() is None:
                        marker.touch(exist_ok=False)
                        pause = time.monotonic_ns()
                        try:
                            time.sleep(5)
                        finally:
                            marker.unlink()
                        (out / "fault.json").write_text(json.dumps(dict(pause_ns=pause, resume_ns=time.monotonic_ns())))
                if client.wait() != 0:
                    raise RuntimeError(f"Не завершена проверка {out}.")
            finally:
                if client.poll() is None:
                    client.terminate()
                    client.wait()
            time.sleep(4)
    finally:
        for service in services:
            if service.poll() is None:
                service.terminate()
            service.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("configs", nargs="+", choices=[f"{model}-{device}" for model in CATALOG
                                                      for device in ("cpu", "gpu")])
    parser.add_argument("--warmup", type=int, default=120)
    parser.add_argument("--seconds", type=int, default=1800)
    parser.add_argument("--fault", action="store_true")
    parser.add_argument("--threads", type=int, default=0, help="Потоки OpenCV, 0 для настроек приложения")
    args = parser.parse_args()
    run(args.out, args.configs, args.warmup, args.seconds, args.fault, args.threads)
