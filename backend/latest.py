"""Drain live MJPEG continuously, keeping a single unconsumed packet."""
from collections import deque
from collections.abc import Generator
from threading import Condition, Event, Thread
from time import monotonic_ns

import av


RATE_WINDOW_SECONDS = 2.0


def incoming_fps(arrivals: deque[float], time: float) -> float | None:
    arrivals.append(time)
    while len(arrivals) > 2 and time - arrivals[1] >= RATE_WINDOW_SECONDS:
        arrivals.popleft()
    span = time - arrivals[0]
    return round((len(arrivals) - 1) / span, 2) if span >= 0.75 else None


def latest_packets(url: str, options: dict[str, str]) -> Generator[tuple[bytes, int, float, float | None, int]]:
    """Yield JPEG, arrival ns, elapsed seconds, input FPS and superseded packets."""

    ready = Condition()
    stop = Event()
    pending = None
    skipped = 0
    done = False
    failure = None

    def read():
        nonlocal pending, skipped, done, failure
        arrivals = deque(maxlen=1024)
        try:
            with av.open(url, format="mpjpeg", timeout=(4, 3), options=options) as container:
                origin = monotonic_ns()
                for packet in container.demux(video=0):
                    stamp = monotonic_ns()
                    if stop.is_set():
                        break
                    if not packet.size:
                        continue
                    elapsed = (stamp - origin) / 1_000_000_000
                    item = bytes(packet), stamp, elapsed, incoming_fps(arrivals, elapsed)
                    with ready:
                        if pending is not None:
                            skipped += 1
                        pending = item
                        ready.notify()
                    if stop.is_set():
                        break
        except Exception as exc:
            failure = exc
        finally:
            with ready:
                done = True
                ready.notify()

    worker = Thread(target=read, name="mjpeg-reader", daemon=True)
    worker.start()
    try:
        while True:
            with ready:
                ready.wait_for(lambda: pending is not None or done)
                if pending is None:
                    if failure is not None:
                        raise failure
                    return
                result = (*pending, skipped)
                pending = None
                skipped = 0
            yield result
    finally:
        # PyAV objects belong exclusively to the reader. A read in progress
        # finishes on data or timeout before the reader closes its container.
        stop.set()
        worker.join()
