"""Local 10 Hz MJPEG replay, looping two public clips at staggered offsets."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import struct
import time

import cv2


def preload(path, width=320):
    source = cv2.VideoCapture(str(path))
    rate = source.get(cv2.CAP_PROP_FPS)
    frames = []
    index = 0
    try:
        while source.grab():
            if index * 10 >= len(frames) * rate:
                ok, frame = source.retrieve()
                if not ok:
                    raise ValueError(path)
                height = round(width * frame.shape[0] / frame.shape[1])
                pixels = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                frames.append(cv2.imencode('.jpg', pixels, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
            index += 1
    finally:
        source.release()
    if not frames:
        raise ValueError(path)
    return frames


class Replay(ThreadingHTTPServer):
    request_queue_size = 64


class Camera(BaseHTTPRequestHandler):
    def do_GET(self):
        match = re.fullmatch(r"/([1-9]|1[0-9]|20)\.mjpg", self.path)
        if not match:
            return self.send_error(404)
        number = int(match[1]) - 1
        clip = self.server.clips[number % 2]
        start = (number // 2) * len(clip) // 10
        self.connection.settimeout(3)
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        origin = time.monotonic()
        connection = time.monotonic_ns()
        tick = 0
        try:
            while number or not Path(".local-data/pause-first").exists():
                jpeg = clip[(start + tick) % len(clip)]
                # JPEG APP15 carries a test clock outside the compressed image.
                marker = struct.pack(">HH4sQQQ", 0xffef, 30, b"FM01", connection, tick, time.monotonic_ns())
                jpeg = jpeg[:2] + marker + jpeg[2:]
                header = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
                self.wfile.write(header.encode("ascii") + jpeg + b"\r\n")
                tick += 1
                time.sleep(max(0, origin + tick / 10 - time.monotonic()))
                tick = max(tick, int((time.monotonic() - origin) * 10))
        except (ConnectionError, TimeoutError):
            return


if __name__ == "__main__":
    with Replay(("127.0.0.1", 8766), Camera) as server:
        server.clips = [preload(Path(".local-data") / name) for name in ("faceocc2.webm", "pair.mp4")]
        print([len(clip) for clip in server.clips], flush=True)
        server.serve_forever()
