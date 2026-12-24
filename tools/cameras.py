"""Local synthetic MJPEG cameras. Run with python tools/cameras.py."""
import re
import os
from pathlib import Path
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np


class Cameras(ThreadingHTTPServer):
    request_queue_size = 64


class Camera(BaseHTTPRequestHandler):
    def do_GET(self):
        match = re.fullmatch(r"/([0-9]{1,3})\.mjpg", self.path)
        if not match:
            self.send_error(404)
            return
        number = match[1]
        marker = os.getenv("FM_PAUSE_FIRST")
        def paused():
            return number == "1" and marker and Path(marker).exists()
        if paused():
            self.send_error(503)
            return
        background = tuple(32 + int(number) * k % 84 for k in (47, 31, 17))
        image = np.empty((180, 320, 3), dtype=np.uint8)
        self.connection.settimeout(3)
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        deadline = time.monotonic()
        try:
            while not paused():
                image[:] = background
                stamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                for label, scale, y, thickness in [(number, 2.4, 102, 4), (stamp, 0.65, 145, 1)]:
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    width = cv2.getTextSize(label, font, scale, thickness)[0][0]
                    cv2.putText(image, label, ((320 - width) // 2, y), font, scale,
                                (255, 255, 255), thickness, cv2.LINE_AA)
                jpeg = cv2.imencode(".jpg", image)[1].tobytes()
                header = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
                self.wfile.write(header.encode("ascii") + jpeg + b"\r\n")
                deadline = max(deadline + 0.1, time.monotonic())
                time.sleep(max(0, deadline - time.monotonic()))
        except (ConnectionError, TimeoutError):
            return


if __name__ == "__main__":
    with Cameras(("127.0.0.1", 8765), Camera) as server:
        print("http://127.0.0.1:8765/1.mjpg  (320x180, 10 FPS)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
