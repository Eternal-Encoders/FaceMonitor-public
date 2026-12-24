"""Isolated backend for the OpenCV thread-count comparison."""
import json
import os
from importlib.metadata import version
from pathlib import Path
import sys
import cv2
import onnxruntime as ort
import uvicorn
from backend.video import parallelism

if __name__ == "__main__":
    threads = int(sys.argv[1])
    if threads:
        cv2.setNumThreads(threads)
    openvino = os.getenv("FM_OPENVINO") == "1"
    settings = dict(probe_version=3, pid=os.getpid(), opencv_threads=cv2.getNumThreads(),
                    batch_dml=os.getenv("FM_DML_BATCH") == "1", profile=os.getenv("FM_PROFILE") == "1",
                    openvino=openvino, openvino_version=version("openvino") if openvino else None,
                    cpu_slots=parallelism("FM_CPU_SLOTS", 2), ort_threads=parallelism("FM_ORT_THREADS", 2),
                    detectors=parallelism("FM_DETECTORS", 1), python=sys.version,
                    opencv=cv2.__version__, onnxruntime=ort.__version__,
                    packages={p: version(p) for p in ("av", "fastapi", "numpy", "uvicorn", "anyio",
                                                     "websockets", "psutil")})
    Path(sys.argv[2]).write_text(json.dumps(settings, indent=2), encoding="utf-8")
    uvicorn.run("backend.app:app", host="127.0.0.1", port=18002, log_level="error")
