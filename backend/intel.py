"""Опциональное исполнение исходных весов ONNX на CPU с OpenVINO."""
from pathlib import Path
from queue import LifoQueue

import numpy as np


class IntelClassifier:
    def __init__(self, path: Path, slots: int):
        import openvino as ov

        core = ov.Core()
        model = core.read_model(str(path))
        self.name = model.input().get_any_name()
        shape = model.input().get_partial_shape()
        self.size = shape[3].get_length()
        model.reshape([1, 3, self.size, self.size])
        compiled = core.compile_model(model, "CPU", {
            "INFERENCE_PRECISION_HINT": "f32",
            "NUM_STREAMS": str(slots),
            "INFERENCE_NUM_THREADS": slots,
        })
        self.requests = LifoQueue()
        for _ in range(slots):
            self.requests.put(compiled.create_infer_request())

    def get_providers(self):
        return ["OpenVINO-CPU"]

    def run(self, outputs, feed):
        # Каждый запрос владеет своим буфером. Копируем выход до возврата запроса.
        request = self.requests.get()
        try:
            scores = [request.infer([face[None]], share_outputs=False)[0] for face in feed[self.name]]
            return [np.concatenate(scores)]
        finally:
            self.requests.put(request)


if __name__ == "__main__":
    import os

    import cv2
    import uvicorn

    # Настройки измеренного на i7-12700K режима действуют только в этом процессе.
    os.environ.update(FM_OPENVINO="1", FM_CPU_SLOTS="6", FM_DETECTORS="4", FM_ORT_THREADS="1",
                      FM_DML_BATCH="0", FM_PROFILE="1")
    cv2.setNumThreads(2)
    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, timeout_graceful_shutdown=3)
