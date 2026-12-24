import logging
import os
import shutil
import subprocess
from hashlib import file_digest
from threading import RLock
from time import monotonic
from typing import Literal

import onnxruntime as ort
import psutil

from .video import WINDOW_SECONDS, Models
from .weights import ADAPTED, DIRECTORY, EXPRESSIONS, MODELS, PORTRAIT, VGAF, YUNET, YUNET_EP


ModelId = Literal["afew", "vgaf", "afew-eyes", "afew-adapted", "afew-portrait", "afew-localizer",
                  "afew-portrait-eyes"]
Device = Literal["cpu", "gpu"]
CATALOG = {"afew": EXPRESSIONS, "vgaf": VGAF, "afew-eyes": EXPRESSIONS,
           "afew-adapted": ADAPTED, "afew-portrait": PORTRAIT, "afew-localizer": EXPRESSIONS,
           "afew-portrait-eyes": PORTRAIT}
GPU_PROVIDERS = ("CUDAExecutionProvider", "DmlExecutionProvider")
logger = logging.getLogger(__name__)


def detector_weight(model: ModelId) -> str:
    return YUNET_EP if model in ("afew-localizer", "afew-portrait-eyes") else YUNET


def geometry(model: ModelId) -> str:
    return "eyes" if model in ("afew-eyes", "afew-portrait-eyes", "afew-adapted") else "rect"


def available_models() -> list[str]:
    # Контрольные веса загружаются автоматически, локальные эксперименты устанавливают отдельно.
    return [model for model, weight in CATALOG.items()
            if all(MODELS[w][0] is not None or (DIRECTORY / w).is_file()
                   for w in (weight, detector_weight(model)))]


def expected_profile(model: ModelId, device: Device) -> dict:
    return dict(model=model, device=device, geometry=geometry(model), windowSeconds=WINDOW_SECONDS,
                detectorThreshold=0.75, sha256={name: MODELS[name][1] for name in (detector_weight(model), CATALOG[model])})


class RuntimeModels(Models):
    """Паспорт экземпляра сохраняется при загрузке и не зависит от следующего запроса."""

    def __init__(self, model: ModelId, device: Device, provider: str) -> None:
        weight = CATALOG[model]
        detector = detector_weight(model)
        super().__init__(weight, provider, detector=detector, geometry=geometry(model))
        hashes = {}
        for name in (detector, weight):
            with (DIRECTORY / name).open("rb") as source:
                hashes[name] = file_digest(source, "sha256").hexdigest()
        self.profile = dict(model=model, device=device, geometry=self.geometry, windowSeconds=WINDOW_SECONDS,
                            detectorThreshold=self.score_threshold, sha256=hashes)
        if self.profile != expected_profile(model, device):
            raise RuntimeError("При загрузке модели изменился профиль или контрольная сумма весов.")


class Runtime:
    def __init__(self) -> None:
        self.lock = RLock()
        self.sessions: dict[tuple[ModelId, Device], RuntimeModels] = {}
        self.gpu_provider: str | None = None
        self.gpu_checked = False
        self.smi = shutil.which("nvidia-smi")
        self.gpu_load: float | None = None
        self.last_sample = -10.0

    def probe_gpu(self) -> str | None:
        with self.lock:
            if self.gpu_checked:
                return self.gpu_provider
            providers = ort.get_available_providers()
            for provider in GPU_PROVIDERS:
                if provider not in providers:
                    continue
                try:
                    self.sessions["afew", "gpu"] = RuntimeModels("afew", "gpu", provider)
                except Exception:
                    logger.exception("Не удалось запустить модель на %s", provider)
                    continue
                self.gpu_provider = provider
                break
            self.gpu_checked = True
            return self.gpu_provider

    def get(self, model: ModelId, device: Device) -> RuntimeModels:
        with self.lock:
            provider = self.probe_gpu() if device == "gpu" else "CPUExecutionProvider"
            if not provider:
                raise RuntimeError("Графический ускоритель недоступен.")
            key = (model, device)
            if key not in self.sessions:
                self.sessions[key] = RuntimeModels(model, device, provider)
            return self.sessions[key]

    def status(self) -> dict:
        cpu = self.get("afew", "cpu").classifier.get_providers()[0]
        gpu = self.probe_gpu()
        cpu_load = psutil.cpu_percent(interval=0.1)
        now = monotonic()
        with self.lock:
            if self.smi and now - self.last_sample >= 2:
                self.last_sample = now
                try:
                    result = subprocess.run(
                        [self.smi, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, check=True, timeout=2,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    )
                    self.gpu_load = float(result.stdout.splitlines()[0].strip())
                except (OSError, subprocess.SubprocessError, IndexError, ValueError):
                    self.gpu_load = None
            return {"cpu": True, "cpuProvider": cpu, "gpu": gpu, "models": available_models(),
                    "cpuLoad": cpu_load, "gpuLoad": self.gpu_load}
