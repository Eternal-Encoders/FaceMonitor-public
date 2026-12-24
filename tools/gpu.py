"""Системные показатели GPU для нагрузочного стенда."""
import ctypes
import os
import shutil
import subprocess
from collections import defaultdict
from contextlib import contextmanager


def nvidia_sample():
    try:
        data = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=2, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        gpu, vram = map(int, data.splitlines()[0].split(","))
        return gpu, vram, None
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None, None, None


def busiest_engine(rows):
    # PDH выдаёт отдельный счётчик на каждый процесс, адаптер и движок.
    engines = defaultdict(float)
    for name, value in rows:
        _, separator, engine = name.partition("_luid_")
        if separator:
            engines[engine] += value
    return min(100.0, max(engines.values())) if engines else None


class CounterValue(ctypes.Structure):
    _fields_ = [("status", ctypes.c_uint32), ("value", ctypes.c_double)]


class CounterItem(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar_p), ("data", CounterValue)]


def counter_values(pdh, handle):
    # PdhGetFormattedCounterArrayW с нулевым буфером сообщает размер в байтах.
    size, count = ctypes.c_uint32(), ctypes.c_uint32()
    args = handle, 0x0200 | 0x8000, ctypes.byref(size), ctypes.byref(count)  # DOUBLE | NOCAP100
    pdh.PdhGetFormattedCounterArrayW(*args, None)
    if not size.value:
        return []
    buffer = ctypes.create_string_buffer(size.value)
    if pdh.PdhGetFormattedCounterArrayW(*args, buffer):
        return []
    array = ctypes.cast(buffer, ctypes.POINTER(CounterItem))
    return [(item.name, item.data.value) for item in array[:count.value] if item.data.status in (0, 1)]


@contextmanager
def gpu_meter():
    if shutil.which("nvidia-smi"):
        yield "nvidia-smi, первая карта", nvidia_sample
        return
    if os.name == "nt":
        query = ctypes.c_void_p()
        try:
            pdh = ctypes.WinDLL("pdh.dll")
            counters = [ctypes.c_void_p() for _ in range(3)]
            paths = [r"\GPU Engine(*)\Utilization Percentage", r"\GPU Adapter Memory(*)\Dedicated Usage",
                     r"\GPU Adapter Memory(*)\Shared Usage"]
            if not pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)):
                for path, handle in zip(paths, counters):
                    pdh.PdhAddEnglishCounterW(query, path, 0, ctypes.byref(handle))
                pdh.PdhCollectQueryData(query)
        except (OSError, AttributeError):
            if query.value:
                pdh.PdhCloseQuery(query)
                query = ctypes.c_void_p()
        if query.value:
            def sample():
                if pdh.PdhCollectQueryData(query):
                    return None, None, None
                engine, dedicated, shared = (counter_values(pdh, c) if c.value else [] for c in counters)

                def mib(rows):
                    return sum(value for _, value in rows) / 2**20 if rows else None

                return busiest_engine(engine), mib(dedicated), mib(shared)

            try:
                yield "Windows PDH, самый занятый движок и сумма памяти всех адаптеров", sample
            finally:
                pdh.PdhCloseQuery(query)
            return
    yield "нет счётчиков GPU", lambda: (None, None, None)
