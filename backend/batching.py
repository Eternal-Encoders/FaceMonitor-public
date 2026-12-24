"""Coalesce concurrent face tensors for one synchronous classifier session."""
from collections.abc import Callable
from concurrent.futures import Future
from math import isfinite
from threading import TIMEOUT_MAX, Condition
from time import monotonic

import numpy as np


class Batcher:
    """One running batch and one collecting batch. Callers provide the threads."""

    def __init__(self, infer: Callable[[np.ndarray], np.ndarray],
                 max_faces: int = 16, wait_ms: float = 4):
        if not isinstance(max_faces, int) or max_faces < 1:
            raise ValueError("max_faces must be a positive integer")
        if not isfinite(wait_ms) or not 0 <= wait_ms < TIMEOUT_MAX * 1000:
            raise ValueError("wait_ms outside the supported timeout range")
        self._infer = infer
        self._limit = max_faces
        self._wait = wait_ms / 1000
        self._condition = Condition()
        self._pending: list[tuple[np.ndarray, Future[np.ndarray]]] = []
        self._count = 0
        self._running = False

    def run(self, x: np.ndarray) -> np.ndarray:
        """Return [N, classes] scores in input order. Input must remain stable until return."""
        if x.ndim != 4 or x.shape[1] != 3 or not x.size:
            raise ValueError("expected non-empty [N,3,H,W] input")
        if len(x) <= self._limit:
            return self._submit(x)
        parts = [self._submit(x[i:i + self._limit]) for i in range(0, len(x), self._limit)]
        return np.concatenate(parts)

    def _fits(self, x: np.ndarray) -> bool:
        if not self._pending:
            return True
        first = self._pending[0][0]
        return (self._count + len(x) <= self._limit and
                first.shape[1:] == x.shape[1:] and first.dtype == x.dtype)

    def _submit(self, x: np.ndarray) -> np.ndarray:
        result = Future()
        with self._condition:
            self._condition.wait_for(lambda: self._fits(x))
            leader = not self._pending
            self._pending.append((x, result))
            self._count += len(x)
            if self._count == self._limit:
                self._condition.notify_all()
            if leader:
                # The collection window overlaps the preceding inference.
                deadline = monotonic() + self._wait
                self._condition.wait_for(lambda: not self._running)
                self._condition.wait_for(lambda: self._count == self._limit,
                                         timeout=max(0.0, deadline - monotonic()))
                batch, self._pending = self._pending, []
                self._count = 0
                self._running = True
                self._condition.notify_all()

        if leader:
            try:
                inputs = x if len(batch) == 1 else np.concatenate([part for part, _ in batch])
                scores = self._infer(inputs)
                if scores.ndim != 2 or len(scores) != len(inputs):
                    raise ValueError("expected one score vector per face")
                offset = 0
                for part, future in batch:
                    future.set_result(scores[offset:offset + len(part)].copy())
                    offset += len(part)
            except BaseException as error:
                for _, future in batch:
                    if not future.done():
                        future.set_exception(error)
            finally:
                with self._condition:
                    self._running = False
                    self._condition.notify_all()
        return result.result()
