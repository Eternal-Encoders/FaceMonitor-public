from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
from time import sleep
from unittest import TestCase

import numpy as np

from .batching import Batcher


def faces(*values, side=2):
    return np.broadcast_to(np.array(values, np.float32)[:, None, None, None],
                           (len(values), 3, side, side))


def predict(x):
    return x[:, :2, 0, 0].copy()


def concurrent_calls(batcher, inputs):
    start = Barrier(len(inputs), timeout=5)

    def call(x):
        start.wait()
        return batcher.run(x)

    with ThreadPoolExecutor(max_workers=len(inputs)) as pool:
        jobs = [pool.submit(call, x) for x in inputs]
        return [job.result(timeout=5) for job in jobs]


class BatcherTest(TestCase):
    def test_merge_and_split_preserve_source_and_face_order(self):
        sizes = []

        def infer(x):
            sizes.append(len(x))
            return predict(x)

        inputs = [faces(4, 1), faces(2), faces(5, 6, 3)]
        outputs = concurrent_calls(Batcher(infer, 6, 500), inputs)
        self.assertEqual(sizes, [6])
        for x, output in zip(inputs, outputs, strict=True):
            np.testing.assert_array_equal(output, predict(x))

    def test_oversized_input_and_incompatible_shapes_are_bounded(self):
        gate = Lock()
        sizes = []

        def infer(x):
            if not gate.acquire(blocking=False):
                raise AssertionError("parallel inference")
            try:
                sizes.append(len(x))
                sleep(0.002)
                return predict(x)
            finally:
                gate.release()

        inputs = [faces(*range(i, i + 1 + i % 7), side=2 + i % 2) for i in range(20)]
        outputs = concurrent_calls(Batcher(infer, 3, 1), inputs)
        self.assertLessEqual(max(sizes), 3)
        self.assertEqual(sum(sizes), sum(map(len, inputs)))
        for x, output in zip(inputs, outputs, strict=True):
            np.testing.assert_array_equal(output, predict(x))

    def test_failed_batch_wakes_followers_and_session_recovers(self):
        sizes = []

        def infer(x):
            sizes.append(len(x))
            if len(sizes) == 1:
                raise RuntimeError("inference failed")
            return predict(x)

        batcher = Batcher(infer, 3, 500)
        start = Barrier(3, timeout=5)

        def call(i):
            start.wait()
            return batcher.run(faces(i))

        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(call, i) for i in range(3)]
            for job in jobs:
                with self.assertRaisesRegex(RuntimeError, "inference failed"):
                    job.result(timeout=5)
        x = faces(5, 6, 7)
        np.testing.assert_array_equal(batcher.run(x), predict(x))
        self.assertEqual(sizes, [3, 3])

    def test_invalid_inputs_and_bad_output(self):
        for limit, wait in [(0, 4), (1, -1), (2, float("nan"))]:
            with self.assertRaises(ValueError):
                Batcher(predict, limit, wait)
        batcher = Batcher(lambda x: predict(x)[:1], wait_ms=0)
        for x in [faces(), faces(1)[:, :1], faces(1, 2)]:
            with self.assertRaises(ValueError):
                batcher.run(x)
        np.testing.assert_array_equal(batcher.run(faces(1)), predict(faces(1)))
