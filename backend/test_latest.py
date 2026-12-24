from threading import Event, current_thread
from unittest import TestCase
from unittest.mock import MagicMock, patch

import av

from .latest import latest_packets


class LatestPacketsTest(TestCase):
    def setUp(self):
        self.camera = MagicMock()
        self.open = self.enterContext(patch("backend.latest.av.open", return_value=self.camera))
        self.stream = latest_packets("http://camera.invalid/video.mjpg", {"tls_verify": "1"})
        self.addCleanup(self.stream.close)

    def packets(self, values):
        self.camera.__enter__.return_value.demux.return_value = values

    def test_slow_consumer_keeps_latest_and_counts_overwrites(self):
        resume, drained = Event(), Event()

        def produce():
            yield av.Packet(b"a")
            if not resume.wait(3):
                raise TimeoutError
            yield av.Packet(b"b")
            yield av.Packet(b"")
            yield av.Packet(b"c")
            yield av.Packet(b"d")
            drained.set()

        self.packets(produce())
        times = [0, 0, 250_000_000, 260_000_000, 500_000_000, 750_000_000]
        with patch("backend.latest.monotonic_ns", side_effect=times):
            self.assertEqual(next(self.stream), (b"a", 0, 0, None, 0))
            resume.set()
            self.assertTrue(drained.wait(3))
            self.assertEqual(list(self.stream), [(b"d", 750_000_000, 0.75, 4.0, 2)])
        self.open.assert_called_once_with("http://camera.invalid/video.mjpg", format="mpjpeg",
                                          timeout=(4, 3), options={"tls_verify": "1"})
        self.camera.__exit__.assert_called_once()

    def test_final_packet_precedes_disconnect(self):
        def produce():
            yield av.Packet(b"last")
            raise av.FFmpegError(1, "disconnected")

        self.packets(produce())
        self.assertEqual(next(self.stream)[0], b"last")
        with self.assertRaises(av.FFmpegError):
            next(self.stream)
        self.camera.__exit__.assert_called_once()

    def test_open_error_preserved(self):
        self.open.side_effect = av.FFmpegError(1, "unavailable")
        with self.assertRaises(av.FFmpegError):
            next(self.stream)

    def test_close_joins_reader_and_closes_container_on_its_thread(self):
        owners = []

        def produce():
            owners.append(current_thread())
            yield av.Packet(b"first")
            while True:
                yield av.Packet(b"")

        self.packets(produce())
        self.camera.__exit__.side_effect = lambda *_: owners.append(current_thread())
        self.assertEqual(next(self.stream)[0], b"first")
        self.stream.close()
        self.assertEqual(len(owners), 2)
        self.assertIs(owners[0], owners[1])
        self.assertIsNot(owners[0], current_thread())
        self.assertFalse(owners[0].is_alive())
