from collections import deque
from io import BytesIO
import json
from queue import LifoQueue
from tempfile import SpooledTemporaryFile
from unittest import TestCase
from unittest.mock import Mock, patch

import av
import cv2
import numpy as np

from .video import Models, Tracker, analyze_faces, analyze_mjpeg, analyze_video
from .latest import incoming_fps


class FaceGeometryTest(TestCase):
    def test_alignment_uses_current_landmarks_and_preserves_frame_coordinates(self):
        model = Models.__new__(Models)
        model.geometry = "eyes"
        model.image_size = 31
        model.score_threshold = 0.75
        model.detectors = LifoQueue()
        detector = Mock()
        model.detectors.put(detector)
        # У первой рамки после ограничения пустая область. Точки второй не должны сдвинуться.
        bad = [-80, 5, 5, 6, 2, 1, 2, 10, 0, 0, 0, 0, 0, 0, 0.8]
        good = [0, 0, 31, 31, 20, 20, 10, 10, 0, 0, 0, 0, 0, 0, 0.95]
        detector.detect.return_value = (1, np.array([bad, good]))
        model.batcher = None
        from threading import Semaphore
        model.classifier_slots = Semaphore(1)
        model._infer = Mock(return_value=np.eye(8, dtype=np.float32)[[4]])
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame[10, 10] = frame[20, 20] = 255
        tracker = Tracker()
        first, = analyze_faces(frame, 0, model, tracker)
        self.assertEqual(first["box"], [0, 0, 31 / 64, 31 / 64])
        self.assertNotIn("logits", first)
        self.assertNotIn("detectorScore", first)
        pixels = model._infer.call_args.args[0][0, 0]
        y, x = np.where(pixels > 0.8)
        self.assertEqual(list(y), [15, 15])
        self.assertEqual(list(x), [8, 22])
        model.include_scores = True
        profile = {}
        second, = analyze_faces(frame, 0.2, model, tracker, profile)
        self.assertEqual(second["detectorScore"], 0.95)
        self.assertEqual(second["logits"], [0, 0, 0, 0, 1, 0, 0, 0])
        self.assertEqual(second["trackId"], first["trackId"])
        self.assertLessEqual(profile["detectEnd"], profile["classifyStart"])
        with self.assertRaises(ValueError):
            model.scores(frame, [(0, 0, 31, 31)])


class NoFaces:
    def boxes(self, _frame, *, profile=None):
        return []


class StationaryFace:
    def boxes(self, _frame, *, profile=None):
        return [(0, 0, 32, 32)]

    def scores(self, _frame, _boxes, *, profile=None):
        return np.eye(8)[[4]]


class ClassifierTest(TestCase):
    def test_detector_returned_after_failure(self):
        model = Models.__new__(Models)
        model.score_threshold = 0.75
        model.detectors = LifoQueue()
        detector = Mock()
        model.detectors.put(detector)
        detector.detect.side_effect = [cv2.error("Сбой"), (1, np.array([[-3, 10, 70, 55]]))]
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        with self.assertRaises(cv2.error):
            model.boxes(frame)
        self.assertEqual(model.detectors.qsize(), 1)
        self.assertEqual(model.boxes(frame), [(0, 10, 64, 64)])

    def test_invalid_predictions_rejected_before_smoothing(self):
        model = Models.__new__(Models)
        model.input_name = "input"
        model.classifier = Mock()
        inputs = np.zeros((2, 3, 224, 224), dtype=np.float32)
        scores = np.eye(8, dtype=np.float32)[[4, 5]]
        model.classifier.run.return_value = [scores]
        np.testing.assert_array_equal(model._infer(inputs), scores)
        for invalid in (scores[:1], scores[:, :7], np.expand_dims(scores, axis=1)):
            with self.subTest(shape=invalid.shape):
                model.classifier.run.return_value = [invalid]
                with self.assertRaises(RuntimeError):
                    model._infer(inputs)
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                invalid = scores.copy()
                invalid[1, 3] = value
                model.classifier.run.return_value = [invalid]
                with self.assertRaises(RuntimeError):
                    model._infer(inputs)


class TrackerTest(TestCase):
    def test_window_excludes_exactly_one_second_old_score(self):
        tracker = Tracker(5)
        scores = np.eye(8)
        for i in range(1, 7):
            track, = tracker.update([(0, 0, 32, 32)], i / 5)
            expression = track.classify(scores[4 if i <= 3 else 5])
        self.assertEqual(len(track.history), 5)
        self.assertEqual(expression, "neutral")

    def test_timeout_includes_boundary_but_not_one_more_nanosecond(self):
        tracker = Tracker(5)
        box = [(0, 0, 32, 32)]
        tracker.update(box, 1.4)
        self.assertEqual(tracker.update(box, 2.2)[0].id, 1)
        self.assertEqual(tracker.update(box, 3.000000001)[0].id, 2)

    def test_one_fps_expiry_and_history(self):
        tracker = Tracker(1)
        for i, t in enumerate([0, 1, 2, 3.2]):
            track, = tracker.update([(0, 0, 32, 32)], t)
            self.assertEqual(track.id, 1)
            self.assertEqual(track.classify(np.eye(8)[4 + i % 2]), ['happiness', 'neutral'][i % 2])
            self.assertEqual(len(track.history), 1)
        tracker.update([], 4.2)
        self.assertEqual(tracker.update([(0, 0, 32, 32)], 5.2)[0].id, 2)

    def test_five_fps_keeps_original_timeout(self):
        tracker = Tracker(5)
        box = [(1, 1, 32, 32)]
        tracker.update(box, 0)
        tracker.update([], 0.6)
        self.assertEqual(tracker.update(box, 0.8)[0].id, 1)
        self.assertEqual(tracker.update(box, 1.61)[0].id, 2)

    def test_global_match_keeps_both_tracks_during_joint_motion(self):
        def box(x):
            return (x, 0, x + 100, 100)

        # Локальный максимум IoU привязал бы рамку с x=75 ко второму лицу.
        for positions, expected in [([75, 135], [1, 2]), ([135, 75], [2, 1]), ([135, 300, 75], [2, 3, 1])]:
            with self.subTest(positions=positions):
                tracker = Tracker()
                tracker.update([box(40), box(100)], 0)
                tracks = tracker.update([box(x) for x in positions], 0.2)
                self.assertEqual([track.id for track in tracks], expected)

    def test_match_keeps_threshold_and_rejects_weaker_overlap(self):
        tracker = Tracker()
        tracker.update([(0, 0, 13, 10), (30, 0, 43, 10)], 0)
        # Рамка со сдвигом на 7 даёт IoU ровно 6/20.
        tracks = tracker.update([(7, 0, 20, 10), (38, 0, 51, 10)], 0.2)
        self.assertEqual([track.id for track in tracks], [1, 3])
        self.assertEqual(tracker.update([(30, 0, 43, 10)], 0.4)[0].id, 2)

    def test_overlapping_faces_match_once_even_if_order_reverses(self):
        tracker = Tracker(1)
        tracker.update([(0, 0, 30, 30), (20, 0, 50, 30)], 0)
        tracks = tracker.update([(15, 0, 45, 30), (5, 0, 35, 30)], 1)
        self.assertEqual([track.id for track in tracks], [2, 1])
        # При совпадении рамок можно проверить только уникальность назначенных ID.
        tracks = tracker.update([(10, 0, 40, 30)] * 2, 2)
        self.assertEqual({track.id for track in tracks}, {1, 2})


def make_mp4(fps: int, frames: int) -> bytes:
    buffer = BytesIO()
    with av.open(buffer, mode="w", format="mp4") as output:
        stream = output.add_stream("mpeg4", rate=fps)
        stream.width = stream.height = 64
        pixels = np.zeros((64, 64, 3), dtype=np.uint8)
        for _ in range(frames):
            output.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="bgr24")))
        output.mux(stream.encode())
    return buffer.getvalue()


class UploadedVideoTest(TestCase):
    def test_only_fresh_results_have_profile(self):
        from .app import line
        model = Mock()
        model.boxes.return_value = [(0, 0, 32, 32)]
        model.scores.return_value = np.eye(8)[[4]]
        _, jpeg = cv2.imencode(".jpg", np.zeros((64, 64, 3), dtype=np.uint8))
        packets = ((jpeg.tobytes(), i, i / 10, 10, 0) for i in range(3))
        with patch.dict("os.environ", FM_PROFILE="1"), patch("backend.video.latest_packets", return_value=packets):
            events = [json.loads(line(e)) for e in analyze_mjpeg("local", model, 5, False)]
        self.assertEqual(model.scores.call_count, 2)
        self.assertEqual([e["analyzed"] for e in events], [True, False, True])
        self.assertNotIn("profileNs", events[1])
        for event in (events[0], events[2]):
            profile = event["profileNs"]
            times = [profile[key] for key in ("decodeStart", "detectStart", "detectEnd", "classifyStart",
                                               "classifyEnd", "serializeStart", "serializeEnd")]
            self.assertEqual(times, sorted(times))
            self.assertEqual(event["faces"][0]["expression"], "happiness")

    def test_track_survives_low_recording_rate(self):
        with BytesIO(make_mp4(1, 3)) as upload:
            events = list(analyze_video(upload, StationaryFace(), fps=5))
        self.assertEqual([event['faces'][0]['trackId'] for event in events], [1, 1, 1])

    def test_live_timestamp_and_tracking_on_sparse_analysis(self):
        _, jpeg = cv2.imencode('.jpg', np.zeros((64, 64, 3), dtype=np.uint8))
        stamps = [12_000_000_001, 12_500_000_003, 13_010_000_004]
        for models in (StationaryFace(), None):
            packets = ((jpeg.tobytes(), t, (t-stamps[0])/1e9, None, 0) for t in stamps)
            with patch('backend.video.latest_packets', return_value=packets):
                events = list(analyze_mjpeg('http://camera.invalid/video.mjpg', models, 1, False))
            self.assertEqual([event['receivedNs'] for event in events], stamps)
            self.assertEqual([event['time'] for event in events], [0, 0.5, 1.01])
            if models:
                self.assertEqual([event['analyzed'] for event in events], [True, False, True])
                self.assertEqual([event['faces'][0]['trackId'] for event in events], [1, 1, 1])

    def test_analysis_reads_small_and_disk_spooled_uploads(self):
        video = make_mp4(25, 25)
        for limit in (32, len(video) + 1):
            for fps, times in ((2, [0.0, 0.52]), (5, [0.0, 0.2, 0.4, 0.6, 0.8])):
                with self.subTest(spool_limit=limit, fps=fps), SpooledTemporaryFile(max_size=limit) as upload:
                    upload.write(video)
                    upload.seek(0)
                    events = list(analyze_video(upload, NoFaces(), fps))
                    self.assertEqual([event["time"] for event in events], times)
                    self.assertTrue(all(not event["faces"] for event in events))

    def test_analysis_fps_is_capped_by_source_rate(self):
        with BytesIO(make_mp4(2, 4)) as upload:
            events = list(analyze_video(upload, NoFaces(), fps=15))
        self.assertEqual([event["time"] for event in events], [0.0, 0.5, 1.0, 1.5])
        self.assertTrue(all(event["sourceFps"] == event["analysisFps"] == 2 for event in events))

    def test_only_diagnostics_preserve_nanoseconds_for_smoothing(self):
        clip = make_mp4(3, 4)
        models = NoFaces()
        ordinary = list(analyze_video(BytesIO(clip), models))
        models.include_timing = True
        raw = list(analyze_video(BytesIO(clip), models))
        self.assertEqual(raw[1]["time"], 0.3333)
        self.assertEqual(raw[1]["timeNs"], 333333333)
        self.assertNotIn("timeNs", ordinary[1])

    def test_live_rate_uses_incoming_frame_intervals(self):
        arrivals = deque()
        for index in range(11):
            rate = incoming_fps(arrivals, index / 5)
        self.assertEqual(rate, 5)
        for time in (2.5, 3.0, 3.5, 4.0, 4.5):
            rate = incoming_fps(arrivals, time)
        self.assertEqual(rate, 2)

    def test_mjpeg_burst_after_pause_uses_one_analysis_per_slot(self):
        _, jpeg = cv2.imencode('.jpg', np.zeros((64, 64, 3), dtype=np.uint8))
        arrivals = [0, 1.01, 1.02, 1.03, 1.21]
        selected = [0, 1.01, 1.21]
        for limited in (True, False):
            with self.subTest(limit_preview=limited):
                packets = ((jpeg.tobytes(), round(t*1e9), t, 2, 0) for t in arrivals)
                with patch('backend.video.latest_packets', return_value=packets):
                    events = list(analyze_mjpeg('http://camera.invalid/video.mjpg', NoFaces(), 5, limited))
                self.assertEqual([e['time'] for e in events if e['analyzed']], selected)
                self.assertEqual([e['time'] for e in events], selected if limited else arrivals)

    def test_mjpeg_resumes_after_corrupt_frame_in_same_sample(self):
        _, jpeg = cv2.imencode('.jpg', np.zeros((64, 64, 3), dtype=np.uint8))
        packets = ((data, round(t*1e9), t, None, 0) for data,t in [(jpeg.tobytes(),0),(b'broken JPEG',0.21),(jpeg.tobytes(),0.23)])
        with patch('backend.video.latest_packets', return_value=packets):
            stream = analyze_mjpeg('http://camera.invalid/video.mjpg', NoFaces(), fps=5, limit_preview=True)
            try:
                first, skipped, resumed = next(stream), next(stream), next(stream)
            finally:
                stream.close()
        self.assertTrue(first['analyzed'])
        self.assertEqual(skipped, {'type': 'skipped_frame'})
        self.assertTrue(resumed['analyzed'])
        self.assertEqual(resumed['time'], 0.23)
