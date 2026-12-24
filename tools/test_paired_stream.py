"""Проверка синхронизации, обработки ошибок и границы сеансов без весов."""
import json
from base64 import b64encode
from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock, patch

import cv2
import numpy as np
from anyio import CapacityLimiter

from backend.app import app, stream_analysis
from backend.runtime import expected_profile
from backend.video import analyze_mjpeg
from tools import paired_stream as paired


def face(label, x=0):
    return dict(trackId=1, box=[x, 0, 0.3, 0.4], expression=label)


class TrialTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.actors = [str(x) for x in range(19, 25)]
        # Номера соответствуют разбиению. Все имена, байты и ответы синтетические.
        self.clips = [paired.Clip(actor, role, f"sample-{actor}-{role}", self.out, "unused",
                                 sha256(f"{actor}-{role}".encode()).hexdigest())
                      for actor in self.actors for role in paired.ravdess.LABELS.values()]
        self.control = expected_profile("afew", "cpu")
        self.candidate = dict(self.control, model="other-window", windowSeconds=2.0)
        alias = patch.dict(paired.CATALOG, {"other-window": paired.CATALOG["afew"]})
        alias.start()
        self.addCleanup(alias.stop)
        profiles = patch("backend.runtime.expected_profile",
                         side_effect=lambda model, device: self.control if model == "afew" else self.candidate)
        profiles.start()
        self.addCleanup(profiles.stop)

    def trial(self, name, model, before, after, baseline=None):
        argv = ["--out", str(self.out / name), "--model", model, "--threads", "2", "--actors", *self.actors]
        if baseline:
            argv.extend(["--baseline", str(baseline)])
        responses = [BytesIO(json.dumps(dict(profile=p, provider="CPUExecutionProvider")).encode())
                     for p in (before, after)]

        def result(session, live):
            _, actor, role = session.split("-")
            correct = actor < "22" if model == "afew" else not live or actor >= "22"
            row = dict(session=session, type="frame", time=0, faces=[face(role)] if correct else [])
            if live:
                row.update(type="live_frame", analyzed=True, superseded=0)
            return [row]

        def stream(api, camera, selection, session):
            camera.requests["/clip"].append(0)
            return result(session, True)

        with (
            patch.dict("os.environ", FM_OPENVINO="0"),
            patch.object(paired, "select", return_value=self.clips),
            patch.object(paired.Clip, "read", return_value=b"synthetic"),
            patch.object(paired.weights, "ensure_weight", side_effect=Path),
            patch.object(paired.ravdess, "digest", side_effect=lambda p: self.control["sha256"].get(p.name, "f" * 64)),
            patch.object(paired, "services", return_value=nullcontext(("test", SimpleNamespace()))),
            patch.object(paired.HTTP, "open", side_effect=responses) as post,
            patch.object(paired, "encode", side_effect=lambda content: ([], {"duration_s": 1.0})),
            patch.object(paired, "file_events", side_effect=lambda api, sel, clip, content: result(clip, False)),
            patch.object(paired, "live_events", side_effect=stream),
            patch.object(paired, "fault_test", return_value={"passed": True}),
            patch.object(cv2, "setNumThreads") as set_threads,
            patch.object(cv2, "getNumThreads", return_value=2),
            redirect_stdout(StringIO()),
        ):
            paired.run(paired.arguments(argv))
            set_threads.assert_called_once_with(2)
            self.assertEqual(post.call_count, 2)
            for call in post.call_args_list:
                self.assertEqual(json.loads(call.args[0].data), dict(model=model, device="cpu"))
        return json.loads((self.out / name / "summary.json").read_text(encoding="utf-8"))

    def test_comparison_resamples_six_people_not_42_independent_clips(self):
        self.assertEqual(paired.arguments(["--out", "unused"]).threads, 1)
        self.trial("control", "afew", self.control, self.control)
        result = self.trial("candidate", "other-window", self.candidate, self.candidate, self.out / "control")
        self.assertEqual(result["profile"], self.candidate)
        self.assertEqual(result["runtime_after"]["profile"], self.candidate)
        self.assertEqual(result["opencv_threads"], 2)
        self.assertEqual(result["clip_roles"]["mp4"]["expressions"]["C"], 42)
        self.assertEqual(result["clip_roles"]["mjpeg"]["expressions"]["C"], 21)
        self.assertEqual(result["equal_clip_votes_including_misses"], 21)
        self.assertEqual(result["clip_roles"]["mjpeg"]["versus_mp4"]["expressions"]["accuracy"], -0.5)
        comparison = result["comparison"]
        self.assertEqual(comparison["baseline"]["profile"], self.control)
        self.assertEqual(comparison["mp4"]["totals"], dict(clips=42, baseline_correct=21, candidate_correct=42,
                                                          equal_votes_including_misses=21))
        self.assertEqual(comparison["mp4"]["bootstrap"], dict(participants=6, seed=42, repeats=2000))
        self.assertEqual(comparison["mp4"]["expressions"]["accuracy"], 0.5)
        lower, upper = comparison["mp4"]["expressions"]["accuracy_ci95"]
        self.assertAlmostEqual(lower, 1 / 6)
        self.assertAlmostEqual(upper, 5 / 6)
        self.assertEqual(comparison["mjpeg"]["expressions"]["accuracy"], 0)
        self.assertEqual(comparison["mjpeg"]["totals"]["equal_votes_including_misses"], 0)
        self.assertEqual(len(comparison["mjpeg"]["expressions"]["macro_f1_ci95"]), 2)
        for actor in self.actors:
            counts = comparison["mjpeg"]["by_actor"][actor]
            self.assertEqual(counts["clips"], 7)
            self.assertEqual(len(counts["lost_roles"] if actor < "22" else counts["gained_roles"]), 7)
            self.assertEqual(counts["changed_votes"]["fear"]["baseline"], "fear" if actor < "22" else "")

    def test_selects_first_per_role_and_checks_bytes_again_before_use(self):
        def contents(path, actor, seen):
            names = [f"02-01-{label}-01-01-{rep}-{actor}.mp4"
                     for label in paired.ravdess.LABELS for rep in ("01", "02")]
            return [(name, name) for name in names], {name: sha256(name.encode()).hexdigest() for name in names}, []

        with patch.object(paired.ravdess, "inspect_archive", side_effect=contents):
            selected = list(paired.select(self.out, self.actors))
            self.assertEqual(len(selected), 42)
            self.assertTrue(all(c.name.endswith(f"-01-{c.actor}.mp4") for c in selected))
            with self.assertRaisesRegex(ValueError, "части выборки"):
                list(paired.select(self.out, ["01", "19"]))
        with patch.object(paired, "ZipFile") as archive:
            archive.return_value.__enter__.return_value.read.return_value = b"changed"
            with self.assertRaisesRegex(ValueError, "байты клипа"):
                selected[0].read()

    def test_stale_profile_rejected_before_and_after(self):
        stale = dict(self.candidate, windowSeconds=1.0)
        for name, first, last in [("before", stale, self.candidate), ("after", self.candidate, stale)]:
            with self.subTest(stage=name), self.assertRaisesRegex(ValueError, "Профиль"):
                self.trial(name, "other-window", first, last)
            self.assertEqual((self.out / name / "config.json").exists(), name == "after")
            self.assertFalse((self.out / name / "summary.json").exists())

    def test_incompatible_inputs_protocol_and_damaged_csv(self):
        folder = self.out / "base"
        with self.assertRaisesRegex(ValueError, "каталог paired_stream"):
            paired.read_baseline(folder, self.clips, 2)
        report = self.trial("base", "afew", self.control, self.control)
        with self.assertRaisesRegex(ValueError, "opencv_threads"):
            paired.read_baseline(folder, self.clips, 1)
        with self.assertRaisesRegex(ValueError, "состав"):
            paired.read_baseline(folder, self.clips[:-1], 2)
        for key, value, message in [("unit", {"unit": "frame"}, "единицы"), ("fps", 1, "fps"),
                                    ("provider", "OpenVINO-CPU", "устройству"),
                                    ("sha256", {}, "Хеши файлов"),
                                    ("runtime_after", None, "паспорт"),
                                    ("runtime_after", dict(profile=self.candidate), "Профиль")]:
            (folder / "summary.json").write_text(json.dumps({**report, key: value}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                paired.read_baseline(folder, self.clips, 2)
        broken = deepcopy(report)
        broken["clips"][self.clips[0].name]["sha256"] = "0" * 64
        (folder / "summary.json").write_text(json.dumps(broken))
        with self.assertRaisesRegex(ValueError, "SHA-256 клипа"):
            paired.read_baseline(folder, self.clips, 2)
        for key in ("profile", "runtime_after", "unit"):
            del report[key]
        report["sha256"]["paired_stream.py"] = paired.E39_SCRIPT
        (folder / "summary.json").write_text(json.dumps(report))
        meta, _ = paired.read_baseline(folder, self.clips, 2)
        self.assertTrue(meta["legacy_e39"])
        self.assertIsNone(meta["profile"])
        (folder / "summary.json").write_text(json.dumps({**report, "unit": {"unit": "frame"}}))
        with self.assertRaisesRegex(ValueError, "единицы"):
            paired.read_baseline(folder, self.clips, 2)
        (folder / "summary.json").write_text(json.dumps(report))
        with (folder / "mjpeg.csv").open("ab") as file:
            file.write(b"\n")
        with self.assertRaisesRegex(ValueError, "SHA-256 контрольных"):
            paired.read_baseline(folder, self.clips, 2)


class EventTest(TestCase):
    def test_marker_supplies_source_time_and_separates_loops_without_personal_data(self):
        frame = (3, 100_100_000, b"\xff\xd8test\xff\xd9")
        encoded = b64encode(paired.stamp(frame, 3, 2, 1000)).decode()
        event = dict(type="live_frame", time=1.2, faces=[dict(face("fear"), image="secret")],
                     sourceFps=10, analysisFps=5, receivedNs=1050, superseded=0, analyzed=True,
                     jpeg=encoded, url="secret")
        restored = paired.restore(event, "camera", [frame], 1200)
        self.assertEqual(restored["session"], "camera-3-2")
        self.assertEqual((restored["time"], restored["elapsed"]), (0.1001, 1.2))
        for field in ("secret", "url", "jpeg", encoded):
            self.assertNotIn(field, json.dumps(restored))
        with self.assertRaises(ValueError):
            paired.restore(event, "camera", [(4, frame[1], frame[2])], 1200)
        with self.assertRaises(ValueError):
            paired.restore(event, "camera", [frame], 1001)

    def test_unique_assignment_ignores_previews_and_class(self):
        mp4 = [dict(session="s", time=0.1, type="frame", faces=[face("fear"), face("anger", 0.5)])]
        preview = dict(session="s", time=0.0, type="live_frame", analyzed=False, faces=[])
        live = [preview, dict(preview, time=0.5, analyzed=True, faces=[face("anger", 0.5), face("disgust")])]
        first, second = paired.mark_agreement("s", 2, mp4, live)
        self.assertEqual((first["mjpeg_time"], first["paired"], first["same"]), (0.5, 2, 1))
        self.assertIsNone(second["mjpeg_time"])
        self.assertEqual(second["paired"], 0)


class ReconnectTest(IsolatedAsyncioTestCase):
    async def test_runtime_http_returns_profile_of_loaded_model(self):
        # Отдельное значение исключает подстановку паспорта из запроса вместо загруженного экземпляра.
        profile = dict(expected_profile("vgaf", "cpu"), windowSeconds=0.125)
        runtime = Mock()
        runtime.get.return_value.profile = profile
        runtime.get.return_value.classifier.get_providers.return_value = ["OpenVINO-CPU"]
        scope = dict(type="http", method="POST", path="/api/runtime/load", query_string=b"",
                     headers=[(b"content-type", b"application/json")])
        receive = AsyncMock(return_value=dict(type="http.request", body=b'{"model":"vgaf","device":"cpu"}'))
        send = AsyncMock()
        with patch.object(app.state, "runtime", runtime, create=True):
            await app(scope, receive, send)
        runtime.get.assert_called_once_with("vgaf", "cpu")
        self.assertEqual(send.await_args_list[0].args[0]["status"], 200)
        self.assertEqual(json.loads(send.await_args.args[0]["body"]), dict(provider="OpenVINO-CPU", profile=profile))

    async def test_history_restarts_and_profile_only_accompanies_fresh_results(self):
        def jpeg(level):
            return cv2.imencode(".jpg", np.full((32, 32, 3), level, np.uint8))[1].tobytes()

        model = Mock()
        model.boxes.return_value = [(0, 0, 32, 32)]
        model.scores.side_effect = lambda pixels, boxes, **kw: np.eye(8)[[4 if pixels.mean() > 128 else 5]]
        first = ((jpeg(0), round(t * 1e9), t, 10, 0) for t in (0, 0.1, 0.2))
        next_camera = ((jpeg(255), 900_000_000, t, 10, 0) for t in (0,))
        response = stream_analysis(lambda: analyze_mjpeg("camera", model, 5, False),
                                   CapacityLimiter(1), "ошибка", reconnect=True)
        stream = response.body_iterator
        with patch("backend.video.latest_packets", side_effect=[first, next_camera]), \
                patch("backend.app.sleep", new_callable=AsyncMock) as delay, \
                patch.dict("os.environ", FM_PROFILE="1"):
            try:
                events = [json.loads(await anext(stream)) for _ in range(5)]
            finally:
                await stream.aclose()
        delay.assert_awaited_once_with(1)
        self.assertEqual([e.get("analyzed") for e in events], [True, False, True, None, True])
        self.assertEqual(events[3], {"type": "reconnecting"})
        self.assertEqual([e["faces"][0]["expression"] for e in events if e.get("analyzed")],
                         ["neutral", "neutral", "happiness"])
        self.assertNotIn("profileNs", events[1])
        profile = events[-1]["profileNs"]
        keys = ("decodeStart", "detectStart", "detectEnd", "classifyStart", "classifyEnd",
                "serializeStart", "serializeEnd")
        stamps = [profile[key] for key in keys]
        self.assertEqual(stamps, sorted(stamps))

    async def test_model_failure_is_terminal(self):
        model = Mock()
        model.boxes.side_effect = RuntimeError("secret")
        jpeg = cv2.imencode(".jpg", np.zeros((32, 32, 3), np.uint8))[1].tobytes()
        response = stream_analysis(lambda: analyze_mjpeg("camera", model, 5, True),
                                   CapacityLimiter(1), "ошибка", reconnect=True)
        packets = ((jpeg, 0, t, 10, 0) for t in (0,))
        with patch("backend.video.latest_packets", return_value=packets), \
                patch("backend.app.sleep", new_callable=AsyncMock) as delay, \
                self.assertLogs("backend.app", level="ERROR"):
            events = [json.loads(row) async for row in response.body_iterator]
        self.assertEqual([event["type"] for event in events], ["error"])
        self.assertNotIn("secret", str(events))
        model.boxes.assert_called_once()
        delay.assert_not_awaited()
