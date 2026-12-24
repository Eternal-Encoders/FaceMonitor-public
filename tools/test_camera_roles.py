"""Проверка обработки кадров RAVDESS без чтения архива, видеозаписей или весов."""
import csv
import json
import os
from contextlib import nullcontext, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from tools import camera_roles as experiment


class SyntheticModels:
    include_scores = True
    geometry = "eyes"

    def boxes(self, pixels, *, confidence, eyes, profile):
        width = pixels.shape[1]
        if width < 160 or pixels[0, 0, 0] < 60:
            return []
        confidence.extend([0.85, 0.9])
        eyes.extend([None, None])
        return [(0, 0, width // 4, width // 4), (width // 2, 0, width, width // 3)]

    def scores(self, pixels, boxes, *, eyes, profile):
        logits = np.zeros((2, 8), dtype=np.float32)
        logits[0, 0] = 1
        logits[1, 5] = 1
        return logits


def synthetic_source():
    frames = []
    for offset, level in [(0, 100), (0.03, 0), (0.1, 0), (0.31, 100), (0.6, 0)]:
        image = np.full((720, 1280, 3), level, np.uint8)
        frames.append(SimpleNamespace(time=2 + offset, rotation=0, to_ndarray=Mock(return_value=image)))
    stream = SimpleNamespace(width=1280, height=720, average_rate=30, disposition=experiment.Disposition(0))
    container = SimpleNamespace(start_time=2_000_000, streams=SimpleNamespace(video=[stream], audio=[]),
                                decode=Mock(return_value=frames))
    return container, frames


class CameraRolesTest(TestCase):
    def test_mp4_in_memory_to_jpeg_and_analysis(self):
        synthetic = BytesIO()
        with experiment.av.open(synthetic, "w", "mp4") as container:
            stream = container.add_stream("mpeg4", rate=30)
            stream.width, stream.height, stream.pix_fmt = 1280, 720, "yuv420p"
            for _ in range(7):
                image = np.full((720, 1280, 3), 100, np.uint8)
                frame = experiment.av.VideoFrame.from_ndarray(image, format="bgr24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        info = {}
        events = experiment.measure(synthetic.getvalue(), info, SyntheticModels())
        self.assertEqual(info["decoded"], 7)
        self.assertEqual(info["ignored_audio_streams"], 0)
        self.assertEqual([f["index"] for f in events["base"]], [0, 3, 6])
        self.assertEqual([f["analyzed"] for f in events["base"]], [True, False, True])
        self.assertEqual([f["width_from_base_px"] for f in events["half"] if f["analyzed"]], [320, 320])

    def test_presentation_times_fresh_analysis_and_independent_trackers(self):
        container, frames = synthetic_source()
        info = {}
        with patch.object(experiment.av, "open", return_value=nullcontext(container)) as opened:
            events = experiment.measure(b"synthetic", info, SyntheticModels())
        opened.assert_called_once()
        container.decode.assert_called_once_with(container.streams.video[0])
        frames[1].to_ndarray.assert_not_called()
        self.assertEqual(info["decoded"], 5)
        self.assertEqual((info["source_ticks"], info["analysis_ticks"]), (7, 4))
        self.assertEqual(len(events), 9)
        for name, part in events.items():
            self.assertEqual([f["tick"] for f in part], [0, 1, 3, 6])
            self.assertEqual([f["index"] for f in part], [0, 2, 3, 4])
            self.assertEqual([f["timeNs"] for f in part], [0, 100000000, 310000000, 600000000])
            self.assertEqual([f["analysis_tick"] for f in part if f["analyzed"]], [0, 1, 3])
            self.assertNotIn("faces", part[1])
            self.assertNotIn("profileNs", part[1])
            self.assertIsNone(part[3]["width_from_base_px"])
            self.assertEqual(part[0]["width_from_base_px"], experiment.PROFILES[name]["width"] / 2)
            if name in ("dark", "weaker"):
                self.assertEqual(part[0]["faces"], [])
            else:
                self.assertEqual([f["trackId"] for f in part[2]["faces"]], [1, 2])
                self.assertEqual(part[2]["faces"][1]["expression"], "neutral")
                self.assertEqual(part[2]["faces"][1]["logits"], [0, 0, 0, 0, 0, 1, 0, 0])
        source = SimpleNamespace(actor="13", role="neutral", name="clip")
        row = experiment.score(source, info, "base", events["base"])
        self.assertEqual(row["jpeg_bytes"], sum(f["jpeg_bytes"] for f in events["base"]))
        self.assertEqual((row["missing_source"], row["missing_analysis"], row["no_face"]), (3, 1, 1))
        self.assertEqual((row["predicted"], row["votes_neutral"], row["votes_anger"]), ("neutral", 2, 0))
        self.assertEqual((row["with_face"], row["multiple"], row["samples"]), (2, 2, 3))
        self.assertEqual(experiment.score(source, info, "weaker", events["weaker"])["predicted"], "")

    def test_audio_and_cover_are_never_passed_to_decoder(self):
        container, _ = synthetic_source()
        video = container.streams.video[0]
        container.streams.video.insert(0, SimpleNamespace(disposition=experiment.Disposition.attached_pic))
        container.streams.audio.append(SimpleNamespace(codec="aac"))
        info = {}
        with patch.object(experiment.av, "open", return_value=nullcontext(container)):
            list(experiment.sample_frames(b"synthetic", info))
        container.decode.assert_called_once_with(video)
        self.assertEqual(info["ignored_audio_streams"], 1)
        self.assertEqual(info["decoded"], 5)

    def test_invalid_media_stops_experiment(self):
        for fault in ("cover_only", "multiple_video", "time", "empty"):
            container, frames = synthetic_source()
            if fault == "cover_only":
                container.streams.video[0].disposition = experiment.Disposition.attached_pic
            if fault == "multiple_video":
                container.streams.video.append(SimpleNamespace(disposition=experiment.Disposition(0)))
            if fault == "time":
                frames[0].time = None
            if fault == "empty":
                frames.clear()
            with self.subTest(fault=fault), patch.object(experiment.av, "open", return_value=nullcontext(container)):
                with self.assertRaises(ValueError):
                    list(experiment.sample_frames(b"synthetic", {}))

    def test_full_report_from_synthetic_votes_includes_misses_and_paired_differences(self):
        clips = [SimpleNamespace(actor=actor, role=role, name=f"{actor}-{role}", sha256="test",
                                 read=Mock(return_value=b"synthetic"))
                 for actor in experiment.ACTORS for role in experiment.ravdess.LABELS.values()]

        def fake_measure(content, info, models):
            info.update(source_ticks=3, analysis_ticks=2)
            events = {}
            for name in experiment.PROFILES:
                faces = [] if name == "weaker" else [dict(box=[0, 0, 0.5, 0.5], expression="neutral")]
                events[name] = [dict(analyzed=True, jpeg_bytes=600, processing_ns=10, faces=faces,
                                     width_from_base_px=experiment.PROFILES[name]["width"] / 2)]
            return events

        with TemporaryDirectory() as folder, patch.dict(os.environ), patch.object(experiment.cv2, "setNumThreads"), \
                patch.object(experiment.runtime, "Runtime") as service, \
                patch.object(experiment.weights, "matches", return_value=True), \
                patch.object(experiment, "snapshot", return_value={}), \
                patch.object(experiment, "REPEATS", 20), \
                patch.object(experiment.paired_stream, "select", return_value=clips) as select, \
                patch.object(experiment, "measure", side_effect=fake_measure), redirect_stdout(StringIO()):
            out = Path(folder) / "results"
            args = experiment.arguments([str(out), "--model", "afew-adapted", "--threads", "2"])
            experiment.run(args)
            service.return_value.get.assert_called_once_with("afew-adapted", "cpu")
            select.assert_called_once_with(Path(".local-data"), ("13", "14", "15", "16", "17", "18"))
            for clip in clips:
                clip.read.assert_called_once()
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            with (out / "grid.csv").open(newline="", encoding="utf-8") as file:
                grid = list(csv.DictReader(file))
            self.assertEqual(len(grid), 9)
            self.assertEqual(len((out / "frames.jsonl").read_bytes().splitlines()), 42 * 9)
            self.assertEqual(experiment.ravdess.digest(out / "frames.jsonl"), summary["sha256"]["frames.jsonl"])
            base, weaker = (summary["results"][key] for key in ("base", "weaker"))
            self.assertEqual(base["bootstrap"], dict(seed=42, repeats=20, participants=6))
            self.assertEqual(base["totals"]["correct"], 6)
            self.assertAlmostEqual(base["totals"]["jpeg_mbps"], 0.016)
            self.assertAlmostEqual(base["expressions"]["macro_f1_supported"], 1 / 28)
            self.assertEqual(weaker["totals"]["unanswered"], 42)
            self.assertEqual(weaker["totals"]["width_missing"], 42)
            self.assertEqual(weaker["totals"]["width_min_px"], 64)
            self.assertEqual(weaker["expressions"]["D"], 0)
            for actor in experiment.ACTORS:
                self.assertEqual(weaker["by_actor"][actor]["unanswered"], 7)
                self.assertEqual(base["by_actor"][actor]["correct"], 1)
            for pair in (weaker["expressions"]["candidate_minus_baseline"], weaker["versus_combined"]["expressions"]):
                self.assertAlmostEqual(pair["accuracy"], -1 / 7)
                self.assertEqual(pair["accuracy_ci95"], [-1 / 7, -1 / 7])
                self.assertAlmostEqual(pair["macro_f1"], -1 / 28)
            with self.assertRaises(FileExistsError):
                experiment.run(args)

    def test_missing_local_weights_block_loading(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ), patch.object(experiment.cv2, "setNumThreads"), \
                patch.object(experiment.weights, "matches", return_value=False), \
                patch.object(experiment.runtime, "Runtime") as service:
            args = experiment.arguments([str(Path(folder) / "results")])
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                experiment.run(args)
            service.assert_not_called()

    def test_snapshot_rejects_wrong_provider_or_weights(self):
        profile = experiment.runtime.expected_profile("afew-adapted", "cpu")
        providers = Mock(return_value=["OpenVINO-CPU"])
        models = SimpleNamespace(profile=profile, classifier=SimpleNamespace(get_providers=providers))
        hashes = dict(profile["sha256"])
        with patch.dict(os.environ, experiment.ENV), patch.object(experiment.cv2, "getNumThreads", return_value=2), \
                patch.object(experiment, "version", return_value="test"), \
                patch.object(experiment.ravdess, "digest", side_effect=lambda p: hashes.get(p.name, "test")):
            snapshot = experiment.snapshot(models)
            self.assertEqual(snapshot["profile"], profile)
            providers.return_value = ["CPUExecutionProvider"]
            with self.assertRaisesRegex(ValueError, "Профиль"):
                experiment.snapshot(models)
            providers.return_value = ["OpenVINO-CPU"]
            hashes.clear()
            with self.assertRaisesRegex(ValueError, "Весовые файлы"):
                experiment.snapshot(models)
