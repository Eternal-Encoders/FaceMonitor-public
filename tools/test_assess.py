import asyncio
import csv
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from .assess import evaluate, main, NS
from .gpu import busiest_engine
from .load import pinned_inputs, providers_for, run, stage_times
from backend.runtime import CATALOG, expected_profile
from backend.weights import EXPRESSIONS, MODELS, YUNET, YUNET_EP


class TestAssessment(TestCase):
    def test_trial_verifies_runtime_profile_at_both_ends(self):
        # Одинаковые веса у двух режимов. Проверяем ответ API без запуска инференса.
        with TemporaryDirectory() as temp, patch.dict(CATALOG, {"afew-test": EXPRESSIONS}):
            root = Path(temp)
            (root / "server.json").write_text(json.dumps(dict(profile=False, probe_version=3)))
            args = SimpleNamespace(model="afew-test", device="cpu", warmup=1, seconds=1,
                                   check_stand=True, channels=1)
            good = expected_profile(args.model, args.device)
            stale = expected_profile("afew", args.device)
            self.assertEqual(good["sha256"], stale["sha256"])
            channel = dict(camera=1, fps=5, frames=5, faces=3, payload_bytes=10, failure=None, missing_stamps=0)

            def trial(before, after):
                responses = [StringIO(json.dumps(dict(provider="CPUExecutionProvider", profile=p)))
                             for p in (before, after)]
                with patch("tools.load.urlopen", side_effect=responses) as post, \
                        patch("tools.load.pinned_inputs", return_value={}), \
                        patch("tools.load.resources", return_value={}), patch("tools.load.channel", return_value=channel), \
                        redirect_stdout(StringIO()):
                    code = asyncio.run(run(args, "test", None))
                    self.assertEqual(post.call_count, 2)
                    self.assertEqual(json.loads(post.call_args.args[0].data), dict(model=args.model, device=args.device))
                    return code

            args.out = root / "valid"
            self.assertEqual(trial(good, good), 0)
            result = json.loads((args.out / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(result["config"]["stand"]["profile"], good)
            self.assertEqual(result["stand_after"]["profile"], good)
            args.out = root / "wrong-start"
            with self.assertRaisesRegex(ValueError, "Профиль"):
                trial(stale, good)
            self.assertFalse((args.out / "config.json").exists())
            args.out = root / "wrong-end"
            with self.assertRaisesRegex(ValueError, "Профиль"):
                trial(good, stale)
            self.assertTrue((args.out / "config.json").exists())

    def test_openvino_requires_explicit_flag_and_version(self):
        self.assertEqual(providers_for("cpu", {}), ("CPUExecutionProvider",))
        server = dict(openvino=True, openvino_version="test")
        self.assertEqual(providers_for("cpu", server), ("OpenVINO-CPU",))
        self.assertNotIn("OpenVINO-CPU", providers_for("gpu", server))
        with self.assertRaisesRegex(ValueError, "версия"):
            providers_for("cpu", dict(openvino=True))

    def test_profile_counts_wait_once_and_rejects_reversed_order(self):
        profile = dict(decodeStart=12, detectStart=14, detectEnd=20, detectorWait=5,
                       classifyStart=21, classifyEnd=27, classifierWait=6, serializeStart=30, serializeEnd=32)
        event = dict(receivedNs=10, profileNs=profile)
        self.assertEqual(stage_times(event, 35), [2, 2, 6, 1, 6, 3, 2, 3, 5, 6])
        profile["detectEnd"] = 13
        with self.assertRaisesRegex(ValueError, "хронология"):
            stage_times(event, 35)

    def test_gpu_meter_groups_processes_without_adding_parallel_engines(self):
        self.assertIsNone(busiest_engine([]))
        rows = [("pid_11_luid_a_eng_0", 40), ("pid_22_luid_a_eng_0", 12), ("pid_33_luid_b_eng_0", 36),
                ("pid_44_luid_a_eng_1", 48)]
        self.assertEqual(busiest_engine(rows), 52)

    def compute(self, reconnects=(), pause=True, timestamps=range(20), age_ms=200, error=False,
                acceptance=False, reset_at=None, duplicate=False):
        with TemporaryDirectory() as folder:
            file = Path(folder)/"events.csv"
            with file.open("w", newline="") as out:
                rows = csv.writer(out)
                rows.writerow("client_ns received_ns type analyzed faces connection tick emit_ns superseded".split())
                rows.writerow([NS//2, NS//2-100, "live_frame", 1, 1, 123, 0, NS//3, 0])
                for i in range(20):
                    now = NS + i * (NS//5)
                    if i in reconnects:
                        rows.writerow([now, "", "reconnecting", 0, 0, "", "", "", ""])
                    if i in timestamps:
                        connection = 124 if reset_at is not None and i >= reset_at else 123
                        tick = 9 if duplicate and i == 10 else i
                        rows.writerow([now, now - 100, "live_frame", 1, 1, connection, tick, now - age_ms*10**6, 0])
                if error:
                    rows.writerow([now, "", "error", 0, 0, "", "", "", ""])
            return evaluate(file, NS, NS*5, dict(pause_ns=2*NS, resume_ns=3*NS) if pause else {},
                            acceptance=acceptance)

    def test_outage_requires_new_connection_in_acceptance(self):
        samples = set(range(20)) - set(range(5, 10))
        self.assertTrue(self.compute([5], timestamps=samples, acceptance=True, reset_at=10)["passed"])
        self.assertFalse(self.compute([5], timestamps=samples, acceptance=True)["passed"])
        self.assertFalse(self.compute([5], timestamps=samples, acceptance=True, reset_at=3)["passed"])
        self.assertFalse(self.compute([5], timestamps=samples, acceptance=True, reset_at=13)["passed"])
        self.assertFalse(self.compute([5], acceptance=True, reset_at=10)["passed"])

    def test_repeated_frame_cannot_raise_accepted_rate(self):
        with self.assertRaisesRegex(ValueError, "Повтор кадра"):
            self.compute(pause=False, acceptance=True, duplicate=True)

    def test_planned_outage_only(self):
        normal = self.compute([5], timestamps=set(range(20))-set(range(5,10)))
        self.assertEqual(normal["fps"], 5)
        self.assertEqual(normal["full_fps"], 3.75)
        self.assertTrue(normal["passed"])
        self.assertEqual(normal["recovery_ms"], 200)
        self.assertFalse(self.compute([5,6])["passed"])
        self.assertFalse(self.compute([])["passed"])
        self.assertFalse(self.compute([5], timestamps=range(11))["passed"])

    def test_worst_case(self):
        self.assertTrue(self.compute(pause=False, age_ms=500)["passed"])
        self.assertFalse(self.compute(pause=False, age_ms=501)["passed"])
        self.assertFalse(self.compute(pause=False, timestamps=[])["passed"])
        self.assertFalse(self.compute([2], pause=False)["passed"])
        self.assertFalse(self.compute(pause=False, age_ms=-1)["passed"])
        self.assertFalse(self.compute(pause=False, error=True)["passed"])


class TestAcceptance(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.write(self.root / "server.json", dict(opencv_threads=1, batch_dml=True))
        self.trials = [self.root / str(n) for n in range(1, 4)]
        for n, folder in enumerate(self.trials, 1):
            folder.mkdir()
            begin = n * 2000 * NS
            cfg = dict(model="afew", device="gpu", host="test", warmup=120, seconds=1800, channels=20,
                       fps=5, limit_preview=False, start_ns=begin, end_ns=begin+1800*NS)
            self.write(folder / "config.json", cfg)
            self.write(folder / "fault.json", dict(pause_ns=begin+900*NS, resume_ns=begin+905*NS))
            (folder / "resources.csv").write_text(
                "client_ns,cpu_pct,ram_used_mib\n" + "".join(f"{begin+t*NS},10,4000\n" for t in (-119, 1, 1801)))
            channels = []
            for camera in range(1, 21):
                (folder / f"camera-{camera:02}.csv").touch()
                frames = 8975 if camera == 1 else 9000
                channels.append(dict(camera=camera, frames=frames, failure=None, missing_stamps=0,
                                     events=dict(live_frame=frames, analyzed=frames, reconnecting=int(camera == 1))))
            self.write(folder / "result.json", dict(config=cfg, channels=channels))

    @staticmethod
    def write(path, data):
        path.write_text(json.dumps(data), encoding="utf-8")

    @staticmethod
    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    def check(self, expected, *, acceptance=True):
        # Отдельно проверяем объединение повторов без записи полумиллиона кадров на диск.
        def metrics(file, begin, end, fault, *, acceptance):
            return dict(total=8975 if fault else 9000, fps=5, age_ms=dict(p95=400),
                        planned=int(bool(fault)), unexpected=0, error_events=0, passed=True)

        args = ["--acceptance"] if acceptance else []
        with patch("tools.assess.evaluate", metrics), redirect_stdout(StringIO()) as output:
            code = main([*args, str(self.root)])
        self.assertEqual(code, 0 if expected else 1, output.getvalue())
        path = self.root / "acceptance.json"
        if acceptance:
            data = self.read(path)
            self.assertEqual(data["passed"], expected)
            self.assertEqual(bool(data["errors"]), not expected)
            return data
        self.assertFalse(path.exists())

    def test_complete_repeats_and_failed_subscription(self):
        summary = self.check(True)
        self.assertEqual(summary["strict_5fps_channels"], 60)
        result = self.trials[1] / "result.json"
        data = self.read(result)
        data["channels"][5]["failure"] = "timeout"
        self.write(result, data)
        summary = self.check(False)
        self.assertEqual(summary["passed_channels"], 59)
        self.assertTrue(summary["trials"][2]["passed"])
        self.assertFalse(self.read(self.trials[1] / "assessment.json")["channels"][5]["passed"])

    def install_stand(self, server, profile=None, *, model="afew", detector=YUNET):
        hashes = {p.name: value for p, value in pinned_inputs(model).items()}
        hashes.update({"backend/video.py": "a" * 64, "tools/load.py": "a" * 64})
        stand = dict(server=server, provider="DmlExecutionProvider", model_file=EXPRESSIONS, detector_file=detector,
                     sha256=hashes)
        if profile is not None:
            stand["profile"] = profile
        for folder in self.trials:
            data = self.read(folder / "result.json")
            data["config"]["model"] = model
            data["config"]["stand"] = data["stand_after"] = stand
            self.write(folder / "config.json", data["config"])
            self.write(folder / "result.json", data)
        return hashes

    def test_classifier_file_does_not_determine_detector(self):
        server = dict(opencv_threads=1, batch_dml=False, profile=False, probe_version=3)
        self.write(self.root / "server.json", server)
        model = "afew-localizer"
        with patch.dict(CATALOG, {model: EXPRESSIONS}):
            profile = expected_profile(model, "gpu")
            hashes = self.install_stand(server, profile, model=model, detector=YUNET_EP)
            self.assertEqual(hashes[YUNET_EP], MODELS[YUNET_EP][1])
            self.assertNotIn(YUNET, hashes)
            self.check(True)
            folder = self.trials[0]
            data = self.read(folder / "result.json")
            data["stand_after"]["sha256"][YUNET_EP] = MODELS[YUNET][1]
            data["config"]["stand"] = data["stand_after"]
            self.write(folder / "result.json", data)
            self.write(folder / "config.json", data["config"])
            self.assertIn(YUNET_EP, self.check(False)["errors"][0])
            self.install_stand(server, profile, model=model, detector=YUNET)
            self.assertIn("файлы весов", self.check(False)["errors"][0])

    def test_all_repeats_must_match_expected_model_profile(self):
        server = dict(opencv_threads=1, batch_dml=False, profile=False, probe_version=3)
        self.write(self.root / "server.json", server)
        profile = expected_profile("afew", "gpu")
        self.install_stand(server, profile)
        self.check(True)
        for field, value in (("geometry", "изменена"), ("windowSeconds", True),
                             ("detectorThreshold", 0.1), ("sha256", {}), ("model", "vgaf"), ("device", "cpu")):
            with self.subTest(field=field):
                # Подмена во всех трёх повторах пройдёт простую сверку журналов друг с другом.
                self.install_stand(server, {**profile, field: value})
                self.assertIn("Профиль", self.check(False)["errors"][0])
        self.install_stand(server)
        self.assertIn("Профиль", self.check(False)["errors"][0])

    def test_changed_hash_or_provider_invalidates_series(self):
        server = dict(opencv_threads=1, batch_dml=False, profile=False, probe_version=2)
        self.write(self.root / "server.json", server)
        self.check(False)
        hashes = self.install_stand(server)
        self.check(True)
        first, second, _ = self.trials
        changed = self.read(first / "result.json")
        changed["stand_after"]["provider"] = "CPUExecutionProvider"
        self.write(first / "result.json", changed)
        self.check(False)
        changed["stand_after"]["provider"] = "DmlExecutionProvider"
        self.write(first / "result.json", changed)
        changed = self.read(second / "result.json")
        changed["stand_after"]["sha256"][EXPRESSIONS] = "b" * 64
        changed["config"]["stand"] = changed["stand_after"]
        self.write(second / "result.json", changed)
        self.write(second / "config.json", changed["config"])
        self.assertIn("SHA-256", self.check(False)["errors"][0])
        changed["stand_after"]["sha256"][EXPRESSIONS] = hashes[EXPRESSIONS]
        changed["stand_after"]["sha256"]["tools/load.py"] = "b" * 64
        self.write(second / "result.json", changed)
        self.write(second / "config.json", changed["config"])
        self.assertIn("хеши", self.check(False)["errors"][0])

    def test_incomplete_repeats_and_duplicate_id(self):
        first, second, third = self.trials
        (first / "fault.json").unlink()
        result = second / "result.json"
        data = self.read(result)
        data["channels"][-1]["camera"] = 1
        self.write(result, data)
        (third / "result.json").unlink()
        self.assertEqual(len(self.check(False)["errors"]), 3)

    def test_inconsistent_reconnect_counters(self):
        result = self.trials[0] / "result.json"
        data = self.read(result)
        data["channels"][0]["events"]["reconnecting"] = 0
        data["channels"][1]["events"] = None
        self.write(result, data)
        self.assertEqual(self.check(False)["passed_channels"], 58)

    def test_wrong_window_and_pause(self):
        first, second, third = self.trials
        fault = first / "fault.json"
        data = self.read(fault)
        data["resume_ns"] += NS
        self.write(fault, data)
        result = second / "result.json"
        data = self.read(result)
        data["config"]["end_ns"] -= NS
        self.write(result, data)
        self.write(second / "config.json", data["config"])
        (third / "camera-12.csv").unlink()
        self.assertEqual(len(self.check(False)["errors"]), 3)

    def test_mixed_models_and_missing_repeat(self):
        result = self.trials[1] / "result.json"
        data = self.read(result)
        data["config"]["model"] = "vgaf"
        self.write(result, data)
        self.write(self.trials[1] / "config.json", data["config"])
        self.check(False)
        with TemporaryDirectory(dir=self.root) as extra:
            self.trials[2].rename(Path(extra) / "nested")
            self.assertIn("result.json", str(self.check(False)["errors"]))
        self.assertIn("три повтора", str(self.check(False)["errors"]))

    def test_pilot_without_fault_is_not_acceptance(self):
        for folder in self.trials:
            (folder / "fault.json").unlink()
            result = folder / "result.json"
            data = self.read(result)
            data["channels"][0]["frames"] = 9000
            self.write(result, data)
        self.check(True, acceptance=False)
        self.assertEqual(self.read(self.trials[0] / "assessment.json")["mode"], "pilot")
        self.check(False)
