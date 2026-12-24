"""Проверки фиксации без весов, видео, реальных архивов и запуска распознавания."""
import json
import os
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from tools import holdout


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.marker = root / "test-opened.json"
        self.args = Namespace(lock=root / "lock.json", out=root / "first", data=root,
                              actors=["closed"], models=["afew"], threads=2, evidence=[Path(__file__)])
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.dict(os.environ, FM_OPENVINO="1"))
        self.enterContext(patch.object(holdout, "version", return_value="fixture"))
        self.enterContext(patch.object(holdout, "cv2")).getNumThreads.return_value = 2
        self.enterContext(patch.object(holdout.ravdess, "SPLITS", {"test": ("closed",), "validation": ("valid",)}))
        self.enterContext(patch.object(holdout.ravdess, "MD5", {"closed": "a", "valid": "b"}))
        self.enterContext(patch.object(holdout.weights, "ensure_weight", return_value=Path(__file__)))
        archive = self.enterContext(patch.object(holdout, "ZipFile"))
        archive.return_value.__enter__.return_value.read.return_value = b""
        self.verify = self.enterContext(patch.object(holdout.ravdess, "verify_archive"))
        self.verify.return_value = [("02-01-03-01-01-01-fiction.mp4", "fixture")]
        frames = [dict(time=0, faces=[dict(box=[0, 0, 1, 1], expression="happiness")])]
        self.enterContext(patch.object(holdout.video, "analyze_video", return_value=frames))
        self.provider = "OpenVINO-CPU"
        self.runtime = self.enterContext(patch.object(holdout.runtime, "Runtime"))
        self.runtime.return_value.get.side_effect = self.session

    def session(self, model, device):
        provider = "CPUExecutionProvider" if os.environ["FM_OPENVINO"] == "0" else self.provider
        return SimpleNamespace(profile=holdout.runtime.expected_profile(model, device),
                               classifier=SimpleNamespace(get_providers=lambda: [provider]))

    def test_same_lock_cannot_open_another_output(self):
        holdout.freeze(self.args)
        holdout.evaluate(self.args)
        first = self.marker.read_bytes()
        record = json.loads(first)
        self.assertEqual(record["sha256_lock"], sha256(self.args.lock.read_bytes()).hexdigest())
        self.assertEqual(record["output"], "first")
        result = json.loads((self.args.out / "result.json").read_bytes())
        self.assertEqual(result["sha256_lock"], record["sha256_lock"])
        self.args.out = self.args.out.with_name("second")
        with self.assertRaises(FileExistsError):
            holdout.evaluate(self.args)
        self.verify.assert_called_once()
        self.assertEqual(self.marker.read_bytes(), first)

    def test_source_error_keeps_marker_and_prevents_reopening(self):
        holdout.freeze(self.args)
        self.verify.side_effect = ValueError("Ошибка чтения источника")
        with self.assertRaisesRegex(ValueError, "Ошибка чтения"):
            holdout.evaluate(self.args)
        self.assertTrue(self.marker.is_file())
        self.args.out = self.args.out.with_name("retry")
        with self.assertRaises(FileExistsError):
            holdout.evaluate(self.args)
        self.verify.assert_called_once()

    def test_validation_does_not_spend_or_replace_test(self):
        holdout.validate(self.args)
        self.verify.assert_called_once_with(self.args.data / "actorvalid.zip", "valid")
        self.assertFalse(self.marker.exists())
        self.args.out = self.args.out.with_name("second")
        with self.assertRaises(ValueError):
            holdout.evaluate(self.args)
        self.verify.assert_called_once()
        self.assertFalse(self.marker.exists())

    def test_changed_configuration_stops_before_runtime(self):
        holdout.freeze(self.args)
        with patch.dict(os.environ, FM_OPENVINO="0"), self.assertRaises(ValueError):
            holdout.evaluate(self.args)
        self.runtime.assert_not_called()
        self.verify.assert_not_called()
        self.assertFalse(self.marker.exists())

    def test_wrong_provider_does_not_consume_test(self):
        holdout.freeze(self.args)
        self.provider = "CPUExecutionProvider"
        with self.assertRaisesRegex(ValueError, "Провайдер"):
            holdout.evaluate(self.args)
        self.verify.assert_not_called()
        self.assertFalse(self.marker.exists())

    def test_wrong_geometry_does_not_consume_test(self):
        holdout.freeze(self.args)

        def wrong_geometry(model, device):
            session = self.session(model, device)
            session.profile["geometry"] = "eyes"
            return session

        self.runtime.return_value.get.side_effect = wrong_geometry
        with self.assertRaisesRegex(ValueError, "параметры"):
            holdout.evaluate(self.args)
        self.verify.assert_not_called()
        self.assertFalse(self.marker.exists())

    def test_modified_lock_before_opening_does_not_consume_test(self):
        holdout.freeze(self.args)

        def during_setup(model, device):
            # Даже смена сериализации изменяет контрольную сумму исходных байтов.
            with self.args.lock.open("ab") as file:
                file.write(b"\n")
            return self.session(model, device)

        self.runtime.return_value.get.side_effect = during_setup
        with self.assertRaisesRegex(ValueError, "файл фиксации"):
            holdout.evaluate(self.args)
        self.verify.assert_not_called()
        self.assertFalse(self.marker.exists())

    def test_modified_lock_during_read_keeps_original_marker_and_no_report(self):
        holdout.freeze(self.args)
        original = self.args.lock.read_bytes()

        def during_read(path, actor):
            lock = json.loads(original)
            lock["opencv_threads"] = 8
            self.args.lock.write_text(json.dumps(lock), encoding="utf-8")
            return self.verify.return_value

        self.verify.side_effect = during_read
        with self.assertRaisesRegex(ValueError, "файл фиксации"):
            holdout.evaluate(self.args)
        self.assertEqual(json.loads(self.marker.read_bytes())["sha256_lock"], sha256(original).hexdigest())
        self.assertFalse((self.args.out / "result.json").exists())
