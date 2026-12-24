"""Контроль состава RAVDESS без реальных видео и вызовов моделей."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from tools.ravdess import MD5, SPLITS, digest, run, verify_archive, verify_data


class RavdessTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        checksums = patch.dict(MD5)
        checksums.start()
        self.addCleanup(checksums.stop)

    def archive(self, actor, *, skip_last=False, copies=None):
        path = self.folder / f"actor{actor}.zip"
        copies = copies or {}
        with ZipFile(path, "w") as archive:
            for label in range(1, 9):
                for level in range(1, 2 if label == 1 else 3):
                    for statement in (1, 2):
                        for repeat in (2, 1):
                            code = f"01-0{label}-0{level}-0{statement}-0{repeat}-{actor}.mp4"
                            archive.writestr(f"Actor_{actor}/01-{code}", b"audio + video")
                            if not (skip_last and code.startswith("01-08-02-02-02-")):
                                content = copies.get(code, code)
                                archive.writestr(f"Actor_{actor}/02-{code}", content.encode())
        MD5[actor] = digest(path, "md5")
        return path

    def test_splits_partition_and_scoring_cannot_mix_test_and_training(self):
        actors = [person for group in SPLITS.values() for person in group]
        self.assertEqual(sorted(actors), sorted(MD5))
        self.assertEqual(len(set(MD5.values())), 24)
        with self.assertRaisesRegex(ValueError, "одной части"):
            run(self.folder, self.folder / "result", ["03", "19"], ["cpu"])

    def test_manifest_has_only_compatible_clips(self):
        self.archive("03")
        self.archive("24")
        manifest = verify_data(self.folder, ["03", "24"])
        self.assertEqual(manifest["unique_clips"], 104)
        self.assertEqual(manifest["actors"]["03"]["split"], "train")
        self.assertEqual(manifest["actors"]["24"]["split"], "test")
        for clip in manifest["actors"]["24"]["clips_sha256"]:
            self.assertTrue(clip.startswith("02-01-"))
            self.assertFalse(clip.startswith("02-01-02-"))

    def test_exact_repeat_is_reported_once_and_removed_from_all_consumers(self):
        first = "01-03-01-02-01-07.mp4"
        second = "01-03-01-02-02-07.mp4"
        path = self.archive("07", copies={second: first})
        clips = dict(verify_archive(path, "07"))
        manifest = verify_data(self.folder, ["07"])
        hashes = manifest["actors"]["07"]["clips_sha256"]
        self.assertEqual(len(clips), 51)
        self.assertEqual(manifest["unique_clips"], 51)
        self.assertEqual(clips.keys(), hashes.keys())
        self.assertNotIn("02-" + second, clips)
        value = hashes["02-" + first]
        self.assertEqual(manifest["excluded_repeats"], [
            dict(kept="02-" + first, dropped="02-" + second, kept_sha256=value, dropped_sha256=value)])

    def test_identical_contents_across_actors_are_rejected_even_for_different_repeats(self):
        self.archive("03")
        self.archive("19", copies={"01-03-01-02-02-19.mp4": "01-03-01-02-01-03.mp4"})
        with self.assertRaisesRegex(ValueError, "Совпало содержимое"):
            verify_data(self.folder, ["03", "19"])

    def test_same_actor_but_other_label_level_or_statement_is_rejected(self):
        first = "01-03-01-01-01-07.mp4"
        for code in ("01-04-01-01-02-07.mp4", "01-03-02-01-02-07.mp4", "01-03-01-02-02-07.mp4"):
            with self.subTest(code=code):
                path = self.archive("07", copies={code: first})
                with self.assertRaisesRegex(ValueError, "Совпало содержимое"):
                    verify_archive(path, "07")

    def test_incomplete_or_damaged_archive(self):
        path = self.archive("17", skip_last=True)
        with self.assertRaisesRegex(ValueError, "52 разных"):
            verify_archive(path, "17")
        with path.open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Контрольная сумма"):
            verify_archive(path, "17")
