import unittest

from tools.corpus import validate


class CorpusTest(unittest.TestCase):
    def test_isolation(self):
        first = dict(id="A", participant="P1", scene="S1", split="train", origin="local", rights="consent",
                     path="a.mp4", member="", sha256="a" * 64, expression="neutral")
        second = dict(first, id="B", participant="P2", scene="S2", split="test", sha256="b" * 64, path="b.mp4")
        validate([first, second])
        for key in ("participant", "scene", "id", "sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate([first, {**second, key: first[key]}])
        for key in ("origin", "rights"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate([{**first, key: ""}])
