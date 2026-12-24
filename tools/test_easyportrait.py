import unittest

import numpy as np

from . import easyportrait as data


class EasyPortraitTest(unittest.TestCase):
    def test_one_file_per_person_without_mixing(self):
        rows = [dict(user_id="A", image_name="a2", set="train"),
                dict(user_id="A", image_name="a1", set="train"),
                dict(user_id="B", image_name="b", set="val")]
        counts = dict(train=1, val=1)
        subset, people = data.choose(rows, counts)
        self.assertEqual(people, 2)
        self.assertEqual(subset, data.choose(rows[::-1], counts)[0])
        self.assertEqual([r["user_id"] for r in subset["train"]], ["A"])
        self.assertEqual([r["user_id"] for r in subset["val"]], ["B"])
        with self.assertRaisesRegex(ValueError, "разные части"):
            data.choose([*rows, dict(user_id="B", image_name="b2", set="train")], counts)
        with self.assertRaisesRegex(ValueError, "Недостаточно"):
            data.choose(rows, dict(train=2, val=1))

    def test_mask_excludes_body_and_keeps_boundary_pixels(self):
        mask = np.ones((8, 10), dtype=np.uint8)
        mask[0:4, 3:10] = 2
        mask[4, 3] = 8
        self.assertEqual(data.rectangle(mask), (3, 0, 7, 5))
        with self.assertRaisesRegex(ValueError, "нет отмеченной"):
            data.rectangle(np.ones_like(mask))
        mask[7, 9] = 9
        with self.assertRaisesRegex(ValueError, "разметка"):
            data.rectangle(mask)
