import unittest

import numpy as np

from fourtherecord.collisions import resolve_collisions


class CollisionTests(unittest.TestCase):
    def test_reserved_codes_distance_and_input_order(self):
        raw = np.array([[0, 0, 0, 0]] * 2 + [[0, 0, 0, 1]], dtype=np.uint8)
        ids = np.array([20, 10, 30])
        for centers, expected in [(None, 2), (np.tile([0., 1., 5., 2.], (4, 1))[:, :, None], 3)]:
            codes = resolve_collisions(ids, raw, 4, centers)
            np.testing.assert_array_equal(codes[1:], raw[1:])
            np.testing.assert_array_equal(codes[0], [0, 0, 0, expected])
            np.testing.assert_array_equal(resolve_collisions(ids[::-1], raw[::-1], 4, centers), codes[::-1])

    def test_full_space_and_overflow(self):
        raw = np.zeros((16, 4), dtype=np.uint8)
        codes = resolve_collisions(np.arange(16), raw, 2)
        self.assertEqual(len(np.unique(codes, axis=0)), 16)
        with self.assertRaisesRegex(ValueError, "capacity"):
            resolve_collisions(np.arange(17), np.zeros((17, 4), dtype=np.uint8), 2)
