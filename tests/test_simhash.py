import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fourtherecord.simhash import encode, quantize


class SimHashTests(unittest.TestCase):
    def test_equation_one_bit_order_and_zero_projection(self):
        planes = np.array([[[1, 0], [0, 1], [-1, 0]],
                           [[0, 1], [1, 0], [0, -1]]])
        codes = encode(np.array([[2, 0], [-1, 1]]), planes)
        np.testing.assert_array_equal(codes, [[1, 2], [6, 1]])
        self.assertEqual(codes.dtype, np.uint8)

    def test_saved_planes_encode_new_tracks_in_the_same_space(self):
        with TemporaryDirectory() as directory:
            prepared = Path(directory)
            audio = np.random.default_rng(42).standard_normal((12, 8), dtype=np.float32)
            audio[7] = audio[8]
            ids = np.arange(len(audio))[::-1]
            np.save(prepared / "item_ids.npy", ids)
            np.save(prepared / "audio.npy", audio)
            output = prepared / "simhash.npz"
            quantize(prepared, output)
            with np.load(output) as artifact:
                codes = artifact["codes"]
                np.testing.assert_array_equal(artifact["item_ids"], ids)
                np.testing.assert_array_equal(encode(audio[[7]], artifact["hyperplanes"]), artifact["raw_codes"][[7]])
                self.assertEqual(len(np.unique(codes, axis=0)), len(ids))
                self.assertFalse(np.array_equal(codes[7], artifact["raw_codes"][7]))
                self.assertEqual(codes.shape, (len(ids), 4))
                self.assertLess(codes.max(), 128)
            quantize(prepared, output)
            with np.load(output) as artifact:
                np.testing.assert_array_equal(artifact["codes"], codes)
