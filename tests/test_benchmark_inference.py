import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.benchmark_inference import REQUESTS, WARMUP, make_workload


class InferenceWorkloadTests(unittest.TestCase):
    def test_histories_use_original_ids_and_end_before_the_target(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "queries.npz"
            workload = Path(directory) / "workload.npz"
            catalog = np.arange(600) + 1000
            items = np.arange(len(catalog))
            starts = np.array([0, 300, 600])
            targets = np.r_[1:300, 301:600]
            np.savez(archive, catalog=catalog, items=items, boundaries=starts, test=targets)
            lengths = make_workload(archive, workload)
            with np.load(workload) as data:
                sampled = data["targets"]
                self.assertEqual(len(np.unique(sampled)), REQUESTS + WARMUP)
                self.assertEqual(len(lengths), REQUESTS)
                for target, row, length in zip(sampled, data["history"], data["lengths"]):
                    start = max(target // 300 * 300, target - 32)
                    np.testing.assert_array_equal(row[:length], catalog[start:target])
            make_workload(archive, workload)
            with np.load(workload) as data:
                np.testing.assert_array_equal(sampled, data["targets"])
