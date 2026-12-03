import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from fourtherecord.queries import build, windows


class QueryTests(unittest.TestCase):
    def test_histories_cross_splits_and_respect_user_boundaries(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            np.save(root / "item_ids.npy", [10, 20, 30])
            for i, name in enumerate(("train", "validation", "test")):
                pq.write_table(pa.table({"uid": [2, 1, 1], "timestamp": [3*i, 3*i, 3*i+1],
                                         "item_id": [20, 10, 30]}), root / f"{name}.parquet")
            build(root, root / "queries.npz")
            with np.load(root / "queries.npz") as pack:
                data = dict(pack)
            h, lengths = windows(data, data["test"])
            np.testing.assert_array_equal(lengths, [4, 5, 2])
            np.testing.assert_array_equal(h[0], [0, 2, 0, 2, 0])
            np.testing.assert_array_equal(h[-1], [1, 1, 0, 0, 0])
