import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from fourtherecord.full_stream import evaluate
from fourtherecord.ranking import Ranker


class FullStreamTests(unittest.TestCase):
    def test_denominators_history_and_source_slices(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            np.save(folder / "item_ids.npy", np.array([10, 20]))
            (folder / "manifest.json").write_text(json.dumps({"windows": {}}))

            def write(name, events):
                fields = ["uid", "timestamp", "item_id", "is_organic"]
                pq.write_table(pa.table(dict(zip(fields, zip(*events)))), folder / f"{name}.parquet")

            write("train", [(1, 1, 10, 1)])
            write("validation", [(1, 2, 20, 1)])
            write("test_full", [(1, 3, 10, 1), (1, 4, 99, 0), (1, 5, 10, 2),
                                (2, 3, 10, 1), (2, 4, 99, 0), (3, 3, 99, 0)])
            model = Ranker(2)
            model.embedding.weight.data.zero_()
            package = folder / "model.pt"
            torch.save(dict(model=model.state_dict(), catalog=torch.tensor([10, 20])), package)
            results = evaluate(folder, "test", {"dense": package})["models"]
            self.assertAlmostEqual(results["dense"]["full_stream"]["all"]["ndcg10"], 2/9)
            report = results["recency"]
            full = report["full_stream"]
            self.assertEqual(full["all"]["events"], 6)
            self.assertEqual(full["all"]["scorable_events"], 2)
            self.assertAlmostEqual(full["all"]["macro_coverage"], (2/3 + 1/2) / 3)
            self.assertAlmostEqual(full["all"]["hr10"], 2/9)
            self.assertAlmostEqual(full["all"]["ndcg10"], (1 / np.log2(3) + 1) / 9)
            self.assertEqual(full["organic"]["hr10"], 0.5)
            self.assertEqual(full["recommended"]["hr10"], 0)
            self.assertEqual(full["mixed"]["hr10"], 1)
            self.assertEqual(report["catalog"]["all"]["hr10"], 1)
            self.assertIsNone(report["catalog"]["recommended"]["hr10"])
