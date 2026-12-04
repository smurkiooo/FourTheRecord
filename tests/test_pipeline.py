import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from fourtherecord import download
from fourtherecord.prepare import prepare, windows
from fourtherecord.quantize import quantize


class PipelineTests(unittest.TestCase):
    def test_download_checks_cache_and_repairs_corruption(self):
        data = b"example"
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            path = root / "example"
            files = {path.name: (len(data), hashlib.sha256(data).hexdigest())}
            with patch.object(download, "FILES", files), patch.object(
                download, "hf_hub_download", side_effect=lambda **kw: path.write_bytes(data)
            ) as fetch:
                download.download(root)
                download.download(root)
                path.write_bytes(b"damaged")
                download.download(root)
                self.assertEqual(fetch.call_count, 2)
                self.assertTrue(fetch.call_args.kwargs["force_download"])
                self.assertEqual(fetch.call_args.kwargs["revision"], download.REVISION)

    def test_offset_rebuilds_cohort_and_catalog_from_earlier_training_window(self):
        day = 86400
        end = 300 * day
        early = windows(end - 56 * day)
        late = windows(end)
        early_test = early["test"][0]
        self.assertLess(early_test, late["train"][1])
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            path = root / download.LISTENS
            path.parent.mkdir(parents=True)
            pq.write_table(pa.table({
                "uid": [1, 1, 1, 2, 2],
                "timestamp": [early["train"][0], early_test, end - 5, early_test, early_test + 5],
                "item_id": [10, 20, 20, 20, 20],
                "played_ratio_pct": [90] * 5, "is_organic": [1] * 5,
            }), path)
            pq.write_table(pa.table({"item_id": [10, 20], "normalized_embed": [[1.], [1.]]}),
                           root / download.AUDIO)
            for offset, expected in ((56, [10]), (0, [20])):
                out = root / str(offset)
                prepare(root, out, offset_days=offset)
                np.testing.assert_array_equal(np.load(out / "item_ids.npy"), expected)
            early_targets = pq.read_table(root / "56" / "test_full.parquet")
            self.assertEqual(early_targets["uid"].to_pylist(), [1])
            self.assertEqual(early_targets["item_id"].to_pylist(), [20])

    def test_temporal_pipeline_and_codes(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            path = root / download.LISTENS
            path.parent.mkdir(parents=True)
            end = 200 * 86400
            splits = windows(end)
            train, train_end = splits["train"]
            valid, valid_end = splits["validation"]
            test, _ = splits["test"]
            rows = [
                (1, train, 1, 100), (1, train, 1, 75),
                (1, train + 5, 2, 50), (1, train + 10, 3, 110),
                (1, train + 15, 1, 99), (1, train + 15, 2, 98),
                (1, train + 20, 4, 49), (1, train + 25, 8, None),
                (1, train + 30, 5, 70), (1, train + 35, 6, 75),
                (1, train_end, 2, 70), (1, valid, 1, 90),
                (1, valid_end, 3, 80), (1, test, 2, 80),
                (1, test + 5, 7, 80), (2, end - 5, 1, 100),
            ]
            columns = ["uid", "timestamp", "item_id", "played_ratio_pct"]
            events = {key: pa.array(col, type=pa.uint32()) for key, col in zip(columns, zip(*rows))}
            events["is_organic"] = [0, 1] + [1] * (len(rows) - 2)
            pq.write_table(pa.table(events), path)
            pq.write_table(pa.table({
                "item_id": pa.array([1, 2, 3, 5, 5, 6, 7], type=pa.uint32()),
                "normalized_embed": [[1., 0.], [0., 1.], [-1., 0.], [1., 1.],
                                     [1., -1.], [0., 0.], [2., 2.]],
            }), root / download.AUDIO)
            out = root / "prepared"
            prepare(root, out, batch_size=1)
            for name, expected in [("train", [1, 2, 3]), ("validation", [1]), ("test", [2])]:
                self.assertEqual(pq.read_table(out / f"{name}.parquet")["item_id"].to_pylist(), expected)
            self.assertEqual(pq.read_table(out / "train.parquet")["is_organic"].to_pylist(), [2, 1, 1])
            self.assertEqual(pq.read_table(out / "test_full.parquet")["item_id"].to_pylist(), [2, 7])
            before = np.load(out / "audio.npy")
            result = root / "codes.npz"
            quantize(out, result, k=2)
            with np.load(result) as pack:
                np.testing.assert_array_equal(pack["item_ids"], [1, 2, 3])
                codes = pack["codes"]
                self.assertEqual(codes.dtype, np.uint8)
                self.assertEqual(codes.shape, (3, 4))
                residual = before.copy()
                for level, centers in enumerate(pack["centers"]):
                    distances = np.linalg.norm(residual[:, None, :] - centers, axis=2)
                    chosen = pack["raw_codes"][:, level]
                    np.testing.assert_allclose(distances[np.arange(3), chosen], distances.min(axis=1))
                    residual -= centers[chosen]
            np.testing.assert_array_equal(np.load(out / "audio.npy"), before)
