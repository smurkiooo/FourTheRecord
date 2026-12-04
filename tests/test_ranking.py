import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from fourtherecord.recommend import load_package, recommend
from fourtherecord.ranking import Ranker, evaluate, evaluate_metrics, hit_at_20, load_codes, run


class RankingTests(unittest.TestCase):
    def test_exact_factored_scores_and_cutoff_ties(self):
        torch.manual_seed(17)
        codes = torch.randint(0, 128, (31, 4), dtype=torch.uint8)
        codes[20] = codes[19]
        model = Ranker(31, codes)
        h = torch.randn(4, 32)
        torch.testing.assert_close(model.scores(h), h @ model.vectors(torch.arange(31)).T)
        scores = torch.zeros(3, 31)
        scores[2, 30] = 2.
        targets = torch.tensor([19, 20, 30])
        actual = hit_at_20(scores, targets)
        expected = (scores.argsort(descending=True, stable=True)[:, :20] == targets[:, None]).any(1)
        torch.testing.assert_close(actual, expected)

    def test_codebook_sizes_and_highest_token(self):
        for k in (64, 128, 256):
            codes = torch.tensor([[k - 1, 0, 1, 2], [0, k - 1, 2, 1]], dtype=torch.uint8)
            model = Ranker(2, codes, k=k)
            h = torch.randn(3, 32)
            torch.testing.assert_close(model.scores(h), h @ model.vectors(torch.arange(2)).T)

    def test_user_weighting(self):
        class FixedScores:
            def __call__(self, h, lengths):
                return h
            def scores(self, h):
                return torch.zeros(len(h), 21)
        # Equal scores put the targets at ranks 1, 10, 11, 20 and 21.
        data = dict(users=np.array([1, 1, 2, 2, 2, 2, 2]), boundaries=np.array([0, 2, 7]),
                    items=np.array([0, 0, 0, 9, 10, 19, 20]))
        metrics, rows = evaluate_metrics(FixedScores(), data, np.array([1, 3, 4, 5, 6]))
        self.assertEqual(metrics["hr20"], (1 + 3 / 4) / 2)
        self.assertEqual(metrics["hr10"], (1 + 1 / 4) / 2)
        self.assertAlmostEqual(metrics["ndcg10"], (1 + 1 / np.log2(11) / 4) / 2)
        np.testing.assert_array_equal(rows, [[1, 1, 1], [2, 3, 4]])

    def test_package_roundtrip_and_paired_control(self):
        catalog = np.arange(32, dtype=np.uint32)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            queries = root / "queries.npz"
            np.savez(queries, catalog=catalog, items=np.arange(32, dtype=np.int32),
                     users=np.zeros(32, dtype=np.uint32), boundaries=[0, 32],
                     train=np.arange(1, 20), validation=np.arange(20, 26), test=np.arange(26, 32))
            codes = np.arange(128, dtype=np.uint8).reshape(32, 4)
            pack = root / "ids.npz"
            np.savez(pack, item_ids=catalog, codes=codes)
            shuffled = load_codes(pack, "codes", True, catalog).numpy()
            np.testing.assert_array_equal(shuffled, np.random.default_rng(103).permutation(codes))
            with self.assertRaisesRegex(ValueError, "catalogs differ"):
                load_codes(pack, "codes", False, catalog[::-1])
            for name, tokenizer in [("dense", None), ("semantic", pack)]:
                out = root / name
                run(Namespace(queries=queries, output=out, seed=17, threads=1, tokenizer=tokenizer,
                              width=8, k=128, shuffle=False, code_key="codes", epochs=1, test=True))
                restored, ids = load_package(out / "model.pt")
                np.testing.assert_array_equal(ids, catalog)
                ranks = recommend(restored, ids, [999, 15, 16, 999])
                self.assertEqual(len(np.unique(ranks)), 20)
                np.testing.assert_array_equal(ranks, recommend(restored, ids, [15, 16]))
                with self.assertRaisesRegex(ValueError, "no tracks"):
                    recommend(restored, ids, [999])
                with np.load(queries) as data:
                    _, rows = evaluate(restored, dict(data), data["test"])
                np.testing.assert_array_equal(rows, np.load(out / "test_users.npy"))
