import unittest

import torch

from fourtherecord.ranking import target_ranks
from fourtherecord.recommend import recency_weights
from scripts.recency_bonus import candidate_scores, capped_ranks


class RecencyBonusTests(unittest.TestCase):
    def test_latest_play_half_life_and_padding(self):
        scores = torch.zeros(2, 12)
        h = torch.tensor([[2, 1, 1, 1, 1, 1, 1, 1, 9], [3, 5, 3, 0, 0, 0, 0, 0, 0]])
        weights = recency_weights(scores, h, torch.tensor([9, 3]))
        self.assertEqual(float(weights[0, 2]), 0.5)
        self.assertEqual(float(weights[0, 9]), 1)
        self.assertEqual(float(weights[1, 3]), 1)
        self.assertEqual(float(weights[1, 0]), 0)

    def test_candidate_ranks_match_complete_catalog_with_ties(self):
        random = torch.Generator().manual_seed(7)
        for size in (5, 20, 73):
            scores = torch.randint(0, 4, (60, size), generator=random).float()
            history = torch.randint(size, (60, 32), generator=random)
            lengths = torch.randint(1, 33, (60,), generator=random)
            y = torch.randint(size, (60,), generator=random)
            ids, base, weights = candidate_scores(scores, history, lengths)
            for strength in (0, 2, 64):
                full = scores + strength * recency_weights(scores, history, lengths)
                torch.testing.assert_close(capped_ranks(ids, base + strength * weights, y),
                                           target_ranks(full, y).clamp_max(21))
