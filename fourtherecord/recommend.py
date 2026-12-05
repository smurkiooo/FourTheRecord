"""Rank the fixed catalog for one chronological history of original track IDs."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .ranking import Ranker


def load_package(path):
    package = torch.load(path, map_location="cpu", weights_only=True)
    catalog = package["catalog"].numpy()
    weights = package["model"]
    rows, width = weights["embedding.weight"].shape
    model = Ranker(len(catalog), weights.get("codes"), width, rows // 4 if "codes" in weights else 128)
    model.load_state_dict(weights)
    return model.eval(), catalog


def recency_weights(scores, history, lengths):
    """Decay by half every eight catalog plays. Only the latest occurrence counts."""
    lag = lengths[:, None] - 1 - torch.arange(history.shape[1], device=history.device)
    weights = torch.exp2(-lag.clamp_min(0).to(scores.dtype) / 8).masked_fill(lag < 0, 0)
    return torch.zeros_like(scores).scatter_reduce_(1, history, weights, reduce="amax")


@torch.inference_mode()
def recommend(model, catalog, history, recency_strength=0.0):
    # Training histories contain only events in the fixed catalog.
    raw = np.asarray(history)
    indices = np.searchsorted(catalog, raw)
    known = indices < len(catalog)
    indices = indices[known]
    items = indices[catalog[indices] == raw[known]][-32:]
    if not len(items):
        raise ValueError("History contains no tracks from the model catalog")
    history_rows = torch.from_numpy(items[None, :])
    lengths = torch.tensor([len(items)])
    scores = model.scores(model(history_rows, lengths))
    if recency_strength:
        if not np.isfinite(recency_strength) or recency_strength < 0:
            raise ValueError("Expected finite nonnegative recency strength")
        scores = scores + recency_strength * recency_weights(scores, history_rows, lengths)
    scores = scores[0]
    ranked = torch.argsort(scores, descending=True, stable=True)[:20]
    return catalog[ranked.numpy()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("history", type=int, nargs="+")
    parser.add_argument("--recency-strength", type=float, default=0.0)
    args = parser.parse_args()
    model, ids = load_package(args.package)
    print(*recommend(model, ids, args.history, args.recency_strength))
