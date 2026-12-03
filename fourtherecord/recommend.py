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


@torch.inference_mode()
def recommend(model, catalog, history):
    # Training histories contain only events in the fixed catalog.
    raw = np.asarray(history)
    indices = np.searchsorted(catalog, raw)
    known = indices < len(catalog)
    indices = indices[known]
    items = indices[catalog[indices] == raw[known]][-32:]
    if not len(items):
        raise ValueError("History contains no tracks from the model catalog")
    state = model(torch.from_numpy(items[None, :]), torch.tensor([len(items)]))
    scores = model.scores(state)[0]
    ranked = torch.argsort(scores, descending=True, stable=True)[:20]
    return catalog[ranked.numpy()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("history", type=int, nargs="+")
    args = parser.parse_args()
    model, ids = load_package(args.package)
    print(*recommend(model, ids, args.history))
