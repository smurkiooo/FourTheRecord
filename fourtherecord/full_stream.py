"""Evaluate every cleaned event in a period, including targets outside the serving catalog."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from .queries import windows
from .ranking import batch, target_ranks
from .recommend import load_package


def evaluation_data(prepared, split):
    """Match full-stream targets to their positions in the model's catalog history."""
    catalog = np.load(prepared / "item_ids.npy")
    columns = ["uid", "timestamp", "item_id"]
    full = pq.read_table(prepared / f"{split}_full.parquet")
    users, timestamps, items = (full[key].to_numpy() for key in columns)
    known = np.isin(items, catalog)
    previous = ["train"] if split == "validation" else ["train", "validation"]
    tables = [pq.read_table(prepared / f"{name}.parquet", columns=columns) for name in previous]
    catalog_events = full.filter(known)
    tables.append(catalog_events)
    uid, ts, item = (np.concatenate([table[key].to_numpy() for table in tables]) for key in columns)
    prior = len(uid) - known.sum()
    if prior and len(full) and ts[:prior].max() >= timestamps.min():
        raise ValueError("History period overlaps target period")
    order = np.lexsort((ts, uid))
    uid, ts = uid[order], ts[order]
    if np.any((uid[1:] == uid[:-1]) & (ts[1:] <= ts[:-1])):
        raise ValueError("Ambiguous catalog history")
    rows = np.searchsorted(catalog, item[order])
    np.testing.assert_array_equal(catalog[rows], item[order])
    starts = np.r_[True, uid[1:] != uid[:-1]] if len(uid) else np.array([], dtype=bool)
    # Sorting retains the original full-stream row through its pre-sort index.
    positions = np.flatnonzero((order >= prior) & ~starts)
    full_indices = np.flatnonzero(known)[order[positions] - prior]
    data = dict(items=rows.astype(np.int32), boundaries=np.r_[np.flatnonzero(starts), len(uid)])
    return catalog, data, positions, full_indices, users, full["is_organic"].to_numpy(), known


def recency_ranks(history, lengths, targets):
    """Rank distinct catalog tracks by their latest occurrence in the last 32 plays."""
    ranks = np.full(len(targets), np.inf)
    for i, (row, length, target) in enumerate(zip(history, lengths, targets)):
        seen = set()
        for item in row[:length][::-1]:
            seen.add(item)
            if item == target:
                ranks[i] = len(seen)
                break
    return ranks


def summarize(users, flags, known, scorable, ranks):
    result = {}
    for name, mask in (("all", np.ones(len(users), dtype=bool)), ("organic", flags == 1),
                       ("recommended", flags == 0), ("mixed", flags == 2)):
        subset = ranks[mask]
        _, inverse, counts = np.unique(users[mask], return_inverse=True, return_counts=True)

        def macro(values):
            return float((np.bincount(inverse, weights=values) / counts).mean()) if len(counts) else None

        result[name] = dict(events=len(subset), listeners=len(counts),
                            catalog_events=int(known[mask].sum()), scorable_events=int(scorable[mask].sum()),
                            macro_coverage=macro(known[mask]), hr20=macro(subset <= 20),
                            hr10=macro(subset <= 10), ndcg10=macro((subset <= 10) / np.log2(1 + subset)))
    return result


@torch.inference_mode()
def evaluate(prepared, split, packages):
    catalog, data, positions, full_indices, users, flags, known = evaluation_data(prepared, split)
    scorable = np.zeros(len(users), dtype=bool)
    scorable[full_indices] = True
    models = {}
    package_info = {}
    for name, path in packages.items():
        model, ids = load_package(path)
        np.testing.assert_array_equal(catalog, ids)
        models[name] = model
        with path.open("rb") as stream:
            package_info[name] = dict(bytes=path.stat().st_size, sha256=hashlib.file_digest(stream, "sha256").hexdigest())
    results = {}
    for name, model in [("recency", None), *models.items()]:
        ranks = np.full(len(users), np.inf)
        for start in range(0, len(positions), 128):
            q = positions[start:start + 128]
            if model is None:
                history, lengths = windows(data, q)
                values = recency_ranks(history, lengths, data["items"][q])
            else:
                history, lengths, targets = batch(data, q)
                scores = model.scores(model(history, lengths))
                if not scores.isfinite().all():
                    raise ValueError("Non-finite catalog scores")
                values = target_ranks(scores, targets).numpy()
            ranks[full_indices[start:start + len(q)]] = values
        results[name] = dict(full_stream=summarize(users, flags, known, scorable, ranks),
                             catalog=summarize(users[scorable], flags[scorable], known[scorable],
                                               scorable[scorable], ranks[scorable]))
    return dict(split=split, windows=json.loads((prepared / "manifest.json").read_text())["windows"],
                catalog_size=len(catalog), packages=package_info, models=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--package", action="append", type=Path, default=[], help="Path to a model.pt")
    args = parser.parse_args()
    packages = {path.parent.name: path for path in args.package}
    if len(packages) != len(args.package) or "recency" in packages:
        parser.error("Use a distinct model directory name for each package")
    torch.set_num_threads(2)
    print(json.dumps(evaluate(args.prepared, args.split, packages), indent=2))
