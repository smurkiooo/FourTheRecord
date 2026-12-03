"""Build next-track targets with rolling, strictly chronological listening histories."""

import argparse
import hashlib
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow.parquet as pq

from .prepare import OUTPUT

SPLITS = ("train", "validation", "test")
QUERIES = Path("artifacts/queries.npz")


def build(prepared=OUTPUT, output=QUERIES):
    catalog = np.load(prepared / "item_ids.npy")
    if len(catalog) < 2 or np.any(catalog[1:] <= catalog[:-1]):
        raise ValueError("Expected at least two catalog IDs in increasing order")
    columns = []
    for split, name in enumerate(SPLITS):
        table = pq.read_table(prepared / f"{name}.parquet", columns=["uid", "timestamp", "item_id"])
        columns.append(tuple(table[key].to_numpy() for key in table.column_names)
                       + (np.full(len(table), split, dtype=np.uint8),))
    uid, ts, item, split = (np.concatenate(parts) for parts in zip(*columns))
    order = np.lexsort((ts, uid))
    uid, ts, item, split = (col[order] for col in (uid, ts, item, split))
    rows = np.searchsorted(catalog, item)
    if np.any(rows == len(catalog)) or not np.array_equal(catalog[rows], item):
        raise ValueError("Unknown item in prepared events")
    boundaries = np.r_[0, np.flatnonzero(uid[1:] != uid[:-1]) + 1, len(uid)]
    targets = {name: [] for name in SPLITS}
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        if np.any(ts[lo+1:hi] <= ts[lo:hi-1]) or np.any(split[lo+1:hi] < split[lo:hi-1]):
            raise ValueError("Overlapping timestamps or out-of-order splits for listener")
        for stage, name in enumerate(SPLITS):
            candidates = np.flatnonzero(split[lo+1:hi] == stage) + lo + 1
            quota = 128 if stage == 0 else 20
            if len(candidates) > quota:
                def priority(i):
                    key = struct.pack("<4Q", 107, uid[i], ts[i], item[i])
                    return hashlib.blake2b(key, digest_size=16).digest(), i
                candidates = sorted(sorted(candidates, key=priority)[:quota])
            targets[name].extend(candidates)
    if any(not values for values in targets.values()):
        raise ValueError(f"Empty target split: {[(k, len(v)) for k, v in targets.items()]}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with path.open("wb") as stream:
            np.savez(stream, catalog=catalog, items=rows.astype(np.int32), users=uid,
                     boundaries=boundaries, **targets)
        path.replace(output)
    finally:
        path.unlink(missing_ok=True)
    print({name: len(values) for name, values in targets.items()})


def windows(data, targets):
    """Right-pad after the last valid history element. Return catalog row indices."""
    boundaries = data["boundaries"]
    starts = boundaries[np.searchsorted(boundaries, targets, side="right") - 1]
    lengths = np.minimum(targets - starts, 32)
    offsets = np.arange(lengths.max())
    indices = targets[:, None] - lengths[:, None] + offsets
    valid = offsets < lengths[:, None]
    history = data["items"][np.where(valid, indices, 0)]
    history[~valid] = 0
    return history, lengths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=QUERIES)
    build(**vars(parser.parse_args()))
