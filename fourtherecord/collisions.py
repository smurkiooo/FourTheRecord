"""Assign unique four-token tuples within a fixed catalog and export them atomically."""

from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def token_preferences(k, centers=None):
    """Rank replacements by Hamming distance or within-book squared distance."""
    tokens = np.arange(k)
    if centers is None:
        distances = np.bitwise_count(tokens[:, None] ^ tokens)
        distances = np.broadcast_to(distances, (4, k, k))
    else:
        if centers.ndim != 3 or centers.shape[:2] != (4, k):
            raise ValueError("Expected one center for every position and token")
        distances = np.stack([
            np.array([np.sum((book - vector) ** 2, axis=1) for vector in book])
            for book in centers
        ])
    # Even coincident learned centers must prefer the original token.
    distances = distances.astype(np.float64)
    distances[:, tokens, tokens] = -1
    return np.argsort(distances, axis=-1, kind="stable")


def resolve_collisions(item_ids, raw_codes, k, centers=None):
    """Reserve each original tuple, then allocate duplicates by ascending track ID."""
    if item_ids.ndim != 1 or len(np.unique(item_ids)) != len(item_ids):
        raise ValueError("Expected unique catalog IDs")
    if raw_codes.shape != (len(item_ids), 4) or raw_codes.dtype != np.uint8:
        raise ValueError("Expected four uint8 tokens per catalog ID")
    if not 1 <= k <= 256 or np.any(raw_codes >= k) or len(item_ids) > k**4:
        raise ValueError("Codes or catalog exceed codebook capacity")

    # Count occupied leaves under each prefix. A full branch can be skipped
    # without enumerating any of its descendants, even on a saturated catalog.
    occupied = Counter()

    def reserve(code):
        for end in range(1, 5):
            occupied[code[:end]] += 1

    codes = raw_codes.copy()
    duplicates = []
    for row in np.argsort(item_ids):
        code = tuple(raw_codes[row])
        if occupied[code]:
            duplicates.append(row)
        else:
            reserve(code)

    if duplicates:
        preferences = token_preferences(k, centers)
        for row in duplicates:
            prefix = ()
            for level, original in enumerate(raw_codes[row]):
                capacity = k ** (3 - level)
                for token in preferences[level, original]:
                    branch = (*prefix, token)
                    if occupied[branch] < capacity:
                        prefix = branch
                        break
            reserve(prefix)
            codes[row] = prefix
    return codes


def export_catalog(output, item_ids, raw_codes, k, *, distance_centers=None, **state):
    codes = resolve_collisions(item_ids, raw_codes, k, distance_centers)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with path.open("wb") as stream:
            np.savez(stream, item_ids=item_ids, raw_codes=raw_codes, codes=codes, **state)
        path.replace(output)
    finally:
        path.unlink(missing_ok=True)
    changed = np.count_nonzero(np.any(codes != raw_codes, axis=1))
    print(f"Wrote {len(codes)} unique four-byte codes to {output} ({changed} reassigned)")
