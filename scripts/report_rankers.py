"""Summarize paired catalog-ranking runs, with listener-level confidence intervals."""

import argparse
import json
from pathlib import Path

import numpy as np


def read_run(path, split):
    result = json.loads((path / "results.json").read_text())
    users, hits, counts = np.load(path / f"{split}_users.npy").T
    if np.any(counts < 1) or np.any(hits < 0) or np.any(hits > counts):
        raise ValueError(f"Invalid per-user counts in {path}")
    rates = hits / counts
    if not np.isclose(rates.mean(), result[f"{split}_hr20"]) or counts.sum() != result[f"{split}_targets"]:
        raise ValueError(f"Inconsistent summary in {path}")
    return result, users, rates, counts


def paired_interval(diff):
    rng = np.random.default_rng(109)
    means = []
    for _ in range(20):
        draws = rng.integers(len(diff), size=(100, len(diff)))
        means.extend(diff[draws].mean(axis=1))
    return np.percentile(means, [2.5, 97.5])


def report(root, split):
    dense, users, baseline, counts = read_run(root / "dense32", split)
    print(f"| Variant | {split.title()} HR@20 | Δ vs Dense32 (pp, 95% CI) | Package bytes | Compression |")
    print("| --- | ---: | ---: | ---: | ---: |")
    print(f"| Dense32 | {baseline.mean():.4%} | — | {dense['package_bytes']:,} | 1.00× |")
    contrasts = []
    for tokenizer in ("rqvae", "simhash", "semantic_ids"):
        resolved = None
        for variant in ("codes", "raw_codes", "shuffled"):
            name = f"{tokenizer}_{variant}"
            result, other, rates, totals = read_run(root / name, split)
            if not np.array_equal(users, other) or not np.array_equal(counts, totals):
                raise ValueError(f"Unpaired listeners or query counts in {name}")
            for key in ("seed", "catalog", "queries", "training_targets"):
                if result[key] != dense[key]:
                    raise ValueError(f"Unpaired {key} in {name}")
            diff = (rates - baseline) * 100
            low, high = paired_interval(diff)
            size = result["package_bytes"]
            print(f"| {name} | {rates.mean():.4%} | {diff.mean():+.3f} [{low:+.3f}, {high:+.3f}] "
                  f"| {size:,} | {dense['package_bytes'] / size:.2f}× |")

            if variant == "codes":
                resolved = rates
            else:
                change = 100 * (resolved - rates)
                low, high = paired_interval(change)
                contrasts.append((tokenizer, variant, change.mean(), low, high))
    print()
    print("| Tokenizer | Resolved versus | Difference (pp) | Paired 95% CI (pp) |")
    print("| --- | --- | ---: | ---: |")
    for tokenizer, variant, delta, low, high in contrasts:
        print(f"| {tokenizer} | {variant} | {delta:+.3f} | [{low:+.3f}, {high:+.3f}] |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/ranking"))
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    args = parser.parse_args()
    report(args.root, args.split)
