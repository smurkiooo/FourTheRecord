"""Tune an additive recency bonus on validation; compare frozen test checkpoints."""

import json
from pathlib import Path

import numpy as np
import torch

from fourtherecord.full_stream import recency_ranks
from fourtherecord.queries import windows
from fourtherecord.ranking import batch
from fourtherecord.recommend import load_package, recency_weights
from scripts.codebook_study import QUERIES, SEEDS, digest, run_path

STRENGTHS = (0, 0.5, 1, 2, 4, 8, 16, 32, 64)
MODELS = ("dense32", "semantic")


def candidate_scores(scores, history, lengths):
    # A nonnegative bonus can only promote history tracks into the original top 20.
    top = scores.topk(min(21, scores.shape[1]), dim=1)
    ids = top.indices[:, :20].clone()
    if top.values.shape[1] > 20:
        tied = top.values[:, 19] == top.values[:, 20]
        if tied.any():
            ids[tied] = scores[tied].argsort(dim=1, descending=True, stable=True)[:, :20]
    ids = torch.cat((ids, history), dim=1).sort(dim=1).values
    base = scores.gather(1, ids)
    base[:, 1:].masked_fill_(ids[:, 1:] == ids[:, :-1], -torch.inf)
    weights = recency_weights(scores, history, lengths).gather(1, ids)
    return ids, base, weights


def capped_ranks(ids, scores, target):
    match = ids == target[:, None]
    target_score = scores.masked_fill(~match, -torch.inf).amax(dim=1, keepdim=True)
    ahead = (scores > target_score) | ((scores == target_score) & (ids < target[:, None]))
    return torch.where(match.any(dim=1), ahead.sum(dim=1) + 1, 21).clamp_max(21)


@torch.inference_mode()
def measure(model, data, split, strengths):
    targets = data[split]
    ranks = {strength: [] for strength in strengths}
    repeat = []
    for offset in range(0, len(targets), 128):
        h, lengths, y = batch(data, targets[offset:offset + 128])
        scores = model.scores(model(h, lengths))
        if not scores.isfinite().all():
            raise ValueError("Non-finite catalog scores")
        ids, base, weights = candidate_scores(scores, h, lengths)
        repeat.append(((ids == y[:, None]) & (weights > 0)).any(dim=1).numpy())
        for strength in ranks:
            ranks[strength].append(capped_ranks(ids, base + strength * weights, y).numpy())

    repeats = np.concatenate(repeat)
    return {strength: summarize(data["users"][targets], np.concatenate(batches), repeats)
            for strength, batches in ranks.items()}


def summarize(users, rank, repeats):
    _, inverse, counts = np.unique(users, return_inverse=True, return_counts=True)

    def macro(values):
        return float((np.bincount(inverse, weights=values) / counts).mean())

    hits = rank <= 20
    return dict(hr20=macro(hits), hr10=macro(rank <= 10), ndcg10=macro((rank <= 10) / np.log2(1 + rank)),
                repeat_hr20_contribution=macro(hits & repeats), other_hr20_contribution=macro(hits & ~repeats))


def recency_only(data):
    ranks = []
    targets = data["test"]
    for start in range(0, len(targets), 1024):
        q = targets[start:start + 1024]
        history, lengths = windows(data, q)
        ranks.append(recency_ranks(history, lengths, data["items"][q]))
    rank = np.concatenate(ranks)
    return summarize(data["users"][targets], rank, np.isfinite(rank))


def study():
    torch.set_num_threads(2)
    reference = json.loads(Path("docs/results/codebook-test.json").read_text())
    queries_hash = digest(QUERIES)
    selection = json.loads(Path("docs/results/codebook-selection.json").read_text())
    if queries_hash != selection["queries_sha256"]:
        raise ValueError("Frozen queries differ")
    with np.load(QUERIES) as archive:
        data = dict(archive)
    models, validation = {}, {}
    for name in MODELS:
        validation[name] = {}
        for seed in SEEDS:
            path = run_path(name, 256, seed) / "model.pt"
            run = next(r for r in reference["runs"] if (r["model"], r["seed"]) == (name, seed))
            if digest(path) != run["checkpoint_sha256"]:
                raise ValueError(f"Frozen checkpoint differs: {path}")
            model, ids = load_package(path)
            np.testing.assert_array_equal(ids, data["catalog"])
            models[name, seed] = model
            metrics = measure(model, data, "validation", STRENGTHS)
            validation[name][seed] = {s: v["hr20"] for s, v in metrics.items()}
            np.testing.assert_allclose(metrics[0]["hr20"], run["validation_hr20"], atol=1e-12, rtol=0)
    selected = {name: max(STRENGTHS, key=lambda s: np.mean([v[s] for v in grid.values()]))
                for name, grid in validation.items()}
    tests = []
    for (name, seed), model in models.items():
        strength = selected[name]
        metrics = measure(model, data, "test", (0, strength))
        run = next(r for r in reference["runs"] if (r["model"], r["seed"]) == (name, seed))
        for key in ("hr20", "hr10", "ndcg10"):
            np.testing.assert_allclose(metrics[0][key], run[f"test_{key}"], atol=1e-12, rtol=0)
        tests.append(dict(model=name, seed=seed, baseline=metrics[0], bonus=metrics[strength],
                          checkpoint_sha256=run["checkpoint_sha256"], checkpoint_bytes=run["package_bytes"]))
    return dict(queries_sha256=queries_hash, half_life_plays=8, validation_hr20=validation,
                selected_strength=selected, test_targets=len(data["test"]), recency_only=recency_only(data), runs=tests)


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
