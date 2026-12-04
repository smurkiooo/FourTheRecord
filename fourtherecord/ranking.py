"""Train a next-track GRU and measure listener-averaged ranking metrics over the entire catalog."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .queries import QUERIES, windows


class Ranker(nn.Module):
    def __init__(self, catalog_size, codes=None, width=32, k=128):
        super().__init__()
        self.k = k
        self.gru = nn.GRU(width, width, batch_first=True)
        self.register_buffer("codes", codes)
        self.embedding = nn.Embedding(catalog_size if codes is None else 4 * k, width)
        nn.init.normal_(self.embedding.weight, std=0.05)

    def vectors(self, items):
        if self.codes is None:
            return self.embedding(items)
        indices = self.codes[items].long() + torch.arange(4) * self.k
        return self.embedding(indices).sum(dim=-2) / 2

    def forward(self, history, lengths):
        sequence, _ = self.gru(self.vectors(history))
        return sequence[torch.arange(len(history)), lengths - 1]

    def scores(self, states):
        if self.codes is None:
            return states @ self.embedding.weight.T
        tables = self.embedding.weight.reshape(4, self.k, self.gru.hidden_size)
        scores = None
        for level, table in enumerate(tables):
            lookup = (states @ table.T)[:, self.codes[:, level].long()]
            scores = lookup if scores is None else scores + lookup
        return scores / 2


def batch(data, targets):
    history, lengths = windows(data, targets)
    return (torch.from_numpy(history), torch.from_numpy(lengths),
            torch.from_numpy(data["items"][targets]).long())


def target_ranks(scores, targets):
    # The catalog is sorted by item ID, which breaks exact ties.
    indices = torch.arange(scores.shape[1])
    target_scores = scores.gather(1, targets[:, None])
    ahead = (scores > target_scores) | ((scores == target_scores) & (indices < targets[:, None]))
    return 1 + ahead.sum(dim=1)


def hit_at_20(scores, targets):
    return target_ranks(scores, targets) <= 20


@torch.no_grad()
def evaluate_metrics(model, data, targets):
    users, inverse = np.unique(data["users"][targets], return_inverse=True)
    ranks = []
    for start in range(0, len(targets), 128):
        h, lengths, y = batch(data, targets[start:start + 128])
        scores = model.scores(model(h, lengths))
        if not scores.isfinite().all():
            raise ValueError("Non-finite catalog scores")
        ranks.append(target_ranks(scores, y).numpy())
    counts = np.bincount(inverse)
    ranks = np.concatenate(ranks)
    hits20 = np.bincount(inverse, weights=ranks <= 20).astype(np.int64)
    hits10 = np.bincount(inverse, weights=ranks <= 10)
    dcg10 = np.bincount(inverse, weights=(ranks <= 10) / np.log2(1 + ranks))
    metrics = dict(hr20=float((hits20 / counts).mean()), hr10=float((hits10 / counts).mean()),
                   ndcg10=float((dcg10 / counts).mean()))
    return metrics, np.stack([users, hits20, counts], axis=1)


def evaluate(model, data, targets):
    metrics, per_user = evaluate_metrics(model, data, targets)
    return metrics["hr20"], per_user


def load_codes(path, key, shuffle, catalog, k=128):
    if path is None:
        if shuffle or key != "codes":
            raise ValueError("Code options require a tokenizer artifact")
        return None
    with np.load(path) as pack:
        if not np.array_equal(catalog, pack["item_ids"]):
            raise ValueError("Tokenizer and query catalogs differ")
        if "books" in pack and pack["books"].shape[1] != k:
            raise ValueError("Requested codebook size differs from the tokenizer")
        codes = pack[key]
    if codes.dtype != np.uint8 or codes.shape != (len(catalog), 4) or int(codes.max()) >= k:
        raise ValueError("Expected four in-range token indices per track")
    if shuffle:
        codes = np.random.default_rng(103).permutation(codes)
    return torch.from_numpy(codes)


def run(args):
    with np.load(args.queries) as archive:
        data = dict(archive)
    catalog = data["catalog"]
    if args.epochs < 1 or len(catalog) < 2:
        raise ValueError("Need at least one epoch and two catalog tracks")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    codes = load_codes(args.tokenizer, args.code_key, args.shuffle, catalog, args.k)
    model = Ranker(len(catalog), codes, args.width, args.k)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
    order = np.random.default_rng(args.seed + 1)
    candidates = np.random.default_rng(args.seed + 2)
    train = data["train"]
    validation = data["validation"]
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        log = []
        best = -1
        for epoch in range(1, args.epochs + 1):
            start = perf_counter()
            targets = order.permutation(train)
            loss_sum = 0.
            model.train()
            for offset in range(0, len(targets), 128):
                h, lengths, y = batch(data, targets[offset:offset + 128])
                negatives = torch.from_numpy(candidates.choice(len(catalog), min(256, len(catalog)), replace=False))
                state = model(h, lengths)
                positive = (state * model.vectors(y)).sum(1, keepdim=True)
                negative = state @ model.vectors(negatives).T
                negative = negative.masked_fill(negatives == y[:, None], -torch.inf)
                loss = F.cross_entropy(torch.cat((positive, negative), dim=1), torch.zeros_like(y))
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                loss_sum += loss.item() * len(y)
            model.eval()
            metrics, per_user = evaluate_metrics(model, data, validation)
            metric = metrics["hr20"]
            entry = dict(epoch=epoch, loss=loss_sum / len(train), validation_hr20=metric,
                         validation_hr10=metrics["hr10"], validation_ndcg10=metrics["ndcg10"],
                         seconds=perf_counter() - start)
            print(entry, flush=True)
            log.append(entry)
            if metric > best:
                best, best_epoch = metric, epoch
                # The serving package includes only model tensors and catalog lookup.
                torch.save(dict(model=model.state_dict(), catalog=torch.from_numpy(catalog)),
                           stage / "model.pt")
                np.save(stage / "validation_users.npy", per_user)
            elif epoch - best_epoch >= 2:
                break
        package = stage / "model.pt"
        model.load_state_dict(torch.load(package, weights_only=True)["model"])
        summary = dict(seed=args.seed, width=args.width, k=args.k if codes is not None else None, tokenizer=str(args.tokenizer) if args.tokenizer else None,
                       code_key=args.code_key, shuffled=args.shuffle, catalog=len(catalog),
                       training_targets=len(train), validation_targets=len(validation),
                       queries=str(args.queries), best_epoch=best_epoch, validation_hr20=best,
                       validation_hr10=log[best_epoch - 1]["validation_hr10"],
                       validation_ndcg10=log[best_epoch - 1]["validation_ndcg10"],
                       package_bytes=package.stat().st_size, epochs=log)
        if args.test:
            metrics, per_user = evaluate_metrics(model, data, data["test"])
            summary.update({f"test_{key}": value for key, value in metrics.items()})
            summary["test_targets"] = len(data["test"])
            np.save(stage / "test_users.npy", per_user)
        (stage / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
        stage.rename(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=QUERIES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--width", type=int, choices=(8, 32), default=32)
    parser.add_argument("--k", type=int, choices=(64, 128, 256), default=128)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--code-key", choices=("codes", "raw_codes"), default="codes")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--test", action="store_true")
    run(parser.parse_args())
