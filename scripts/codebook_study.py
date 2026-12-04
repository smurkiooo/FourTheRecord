"""Select an RQ-VAE codebook on validation and evaluate frozen packages across seeds."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from fourtherecord.ranking import evaluate_metrics
from fourtherecord.recommend import load_package
from scripts.report_rankers import paired_interval, read_run

ROOT = Path("artifacts/ranking")
QUERIES = Path("artifacts/queries.npz")
MODELS = ("dense32", "dense8", "semantic", "shuffled")
SEEDS = (17, 29, 43)
SELECTION = Path("docs/results/codebook-selection.json")


def tokenizer_path(k):
    return Path("artifacts/rqvae.npz" if k == 128 else f"artifacts/rqvae_k{k}.npz")


def run_path(model, k, seed):
    if model in ("dense32", "dense8"):
        name = model
    elif k == 128:
        name = "rqvae_codes" if model == "semantic" else "rqvae_shuffled"
    else:
        name = f"rqvae_k{k}" + ("_shuffled" if model == "shuffled" else "")
    return ROOT / (name if seed == 17 else f"{name}_s{seed}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def choose(points, baseline):
    compact = [p for p in points if p["bytes"] * 4 <= baseline["bytes"]]
    eligible = [p for p in compact if p["hr20"] >= baseline["hr20"] - 0.005]
    if eligible:
        return min(eligible, key=lambda p: (p["bytes"], -p["hr20"], p["k"]))["k"]
    return min(compact or points, key=lambda p: (-p["hr20"], p["bytes"], p["k"]))["k"]


def select():
    points = {}
    for model, k in [("dense32", 128), ("dense8", 128)] + [("semantic", k) for k in (64, 128, 256)]:
        path = run_path(model, k, 17)
        run, users, rates, counts = read_run(path, "validation")
        if model == "dense32":
            ref_users, ref_counts = users, counts
        np.testing.assert_array_equal(users, ref_users)
        np.testing.assert_array_equal(counts, ref_counts)
        size = (path / "model.pt").stat().st_size
        if size != run["package_bytes"] or run["seed"] != 17:
            raise ValueError(f"Inconsistent pilot in {path}")
        points[path.name] = dict(k=k if model == "semantic" else None, bytes=size,
                                 hr20=float(rates.mean()), checkpoint=digest(path / "model.pt"))
    k = choose([p for p in points.values() if p["k"] is not None], points["dense32"])
    return dict(selected_k=k, seed=17, validation=points, queries_sha256=digest(QUERIES),
                tokenizer_sha256=digest(tokenizer_path(k)))


def train_final(selection, name):
    k = selection["selected_k"]
    if digest(QUERIES) != selection["queries_sha256"] or digest(tokenizer_path(k)) != selection["tokenizer_sha256"]:
        raise ValueError("Frozen experiment inputs differ")
    for seed in SEEDS:
        path = run_path(name, k, seed)
        if (path / "results.json").is_file():
            continue
        command = [sys.executable, "-m", "fourtherecord.ranking", "--output", str(path),
                   "--seed", str(seed), "--width", "8" if name == "dense8" else "32"]
        if name in ("semantic", "shuffled"):
            command.extend(["--tokenizer", str(tokenizer_path(k)), "--k", str(k)])
        if name == "shuffled":
            command.append("--shuffle")
        subprocess.run(command, check=True)


def final_report(selection):
    k = selection["selected_k"]
    tokenizer = tokenizer_path(k)
    if digest(QUERIES) != selection["queries_sha256"] or digest(tokenizer) != selection["tokenizer_sha256"]:
        raise ValueError("Frozen experiment inputs differ")
    paths = {(m, s): run_path(m, k, s) for m in MODELS for s in SEEDS}
    for path in paths.values():
        if not (path / "results.json").is_file():
            raise FileNotFoundError(path)
    torch.set_num_threads(2)
    with np.load(QUERIES) as archive:
        data = dict(archive)
    with np.load(tokenizer) as archive:
        codes = archive["codes"]
        np.testing.assert_array_equal(archive["item_ids"], data["catalog"])
    shuffled = np.random.default_rng(103).permutation(codes)
    rates = {m: [] for m in MODELS}
    results = []
    users, counts = np.unique(data["users"][data["test"]], return_counts=True)
    for (name, seed), path in paths.items():
        run, _, _, _ = read_run(path, "validation")
        if run["seed"] != seed or run["training_targets"] != len(data["train"]) or run["shuffled"] != (name == "shuffled"):
            raise ValueError(f"Unexpected training configuration in {path}")
        package = path / "model.pt"
        checksum = digest(package)
        if seed == 17 and path.name in selection["validation"]:
            if checksum != selection["validation"][path.name]["checkpoint"]:
                raise ValueError(f"Pilot checkpoint changed in {path}")
        model, catalog = load_package(package)
        np.testing.assert_array_equal(catalog, data["catalog"])
        if model.gru.hidden_size != (8 if name == "dense8" else 32) or package.stat().st_size != run["package_bytes"]:
            raise ValueError(f"Incorrect width or package size in {path}")
        if name in ("semantic", "shuffled"):
            np.testing.assert_array_equal(model.codes.numpy(), shuffled if name == "shuffled" else codes)
            if model.k != k:
                raise ValueError(f"Incorrect codebook size in {path}")
        elif model.codes is not None:
            raise ValueError(f"Expected dense lookup in {path}")
        metrics, rows = evaluate_metrics(model, data, data["test"])
        np.testing.assert_array_equal(rows[:, 0], users)
        np.testing.assert_array_equal(rows[:, 2], counts)
        if "test_hr20" in run:
            np.testing.assert_array_equal(rows, np.load(path / "test_users.npy"))
        rates[name].append(rows[:, 1] / counts)
        results.append(dict(model=name, seed=seed, epoch=run["best_epoch"], test_hr20=metrics["hr20"],
                            test_hr10=metrics["hr10"], test_ndcg10=metrics["ndcg10"],
                            validation_hr20=run["validation_hr20"], package_bytes=package.stat().st_size,
                            checkpoint_sha256=checksum))
    contrasts = []
    for name, reference in [("semantic", "dense32"), ("semantic", "shuffled"), ("dense8", "dense32"),
                            ("semantic", "dense8")]:
        diff = 100 * (np.asarray(rates[name]) - np.asarray(rates[reference]))
        by_user = diff.mean(axis=0)
        contrasts.append(dict(model=name, reference=reference, delta_pp=float(by_user.mean()),
                              seed_delta_pp=diff.mean(axis=1).tolist(), ci95_pp=paired_interval(by_user).tolist()))
    means_at_10 = {
        f"mean_{metric}": {m: float(np.mean([r[metric] for r in results if r["model"] == m]))
                           for m in MODELS}
        for metric in ("test_hr10", "test_ndcg10")
    }
    return dict(selected_k=k, seeds=SEEDS, users=len(users), targets=int(counts.sum()), runs=results,
                mean_test_hr20={m:float(np.mean(v)) for m,v in rates.items()}, **means_at_10, contrasts=contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "train", "test"))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--selection", type=Path, default=SELECTION)
    args = parser.parse_args()
    if args.stage == "train":
        if args.model is None:
            parser.error("train requires --model")
        train_final(json.loads(args.selection.read_text()), args.model)
    else:
        result = select() if args.stage == "select" else final_report(json.loads(args.selection.read_text()))
        print(json.dumps(result, indent=2))
