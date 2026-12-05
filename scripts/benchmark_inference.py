"""Benchmark one CPU request at a time in fresh processes on macOS or Linux."""

import hashlib
import itertools
import json
import platform
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from fourtherecord.queries import windows
from fourtherecord.recommend import load_package, recommend

MODELS = ("dense32", "dense8", "rqvae_k256")
WARMUP = 24
REQUESTS = 200
SEED = 127


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def peak_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / 2**20
    if sys.platform.startswith("linux"):
        return rss / 1024
    raise RuntimeError("Peak RSS units supported on macOS and Linux")


def make_workload(archive, output):
    with np.load(archive) as data:
        targets = np.random.default_rng(SEED).choice(data["test"], WARMUP + REQUESTS, replace=False)
        history, lengths = windows({k: data[k] for k in ("boundaries", "items")}, targets)
        np.savez(output, history=data["catalog"][history], lengths=lengths, targets=targets)
    return lengths[WARMUP:]


def worker(package, workload):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with np.load(workload) as data:
        histories = [row[:n].copy() for row, n in zip(data["history"], data["lengths"])]
    baseline = peak_mib()
    model, catalog = load_package(package)
    loaded = peak_mib()
    samples = []
    digest = hashlib.sha256()
    for i, history in enumerate(histories):
        start = perf_counter_ns()
        top = recommend(model, catalog, history)
        elapsed = (perf_counter_ns() - start) / 1e6
        positions = np.searchsorted(catalog, top)
        if (len(np.unique(top)) != 20 or np.any(positions >= len(catalog))
                or not np.array_equal(catalog[positions], top)):
            raise ValueError("Invalid top 20")
        if i >= WARMUP:
            samples.append(elapsed)
            digest.update(top.tobytes())
    return dict(p50_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)),
                baseline_peak_mib=baseline, loaded_peak_mib=loaded, peak_mib=peak_mib(),
                top20_sha256=digest.hexdigest())


def benchmark():
    selection = json.loads(Path("docs/results/codebook-selection.json").read_text())
    queries = Path("artifacts/queries.npz")
    if sha256(queries) != selection["queries_sha256"]:
        raise ValueError("Query archive differs from study")
    packages = {m: Path("artifacts/ranking") / m / "model.pt" for m in MODELS}
    for model, path in packages.items():
        if sha256(path) != selection["validation"][model]["checkpoint"]:
            raise ValueError(f"Unexpected checkpoint for {model}")
    runs = []
    with tempfile.TemporaryDirectory() as directory:
        workload = Path(directory) / "workload.npz"
        lengths = make_workload(queries, workload)
        for order in itertools.permutations(MODELS):
            for model in order:
                output = subprocess.check_output([sys.executable, "-m", "scripts.benchmark_inference",
                                                  "--worker", str(packages[model]), str(workload)])
                runs.append(dict(model=model, **json.loads(output)))
    summary = {}
    for model in MODELS:
        group = [r for r in runs if r["model"] == model]
        if len({r["top20_sha256"] for r in group}) != 1:
            raise ValueError(f"Inconsistent recommendations for {model}")
        summary[model] = {key: float(np.median([r[key] for r in group]))
                          for key in ("p50_ms", "p95_ms", "baseline_peak_mib", "loaded_peak_mib", "peak_mib")}
        summary[model]["peak_growth_mib"] = float(np.median([r["peak_mib"] - r["baseline_peak_mib"] for r in group]))
    length_values, counts = np.unique(lengths, return_counts=True)
    return dict(platform=platform.platform(), python=platform.python_version(), torch=torch.__version__,
                numpy=np.__version__, threads=1, seed=SEED, warmup=WARMUP, requests_per_worker=REQUESTS,
                history_lengths=dict(zip(length_values.tolist(), counts.tolist())),
                queries_sha256=selection["queries_sha256"], checkpoints={m: sha256(p) for m, p in packages.items()},
                summary=summary, runs=runs)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(worker(*map(Path, sys.argv[2:]))))
    else:
        print(json.dumps(benchmark(), indent=2))
