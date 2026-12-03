"""Reproduce the codebook validation and three-seed test figure from published metrics."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"dense32": "Dense32", "dense8": "Dense8", "semantic": "RQ-VAE", "shuffled": "Shuffled"}


def plot(selection, report):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    pilot = selection["validation"]
    for name, run in pilot.items():
        label = f"K={run['k']}" if run["k"] else LABELS[name]
        x, y = run["bytes"] / 1e6, 100 * run["hr20"]
        left.scatter(x, y, color="#126b70" if run["k"] else "#5c6472")
        left.annotate(label, (x, y), xytext=(5, 3), textcoords="offset points")
    left.axvline(pilot["dense32"]["bytes"] / 4e6, color="#a94e30", ls=":", lw=1.2)
    left.axhline(100 * pilot["dense32"]["hr20"] - 0.5, color="#a94e30", ls=":", lw=1.2)
    left.set(xscale="log", xlim=(0.24, 6.8), xlabel="Serving package (MB, log scale)",
             ylabel="User-averaged HitRate@20", title="Validation · seed 17")
    left.set_xticks([0.3, 0.5, 1, 2, 4], ["0.3", "0.5", "1", "2", "4"])
    for seed, color, marker, offset in zip(report["seeds"], ["#126b70", "#a94e30", "#555783"],
                                           ["o", "s", "^"], [-.17, 0, .17]):
        rates = {r["model"]: 100 * r["test_hr20"] for r in report["runs"] if r["seed"] == seed}
        right.scatter(np.arange(4) + offset, [rates[m] for m in LABELS], label=str(seed),
                      color=color, marker=marker)
    right.set(xticks=np.arange(4), xticklabels=LABELS.values(), title=f"Test · selected K={report['selected_k']}")
    right.legend(title="Training seed", ncols=3, loc="upper right", fontsize=8)
    for ax in (left, right):
        ax.set_ylim(0, 15)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="y", alpha=0.15)
    fig.savefig(ROOT / "docs/figures/codebook-study.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    results = ROOT / "docs/results"
    plot(json.loads((results / "codebook-selection.json").read_text()),
         json.loads((results / "codebook-test.json").read_text()))
