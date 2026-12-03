"""Plot the measured ranking results from the committed single-seed run logs."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parents[1]
results = root / "docs/results"


def read(name):
    return json.loads((results / f"{name}.json").read_text())


def plot():
    dense = read("dense32")
    methods = ["rqvae", "semantic_ids", "simhash"]
    labels = ["RQ-VAE", "Residual k-means", "SimHash"]
    variants = [("codes", "Resolved", "o", "#126b70"), ("raw_codes", "Raw", "s", "#a94e30"),
                ("shuffled", "Shuffled", "^", "#555783")]
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 4), layout="constrained")
    y = np.arange(len(methods))
    for ax, split in zip(axes, ("validation", "test")):
        metric = f"{split}_hr20"
        reference = 100 * dense[metric]
        ax.axvspan(reference - 0.5, reference, color="#e2ece4")
        ax.axvline(reference, color="#323b40", linestyle="--", label="Dense32")
        for (variant, label, marker, color), offset in zip(variants, (0.18, 0, -0.18)):
            rates = [100 * read(f"{name}_{variant}")[metric] for name in methods]
            ax.scatter(rates, y + offset, marker=marker, s=52, color=color, label=label, zorder=3)
        ax.set(title=split.title(), xlabel="User-averaged HitRate@20", xlim=(0, 15), ylim=(-0.5, 2.5))
        ax.set_yticks(y, labels)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="x", alpha=0.15)
    axes[0].invert_yaxis()
    fig.suptitle("Next-track accuracy on the 30,000-track catalog")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(root / "docs/figures/ranking-accuracy.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
