"""Compare raw and resolved semantic ID distributions on the prepared catalog."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import StrMethodFormatter

root = Path(__file__).resolve().parents[1]
artifacts = root / "artifacts"
figures = root / "docs/figures"
figures.mkdir(parents=True, exist_ok=True)
catalog = np.load(artifacts / "prepared/item_ids.npy")
methods = [("RQ-VAE", "rqvae"), ("SimHash", "simhash"), ("Residual k-means", "semantic_ids")]
prefix_fig, prefix_axes = plt.subplots(1, 3, sharey=True, figsize=(10, 3.8), layout="constrained")
size_fig, size_axes = plt.subplots(1, 3, sharey=True, figsize=(10, 3.8), layout="constrained")
levels = np.arange(1, 5)
groups = np.arange(4)

for (name, filename), prefix_ax, size_ax in zip(methods, prefix_axes, size_axes):
    with np.load(artifacts / f"{filename}.npz") as pack:
        np.testing.assert_array_equal(pack["item_ids"], catalog)
        for key, label, offset, color in [("raw_codes", "Before", -0.19, "#ac593b"),
                                          ("codes", "After", 0.19, "#126b70")]:
            codes = pack[key]
            prefixes = [len(np.unique(codes[:, :level], axis=0)) for level in levels]
            prefix_ax.bar(levels + offset, prefixes, 0.37, color=color, label=label)
            _, sizes = np.unique(codes, axis=0, return_counts=True)
            # Weight by multiplicity so that each panel accounts for every track.
            tracks, _ = np.histogram(sizes, bins=[1, 2, 3, 5, np.inf], weights=sizes)
            size_ax.bar(groups + offset, 100 * tracks / len(catalog), 0.37, color=color, label=label)
    prefix_ax.set(title=name, xticks=levels, xlabel="Leading bytes")
    size_ax.set(title=name, xlabel="Tracks per full ID")
    size_ax.set_xticks(groups, ["1", "2", "3–4", "5+"])

prefix_axes[0].set_ylabel("Distinct prefixes")
prefix_axes[0].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
size_axes[0].set_ylabel("Share of catalog tracks (%)")
for fig, axes, title, filename in [
    (prefix_fig, prefix_axes, "Distinct semantic ID prefixes before and after resolution", "collision-prefixes"),
    (size_fig, size_axes, "How many tracks share the same full semantic ID?", "collision-group-sizes"),
]:
    axes[0].legend(frameon=False, loc="upper right" if fig is size_fig else "upper left")
    fig.suptitle(title)
    fig.savefig(figures / f"{filename}.png", dpi=150)
    plt.close(fig)
