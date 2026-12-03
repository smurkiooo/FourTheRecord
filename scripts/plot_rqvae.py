"""Generate README diagnostics from the exported tokenizer and preparation manifest."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
figures = root / "docs/figures"
figures.mkdir(parents=True, exist_ok=True)
with np.load(root / "artifacts/rqvae.npz") as pack:
    codes = pack["raw_codes"] if "raw_codes" in pack else pack["codes"]

fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
for level, column in enumerate(codes.T, start=1):
    counts = np.bincount(column, minlength=128)
    ax.plot(np.arange(1, 129), np.sort(counts)[::-1], label=f"Level {level}")
ax.set(xlabel="Token rank within level", ylabel="Catalog tracks assigned",
       title="Token use across the four codebooks")
ax.legend()
fig.savefig(figures / "rqvae-token-use.png", dpi=150)
plt.close(fig)

levels = np.arange(1, codes.shape[1] + 1)
prefix_counts = [len(np.unique(codes[:, :level], axis=0)) for level in levels]
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
bars = ax.bar(levels, prefix_counts, width=0.56, color="#126b70")
ax.bar_label(bars, labels=[f"{n:,}" for n in prefix_counts], padding=3)
ax.set(xticks=levels, xlabel="Leading bytes included", ylabel="Distinct prefixes",
       ylim=(0, len(codes) * 1.08), title="How many track groups does each prefix distinguish?")
fig.savefig(figures / "semantic-id-prefixes.png", dpi=150)
plt.close(fig)

_, group_sizes = np.unique(codes, axis=0, return_counts=True)
sizes, id_counts = np.unique(group_sizes, return_counts=True)
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
ax.scatter(sizes, id_counts, color="#126b70", s=38)
ax.set(yscale="log", xlabel="Tracks assigned to one full ID",
       ylabel="Number of distinct IDs (log scale)",
       title="How often do tracks share a four-byte ID?")
ax.grid(axis="y", alpha=0.2)
fig.savefig(figures / "semantic-id-multiplicity.png", dpi=150)
plt.close(fig)

events = json.loads((root / "artifacts/prepared/manifest.json").read_text())["events"]
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
positions = np.arange(len(events))
for offset, key, label, color in [(-0.2, "events", "Plays", "#126b70"),
                                  (0.2, "listeners", "Active listeners", "#ac593b")]:
    shares = [100 * split[f"catalog_{key}"] / split[f"positive_{key}"]
              for split in events.values()]
    bars = ax.bar(positions + offset, shares, width=0.38, label=label, color=color)
    ax.bar_label(bars, fmt="%.1f%%", fontsize=9)
ax.set_xticks(positions, [name.title() for name in events])
ax.set(ylabel="Retained (%)", ylim=(0, 110), title="Coverage of the fixed audio catalog")
ax.legend(loc="lower left")
fig.savefig(figures / "audio-catalog-coverage.png", dpi=150)
plt.close(fig)
