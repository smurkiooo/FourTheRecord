"""Generate README diagnostics from the exported tokenizer and preparation manifest."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
figures = root / "docs/figures"
figures.mkdir(parents=True, exist_ok=True)
with np.load(root / "artifacts/rqvae.npz") as pack:
    codes = pack["codes"]

fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
for level, column in enumerate(codes.T, start=1):
    counts = np.bincount(column, minlength=128)
    ax.plot(np.arange(1, 129), np.sort(counts)[::-1], label=f"Level {level}")
ax.set(xlabel="Token rank within level", ylabel="Catalog tracks assigned",
       title="Token use across the four codebooks")
ax.legend()
fig.savefig(figures / "rqvae-token-use.png", dpi=150)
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
