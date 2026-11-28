"""Assign four residual k-means tokens to each track in catalog order."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from .prepare import OUTPUT


def fit_codes(audio, k=128):
    if audio.ndim != 2 or not 1 <= k <= min(len(audio), 256):
        raise ValueError("Expected a track matrix with at least K rows and 1 <= K <= 256")
    residual = np.array(audio, dtype=np.float32, order="C", copy=True)
    codes = np.empty((len(audio), 4), dtype=np.uint8)
    centers = []
    for level in range(4):
        model = MiniBatchKMeans(n_clusters=k, batch_size=1024, n_init=3, max_iter=50,
                                compute_labels=False, random_state=101 + level)
        model.fit(residual)
        centers.append(model.cluster_centers_)
        for start in range(0, len(residual), 1024):
            block = slice(start, start + 1024)
            indices = model.predict(residual[block])
            codes[block, level] = indices
            residual[block] -= model.cluster_centers_[indices]
    return codes, np.stack(centers)


def quantize(prepared=OUTPUT, output=Path("artifacts/semantic_ids.npz"), k=128):
    ids = np.load(prepared / "item_ids.npy")
    audio = np.load(prepared / "audio.npy", mmap_mode="r")
    if len(ids) != len(audio):
        raise ValueError("Catalog and audio row counts differ")
    codes, centers = fit_codes(audio, k)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with path.open("wb") as stream:
            np.savez(stream, item_ids=ids, codes=codes, centers=centers)
        path.replace(output)
    finally:
        path.unlink(missing_ok=True)
    print(f"Wrote {len(ids)} four-byte codes to {output}")


if __name__ == "__main__":
    quantize()
