"""Build FLASH Stage I semantic IDs from the prepared track embeddings."""

import argparse
from pathlib import Path

import numpy as np

from .collisions import export_catalog
from .prepare import OUTPUT


def encode(embeddings, hyperplanes):
    """Apply fixed (position, bit, feature) planes. Bit zero is least significant."""
    if hyperplanes.ndim != 3 or embeddings.ndim != 2:
        raise ValueError("Expected an embedding matrix and a 3-D hyperplane array")
    positions, bits, features = hyperplanes.shape
    if not positions or not 1 <= bits <= 8 or features != embeddings.shape[1] or not features:
        raise ValueError("Incompatible SimHash dimensions")
    if not np.isfinite(embeddings).all() or not np.isfinite(hyperplanes).all():
        raise ValueError("SimHash inputs must be finite")
    # Keep the summation order independent of the number of items encoded together.
    projections = np.einsum("nd,pbd->npb", embeddings, hyperplanes)
    return np.packbits(projections > 0, axis=-1, bitorder="little")[:, :, 0]


def quantize(prepared=OUTPUT, output=Path("artifacts/simhash.npz"), seed=101):
    ids = np.load(prepared / "item_ids.npy")
    audio = np.load(prepared / "audio.npy", mmap_mode="r")
    if ids.ndim != 1 or audio.ndim != 2 or len(ids) != len(audio):
        raise ValueError("Expected one catalog ID per audio row")
    rng = np.random.default_rng(seed)
    planes = rng.standard_normal((4, 7, audio.shape[1]), dtype=np.float32)
    codes = encode(audio, planes)
    export_catalog(output, ids, codes, 128, hyperplanes=planes, seed=seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=Path("artifacts/simhash.npz"))
    parser.add_argument("--seed", type=int, default=101)
    quantize(**vars(parser.parse_args()))
