"""Fetch the two Yambda inputs and verify their published LFS digests."""

import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download

REVISION = "4dcfdd370180347ac75f6ece07d76cac196e3da4"
LISTENS = "flat/50m/listens.parquet"
AUDIO = "embeddings.parquet"
RAW = Path("data/raw")
FILES = {
    LISTENS: (369110332, "eed9cbd094af1e189507d2f8132a0dc9653b90e65480125c7cdccd601e0592d1"),
    AUDIO: (13814230943, "c8959a584257473ab9f5dab7e88b05ea3d03b4daf7c16e9a617e8e216d811c83"),
}


def verified(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def download(directory=RAW):
    for name, (size, digest) in FILES.items():
        path = directory / name
        if not verified(path, size, digest):
            hf_hub_download(
                repo_id="yandex/yambda", repo_type="dataset", revision=REVISION,
                filename=name, local_dir=directory, force_download=path.exists(),
            )
            if not verified(path, size, digest):
                raise OSError(f"Checksum or size mismatch: {path}")
        print(f"Verified {path}")


if __name__ == "__main__":
    download()
