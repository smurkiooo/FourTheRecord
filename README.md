# Recommendo

This repository is under development. The first version prepares listening histories and builds track codes. Model training and recommendation results will follow.

Can a next-track recommender keep its accuracy when each song has a four-byte code? Recommendo assigns codes from audio embeddings in [Yambda](https://huggingface.co/datasets/yandex/yambda). Each byte identifies a cluster at one of four levels. Two tracks can share part of a code, so a future model can learn from their listening histories through the same parameters. Tracks keep their original Yambda IDs even when their full codes match.

The planned experiment compares a dense track table, audio codes and the same codes shuffled among tracks. The two measurements are the size of the inference package and how often the next track appears in the top 20. Four bytes describes the code for one track. The inference package will also contain model weights and a catalog.

## Try it without the dataset

From the repository root, use Python 3.13. The tests create small Parquet files and run them through the split and quantization steps. They also exercise the download checks with a local fixture.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Build codes from Yambda

The two downloads total 14.18 GB. Allow extra disk space for the temporary vector database and the output files. The downloader checks each file against the SHA-256 digest from the pinned dataset revision. Run these commands in order from the repository root.

```sh
python -m recommendo.download
python -m recommendo.prepare
python -m recommendo.quantize
```

Preparation samples up to 1,000 users who listened during the training window. It keeps plays of at least 50% and counts each track once per user and timestamp. When two different tracks qualify at the same timestamp, it drops that group because the log cannot establish their order.

All users share a 120-day training window and two subsequent 14-day windows. A 30-minute gap separates adjacent windows. The catalog contains up to 30,000 tracks with valid audio vectors, ranked by training frequency. The validation and test files use that same catalog.

The quantizer fits 128 cluster centers to the normalized audio vectors. It subtracts the assigned center from each vector and fits the next level to the residuals. After four levels, each track has four center indices.

## Inspect the output

| Path | Contents |
| --- | --- |
| `artifacts/prepared/{train,validation,test}.parquet` | Chronological events per user, with original track IDs |
| `artifacts/prepared/manifest.json` | Dataset revision, time boundaries and event counts before and after catalog filtering |
| `artifacts/prepared/item_ids.npy`, `audio.npy` | Sorted track IDs and normalized audio vectors in matching row order |
| `artifacts/semantic_ids.npz` | Track IDs, a four-column byte array named `codes`, and the four codebooks named `centers` |

To rebuild the splits, move the existing `artifacts/prepared` directory first. For a short operating procedure, see the [Simplified Technical English README](ASD-STE100-Readme.md).
