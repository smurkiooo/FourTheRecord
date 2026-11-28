# Recommendo

This repository is under development. Future versions will include the recommendation model and the test results.

## Purpose

The software makes a code for each track in a music catalog. Each code contains four bytes. The software uses audio vectors from the Yambda dataset to make the codes. Different tracks can have the same code. Each track keeps its original identifier.

## Installation

1. Open a terminal in the project directory.
2. Use Python 3.13 to make a virtual environment.

   ```sh
   python3.13 -m venv .venv
   ```

3. Activate the virtual environment.

   ```sh
   source .venv/bin/activate
   ```

4. Install the software packages.

   ```sh
   python -m pip install -r requirements.txt
   ```

5. Do the tests with the small test dataset.

   ```sh
   python -m unittest discover -s tests -v
   ```

## Data preparation

The two input files require 14.18 GB of disk space. The software also needs space for temporary files and output files.

1. Download the input files.

   ```sh
   python -m recommendo.download
   ```

   The software checks the size and the SHA-256 digest of each file.

2. If the directory `artifacts/prepared` exists, move it to a different location.
3. Prepare the catalog and the three data files.

   ```sh
   python -m recommendo.prepare
   ```

   The software selects tracks from the training period. It uses the same catalog for the validation period and the test period.

4. Make the track codes.

   ```sh
   python -m recommendo.quantize
   ```

## Output files

The directory `artifacts/prepared` contains the training, validation, and test files. The file `manifest.json` in this directory gives the time limits and the number of events.

The file `artifacts/semantic_ids.npz` contains three arrays.

| Array | Contents |
| --- | --- |
| `item_ids` | The original track identifiers |
| `codes` | Four bytes for each track |
| `centers` | The cluster centers for the four levels |

Use the same row number in `item_ids` and `codes` to find a track and its code.
