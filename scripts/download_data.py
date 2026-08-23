"""Fetch the benchmark dataset from Hugging Face into `data/`.

`data/` is git-ignored because `train.csv` is 150 MB, so this script is the
first step in reproducing anything in this repository.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "AIML-TUDA/dlam-ts-project-data-2026"
EXPECTED = ["train.csv", "validation_input.csv",
            "forecast_index_validation.csv", "metadata.json"]


def main() -> None:
    """Download the dataset and check the expected files arrived."""
    parser = argparse.ArgumentParser(description="Download the DLAM dataset.")
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    snapshot_download(repo_id=REPO_ID, repo_type="dataset", local_dir=str(args.out))

    missing = [name for name in EXPECTED if not (args.out / name).exists()]
    if missing:
        raise SystemExit(f"Download incomplete, missing: {missing}")

    for name in EXPECTED:
        size = (args.out / name).stat().st_size / 1e6
        print(f"  {name:34s} {size:8.1f} MB")
    print(f"\nDataset ready in {args.out}")


if __name__ == "__main__":
    main()
