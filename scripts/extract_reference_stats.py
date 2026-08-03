#!/usr/bin/env python3
"""Extract the trusted FD-Loss reference-statistics bundle into data/fid_stats."""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bundle", default="data/fid_stats/paper_ref_stats.pkl"
    )
    parser.add_argument("--output-dir", default="data/fid_stats")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    bundle_path = Path(args.bundle)
    output_dir = Path(args.output_dir)
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Missing statistics bundle: {bundle_path}")

    # Pickle can execute code while loading. Only use the bundle downloaded from
    # the official jjiaweiyang/FD-Loss Hugging Face repository.
    with bundle_path.open("rb") as handle:
        bundle = pickle.load(handle)
    if not isinstance(bundle, dict):
        raise TypeError("Expected the statistics bundle to contain a dictionary")

    output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for name, arrays in bundle.items():
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError(f"Unsafe output filename in bundle: {name!r}")
        if not name.endswith(".npz") or not isinstance(arrays, dict):
            raise ValueError(f"Malformed statistics entry: {name!r}")
        path = output_dir / name
        if path.exists() and not args.overwrite:
            print(f"skip existing: {path}")
            continue
        np.savez(path, **arrays)
        print(f"wrote: {path}")
        written += 1
    print(f"done: wrote {written} file(s)")


if __name__ == "__main__":
    main()

