#!/usr/bin/env python3
"""
Regenerate the full synthetic dataset (spectra, labels, truth_spectra with gal_ap + bg truth).

Backs up existing ``spectra/labels.csv`` and ``input_params.csv`` before overwrite.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

_pkg = Path(__file__).resolve().parents[1]
if str(_pkg) not in sys.path:
    sys.path.insert(0, str(_pkg))

from ai_extract.batch_generate_spectra import run_batch
from ai_extract.training.paths import artificial_data_root


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="", help="artificial_data root (default: canonical)")
    ap.add_argument("--n", type=int, default=0, help="observation count (default: from existing labels)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-backup", action="store_true")
    args = ap.parse_args()

    root = Path(args.root) if args.root else artificial_data_root()
    labels_path = root / "spectra" / "labels.csv"
    n = args.n
    if n <= 0:
        if labels_path.is_file():
            import pandas as pd

            n = len(pd.read_csv(labels_path))
        else:
            n = 800
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Regeneration requires a new --root; existing datasets are immutable")
    print(f"Regenerating {n} observations under {root} (seed={args.seed})")
    run_batch(n=n, output_dir=str(root), seed=args.seed, start_index=1, append=False)
    print("Done. New rows include blue_bg_truth, red_bg_truth, gal_ap truth, per-arm centers.")


if __name__ == "__main__":
    main()
