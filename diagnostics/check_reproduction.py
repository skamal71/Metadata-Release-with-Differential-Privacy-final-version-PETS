"""Reproduction check for the regime ablation (diagnostic only).

  python diagnostics/check_reproduction.py ABLATION_CURRENT_DIR PRIMARY_RESULTS_DIR

The ablation's "current" variant reruns the primary cutoffs, so its `tasks` results must
equal the primary run's exactly. Any difference means the ablation harness is configured
differently from the primary run (e.g., a different block size), and its other variants
would not be comparable. Exits with status 1, naming the differing rows, if any value
differs; the ablation script then stops before running any other variant.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["calibration", "policy", "setting", "cells"]
COLUMNS = ["mae", "coverage90", "topk_regret", "topk_overlap", "support_loss", "clipping_loss"]
# ACS results are relabelled after a run; map them back so both files use one vocabulary.
LABELS = {"CA->TX": "SF->Rome", "TX->TX (spatial cross-fit)": "Rome->Rome (spatial cross-fit)"}
TOL = 1e-9          # deterministic runs with fixed seeds: equality up to CSV round-off


def load(d: Path) -> pd.DataFrame:
    f = d / "exp_tasks_gaussian.csv"
    if not f.exists():
        sys.exit(f"reproduction check: {f} not found")
    df = pd.read_csv(f)
    df["calibration"] = df["calibration"].replace(LABELS)
    return df


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    new, ref = load(Path(sys.argv[1])), load(Path(sys.argv[2]))
    m = new.merge(ref, on=KEY, suffixes=("_new", "_ref"), how="outer", indicator=True)
    unmatched = m[m["_merge"] != "both"]
    if len(unmatched):
        print(f"reproduction check FAILED: {len(unmatched)} rows present in only one run")
        print(unmatched[KEY + ["_merge"]].head(10).to_string(index=False))
        sys.exit(1)
    bad = []
    for c in COLUMNS:
        a, b = m[c + "_new"].to_numpy(float), m[c + "_ref"].to_numpy(float)
        diff = ~((np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= TOL))
        for i in np.flatnonzero(diff):
            bad.append((m.loc[i, "calibration"], m.loc[i, "policy"], m.loc[i, "setting"], c, a[i], b[i]))
    if bad:
        print(f"reproduction check FAILED: {len(bad)} values differ from the primary run; first ones:")
        for row in bad[:10]:
            print("  ", " | ".join(str(x) for x in row))
        sys.exit(1)
    print(f"reproduction check passed: all {len(m)} rows and {len(COLUMNS)} metrics equal the primary run")


if __name__ == "__main__":
    main()
