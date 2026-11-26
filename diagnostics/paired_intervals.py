"""Paired intervals for the situation results (diagnostic only; reads saved results).

  python diagnostics/paired_intervals.py RESULTS_DIR

Reads exp_gate_situations_{sf,rome}_reps_<mechanism>.csv (one row per repetition, task and
policy) and reports, per evaluated setting and task, on all public groups:
  * each policy's mean task loss with a 95% interval;
  * the paired difference, gated minus query-only, with a 95% interval;
  * the relative reduction 1 - L_gated / L_query (and the same for the ungated release),
    with a 95% interval.

Method: the core's own interval method (decision_experiments._ci), a percentile bootstrap
over repetitions with 2,000 replicates (Efron & Tibshirani 1993). Pairing uses the same
repetition for both policies, which share their noise draws. For the relative reduction the
repetitions are resampled jointly and the ratio of mean losses is recomputed in each
replicate, so the uncertainty of both losses enters the interval. Repetitions reuse the same
datasets and overlapping partitions, so these intervals describe split-to-split variation
within one dataset pair, not variation across deployments.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

METRIC = {"hotspot": "topk_regret", "estimation": "mae", "support": "support_loss",
          "clipping": "clipping_loss"}
B, LEVEL, SEED = 2000, 0.95, 0


def _boot(values: np.ndarray, stat, rng) -> tuple:
    """Point statistic and percentile interval; `values` is (reps, k), resampled by row."""
    n = values.shape[0]
    idx = rng.integers(0, n, size=(B, n))
    reps = np.array([stat(values[i]) for i in idx])
    reps = reps[np.isfinite(reps)]
    a = (1 - LEVEL) / 2
    lo, hi = (np.quantile(reps, a), np.quantile(reps, 1 - a)) if reps.size else (np.nan, np.nan)
    return float(stat(values)), float(lo), float(hi)


def _ratio(v: np.ndarray) -> float:
    q = v[:, 0].mean()
    return np.nan if q <= 0 else 1.0 - v[:, 1].mean() / q


def summarize(results_dir: Path, mechanism: str = "gaussian") -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    frames = [pd.read_csv(results_dir / f"exp_gate_situations_{s}_reps_{mechanism}.csv") for s in ("sf", "rome")]
    d = pd.concat(frames)
    d = d[d.cells.str.startswith("all")]
    out = []
    for (setting, task), g in d.groupby(["evaluated_on", "task"], sort=False):
        m = METRIC[task]
        wide = g.pivot_table(index="rep", columns="policy", values=m)
        q, gt, ug = (wide[c].to_numpy(float) for c in ("always query-only", "guarded", "unguarded"))
        row = {"evaluated_on": setting, "task": task, "metric": m, "reps": len(wide),
               "gate_accept_rate": float(g[g.policy == "guarded"].gate_accepted.mean())}
        for name, v in (("query_only", q), ("gated", gt), ("without_gate", ug)):
            row[f"{name}_mean"], row[f"{name}_lo"], row[f"{name}_hi"] = _boot(v[:, None], lambda x: x[:, 0].mean(), rng)
        row["gated_minus_query"], row["diff_lo"], row["diff_hi"] = _boot(
            np.c_[gt - q], lambda x: x[:, 0].mean(), rng)
        row["gated_reduction"], row["gated_red_lo"], row["gated_red_hi"] = _boot(np.c_[q, gt], _ratio, rng)
        row["ungated_reduction"], row["ungated_red_lo"], row["ungated_red_hi"] = _boot(np.c_[q, ug], _ratio, rng)
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir", type=Path)
    ap.add_argument("--mechanism", default="gaussian")
    a = ap.parse_args()
    df = summarize(a.results_dir, a.mechanism)
    path = a.results_dir / f"exp_paired_intervals_{a.mechanism}.csv"
    df.to_csv(path, index=False)
    print(f"[exp_paired_intervals] -> {path}")
    cols = ["evaluated_on", "task", "gate_accept_rate", "query_only_mean", "gated_mean", "gated_minus_query",
            "diff_lo", "diff_hi", "gated_reduction", "gated_red_lo", "gated_red_hi"]
    print(df[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
