"""Summary of the regime-cutoff ablation (diagnostic only; reads saved results).

  python diagnostics/regime_ablation_summary.py evaluation_results/regime_ablation

For each workload and each cutoff rule, reads the `tasks` step's paired differences
(the continuous metadata release minus the full-budget query, per task metric, with the
core's 95% intervals) and reports the verdict per task: "metadata better" when the interval
lies below zero, "metadata worse" when it lies above, "no difference" otherwise. A row is
flagged when its verdict differs from the primary cutoffs' verdict for the same task and
evaluation setting. The conclusions hold across cutoff rules exactly when nothing is flagged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

METRICS = {"mae": "estimation", "topk_regret": "hotspots", "support_loss": "support",
           "clipping_loss": "clipping"}
POLICY = "query 0.5 + continuous"
LABELS = {"acs": {"SF->Rome": "CA->TX", "Rome->Rome (spatial cross-fit)": "TX->TX (cross-fit)"},
          "mobility": {}}


def verdict(lo: float, hi: float) -> str:
    if hi < 0:
        return "metadata better"
    if lo > 0:
        return "metadata worse"
    return "no difference"


def summarize(root: Path, mechanism: str = "gaussian") -> pd.DataFrame:
    rows = []
    for wdir in sorted(p for p in root.iterdir() if p.is_dir()):
        for vdir in sorted(p for p in wdir.iterdir() if p.is_dir()):
            f = vdir / f"exp_tasks_paired_differences_{mechanism}.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f)
            d = d[(d.policy == POLICY) & (d.setting == "primary") & d.cells.str.startswith("all")
                  & d.metric.isin(METRICS)]
            meta = json.loads((vdir / "regime_variant.json").read_text()) if (vdir / "regime_variant.json").exists() else {}
            for _, r in d.iterrows():
                rows.append({"workload": wdir.name, "variant": vdir.name,
                             "evaluation": LABELS.get(wdir.name, {}).get(r.calibration, r.calibration),
                             "task": METRICS[r.metric], "metadata_minus_query": r.minus_query_only,
                             "lo": r.lo, "hi": r.hi, "verdict": verdict(r.lo, r.hi),
                             "regime_shares": json.dumps({k: round(v, 3) for k, v in meta.get("regime_shares", {}).items()})})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    ref = df[df.variant == "current"].set_index(["workload", "evaluation", "task"]).verdict
    df["same_as_primary"] = [ref.get((w, e, t)) == v for w, e, t, v in
                             zip(df.workload, df.evaluation, df.task, df.verdict)]
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    df = summarize(a.root)
    if df.empty:
        raise SystemExit(f"no ablation results under {a.root}")
    path = a.root / "regime_ablation_summary.csv"
    df.to_csv(path, index=False)
    print(f"[regime_ablation_summary] -> {path}")
    print(df.drop(columns="regime_shares").round(4).to_string(index=False))
    flagged = df[~df.same_as_primary]
    print("\nVerdict changes relative to the primary cutoffs:", "none" if flagged.empty else "")
    if not flagged.empty:
        print(flagged[["workload", "variant", "evaluation", "task", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
