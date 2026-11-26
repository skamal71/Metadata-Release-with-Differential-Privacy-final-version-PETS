"""Collect the slot-length (and optional C) ablation into one table per mechanism."""
from __future__ import annotations
import argparse, re
from pathlib import Path
import pandas as pd


def one(d: Path, mech: str) -> dict | None:
    m = re.match(r"slot([\d.]+)_C([\d.]+)", d.name)
    if not m:
        return None
    rec = {"slot_min": float(m.group(1)), "C": float(m.group(2)), "mechanism": mech}
    try:
        cs = pd.read_csv(d / f"exp_contrib_summary_{mech}.csv").set_index("city")
        for city in ("SF", "Rome"):
            rec[f"{city}_cells"] = cs.loc[city, "occupied_cells"]
            rec[f"{city}_share_clipped"] = cs.loc[city, "share_contrib_gt_C"]
            rec[f"{city}_cbar"] = cs.loc[city, "mean_T_over_entities"]
        ls = pd.read_csv(d / f"exp_link_shift_{mech}.csv")
        g = ls[(ls.tier == "All") & (ls.field == "tau_group_count")]
        rec["group_link_shift_SD"] = float(g.shift_in_SD_units.iloc[0]) if len(g) else float("nan")
        ind = pd.read_csv(d / f"exp_in_domain_{mech}.csv")
        ind = ind[ind.stratum == "Global"]
        for cal, tag in (("SF->Rome", "SF"), ("Rome->Rome (cross-fit)", "inDomain")):
            for rel in ("base", "joint"):
                r = ind[(ind.calibration == cal) & (ind.release == rel)]
                if len(r):
                    rec[f"{tag}_{rel}_MAE"] = float(r.MAE.iloc[0])
                    rec[f"{tag}_{rel}_cov"] = float(r.coverage90.iloc[0])
        fr = pd.read_csv(d / f"budget_frontier_summary_{mech}.csv")
        fr = fr[fr.evaluation_stratum == "Global"]
        for q, tag in ((0.5, "split_0.5"), (1.5, "allquery_1.5")):
            r = fr[(fr.query_budget - q).abs() < 1e-9]
            if len(r):
                rec[f"frontier_{tag}_MAE"] = float(r.joint_abs_error.iloc[0])
                rec[f"frontier_{tag}_cov"] = float(r.joint_coverage90.iloc[0])
    except FileNotFoundError as e:
        rec["missing"] = str(e).split(":")[-1].strip()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="evaluation_results/slot_ablation")
    a = ap.parse_args()
    root = Path(a.root)
    for mech in ("laplace", "gaussian"):
        rows = [r for d in sorted(root.iterdir()) if d.is_dir() for r in [one(d, mech)] if r]
        rows = [r for r in rows if "missing" not in r or len(r) > 4]  # skip mechanisms not run
        if not rows:
            continue
        df = pd.DataFrame(rows).sort_values(["slot_min", "C"])
        out = root / f"slot_ablation_summary_{mech}.csv"
        df.to_csv(out, index=False)
        with pd.option_context("display.width", 250, "display.max_columns", 40):
            print(f"\n== {mech} ==  -> {out}")
            print(df.to_string(index=False))


if __name__ == "__main__":
    main()
