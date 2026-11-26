"""Re-run the reproduction check of gate_block_losses.py on its SAVED outputs (no recomputation).

  python diagnostics/gate_block_recheck.py mobility_block4 --check evaluation_results/decision

The first version of the check counted an undefined value (NaN) against an undefined reference
value as a mismatch. This script compares the saved recomputed decisions with the primary results
NaN-aware, prints every real mismatch, and only if there are none updates the saved summary
(recording the check version), so the simulation can use the block losses.
"""
import argparse, json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_block_losses import compare

ap = argparse.ArgumentParser()
ap.add_argument("tag", help="e.g. mobility_block4, mobility_block2, acs_single")
ap.add_argument("--check", required=True)
ap.add_argument("--dir", default="evaluation_results/gate_reliability")
a = ap.parse_args()
d = Path(a.dir)
dec = pd.read_csv(d / f"gate_block_decisions_{a.tag}.csv")
rep = {}
for setting, fname, keys in (("transferred", "exp_gate_reps_gaussian.csv", ["rep", "task"]),
                             ("in-domain", "exp_gate_indomain_folds_gaussian.csv", ["rep", "fold", "task"])):
    ref = pd.read_csv(Path(a.check) / fname)
    m = dec[dec.setting == setting].merge(ref, on=keys, suffixes=("", "_ref"), how="left")
    rep[setting] = compare(m)
    print(f"{setting}: {rep[setting]['decisions']} decisions, mismatches = {rep[setting]['mismatches']}, "
          f"smallest margin |bound - eta| = {rep[setting]['smallest_margin']}")
    for k, v in sorted(rep[setting]["max_relative_difference"].items()):
        print(f"    largest relative difference {k}: {v:.1e}")
    for ex in rep[setting]["mismatch_examples"]:
        print("   ", ex)
total = sum(v["mismatches"] for v in rep.values())
if total:
    raise SystemExit("REAL MISMATCHES: the recomputed decisions differ from the primary results; "
                     "do not use these block losses. Paste this output.")
sp = d / f"gate_block_summary_{a.tag}.json"
s = json.loads(sp.read_text())
s["reproduction"] = rep
s["reproduction_check_version"] = 3
sp.write_text(json.dumps(s, indent=2, default=str))
print("checks passed: every decision reproduced exactly; numerical differences are below every decision's margin; summary updated")
