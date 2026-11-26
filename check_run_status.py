"""Report which steps of run_decision_experiments.sh (run D) completed.

    python3 check_run_status.py                 # default: evaluation_results/decision

Each step is identified by the LAST file it writes, so a present file means the step finished.
"""
from __future__ import annotations

import datetime as dt
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "evaluation_results/decision")
M = "gaussian"
REPS = 20


def steps(alt: str):
    sub = f"block_sensitivity_{alt}x{alt}"
    return [
        ("information-flow checks", "exp_information_flow_check.txt"),
        ("block size", f"exp_block_size_{M}.json"),
        ("clipping count vs. bias", f"exp_clipping_count_distinguishability_{M}.csv"),
        ("worked example", f"exp_worked_example_{M}.json"),
        ("held-out calibration", f"exp_heldout_calibration_{M}.csv"),
        ("field analysis", f"exp_fields_realized_{M}.csv"),
        ("decision tasks", f"exp_tasks_ablation_{M}.csv"),
        ("gate (Rome)", f"exp_gate_eta_ablation_{M}.csv"),
        ("gate (SF in-domain)", f"exp_gate_situations_sf_reps_{M}.csv"),
        ("situations summary", f"exp_decision_hierarchy_{M}.csv"),
        (f"block sensitivity {alt}x{alt}: gate (Rome)", f"{sub}/exp_gate_eta_ablation_{M}.csv"),
        (f"block sensitivity {alt}x{alt}: gate (SF in-domain)", f"{sub}/exp_gate_situations_sf_reps_{M}.csv"),
        (f"block sensitivity {alt}x{alt}: situations", f"{sub}/exp_decision_hierarchy_{M}.csv"),
        ("transfer decomposition", f"exp_transfer_decomposition_{M}.csv"),
        ("remapping (last step)", f"exp_remap_metadata_benefit_{M}.csv"),
    ]


def main():
    if not ROOT.is_dir():
        sys.exit(f"{ROOT} not found: run this from the repository folder")
    alt = "2"
    bs = ROOT / f"exp_block_size_{M}.json"
    if bs.exists():
        import json
        alt = str(json.loads(bs.read_text()).get("alternative_block_for_sensitivity", 2))
    print(f"Run D status in {ROOT}\n")
    first_missing = None
    for i, (name, f) in enumerate(steps(alt), 1):
        p = ROOT / f
        if p.exists():
            t = dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            print(f"  [done]    {i:2d}. {name:48s} finished {t}")
        else:
            print(f"  [MISSING] {i:2d}. {name}")
            first_missing = first_missing or (i, name)
    print()
    flow = ROOT / "exp_information_flow_check.txt"
    if flow.exists():
        txt = flow.read_text()
        print(f"Information-flow checks: {txt.count('[PASS]')} PASS, {txt.count('[FAIL]')} FAIL (expect 12 PASS, 0 FAIL)")
    for label, f in (("Rome gate", f"exp_gate_reps_{M}.csv"), ("SF in-domain gate", f"exp_gate_indomain_folds_{M}.csv")):
        p = ROOT / f
        if p.exists():
            reps = pd.read_csv(p)["rep"].nunique()
            print(f"{label}: {reps} of {REPS} repetitions recorded")
    running = subprocess.run(["pgrep", "-fl", "decision_experiments"], capture_output=True, text=True).stdout.strip()
    print()
    if running:
        print("Run D is STILL RUNNING in the background:\n  " + running.replace("\n", "\n  "))
    elif first_missing:
        print(f"Run D is NOT running and stopped before step {first_missing[0]} ({first_missing[1]}).")
    else:
        print("Run D finished: every step completed.")


if __name__ == "__main__":
    main()
