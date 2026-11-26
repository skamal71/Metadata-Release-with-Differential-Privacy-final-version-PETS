"""Record the per-block validation losses behind every gate decision (gate-reliability study).

  # mobility (block side from the primary run, as in run_decision_experiments.sh)
  DP_BLOCK=4 python diagnostics/gate_block_losses.py mobility --check evaluation_results/decision
  DP_BLOCK=2 python diagnostics/gate_block_losses.py mobility --check evaluation_results/decision/block_sensitivity_2x2
  # occupation income (blocks as in the primary ACS run)
  python diagnostics/gate_block_losses.py acs --check evaluation_results/acs_income

Each decision is recomputed by the core's own `gate_decide`, on exactly the partitions and seeds
of `cmd_gate` (transferred) and `cmd_gate_indomain` (in-domain). The core's
`block_bootstrap_losses` is wrapped, not changed: on the gate's primary validation call for each
task, the wrapper records every validation block's cell count and query-only and candidate losses,
then calls the original function. Nothing about the decision changes.

Checks, per decision:
  * reproduction: the recomputed relative gain, lower bound, chosen candidate, and decision equal
    those in the existing results (--check); the study is valid only if all of them match;
  * additivity: for the additive tasks (estimation, support, clipping), the cell-weighted block
    losses add up to the gate's validation losses, so block totals determine the gate's statistic.

Outputs (in --out): gate_block_losses.csv (one row per validation block) and
gate_block_decisions.csv (one row per decision, with the checks).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ADDITIVE = ("estimation", "support", "clipping")


def run(DE, setting_name: str, out_rows: list, dec_rows: list, workload: str):
    P, R = DE.P, DE.R
    original = DE.block_bootstrap_losses
    state = {"calls": {}, "ctx": None, "blocks": {}}

    def wrapped(sim_q, sim_m, cells, task, k, rng, B):
        n = state["calls"].get(task, 0)
        state["calls"][task] = n + 1
        if n == 0:                                    # the primary validation call (the second is the MC replicate)
            blocks = np.array([c["block"] for c in cells])
            rows = []
            for b in np.unique(blocks):
                cols = np.where(blocks == b)[0]
                rows.append({**state["ctx"], "task": task, "block": str(b), "n_cells": int(cols.size),
                             "loss_query": DE.task_loss(sim_q, task, k, cols),
                             "loss_meta": DE.task_loss(sim_m, task, k, cols)})
            full_q, full_m = DE.task_loss(sim_q, task, k), DE.task_loss(sim_m, task, k)
            if task in ADDITIVE:
                w = np.array([r["n_cells"] for r in rows], float)
                aq = float(np.dot(w, [r["loss_query"] for r in rows]) / w.sum())
                am = float(np.dot(w, [r["loss_meta"] for r in rows]) / w.sum())
                err = max(abs(aq - full_q), abs(am - full_m)) / max(abs(full_q), abs(full_m), 1e-12)
            else:
                err = float("nan")
            state["blocks"][task] = (rows, err, len(rows))
            out_rows.extend(rows)
        return original(sim_q, sim_m, cells, task, k, rng, B)

    DE.block_bootstrap_losses = wrapped
    try:
        sf = DE.sf_cells(None if workload == "acs" else DE.P.SF_PATH)
        DE.set_support_thresholds(sf)
        reps = 2 if DE.SMOKE else R.SPLIT_REPETITIONS
        decisions = []
        # transferred gate: exactly cmd_gate's partitions and seeds
        for r in range(reps):
            fit, sel, val = DE.split_blocks(sf, np.random.default_rng(P.RANDOM_SEED + 1000 + r))
            state.update(calls={}, blocks={}, ctx={"workload": workload, "config": setting_name,
                                                   "setting": "transferred", "rep": r, "fold": -1})
            pol = DE.gate_decide(fit, sel, val, P.RANDOM_SEED + 1000 + r)
            decisions.append((state["ctx"], pol, dict(state["blocks"])))
        # in-domain gate: exactly cmd_gate_indomain's folds, partitions, and seeds
        folds_n = 2 if DE.SMOKE else R.CROSSFIT_FOLDS
        for r in range(reps):
            folds = DE.crossfit_folds(sf, np.random.default_rng(P.RANDOM_SEED + 3000 + r), folds_n)
            for f, test in enumerate(folds):
                test_ids = {c["idx"] for c in test}
                rest = [c for c in sf if c["idx"] not in test_ids]
                seed = P.RANDOM_SEED + 4000 + 10 * r + f
                fit, sel, val = DE.split_blocks(rest, np.random.default_rng(seed))
                state.update(calls={}, blocks={}, ctx={"workload": workload, "config": setting_name,
                                                       "setting": "in-domain", "rep": r, "fold": f})
                pol = DE.gate_decide(fit, sel, val, seed)
                decisions.append((state["ctx"], pol, dict(state["blocks"])))
    finally:
        DE.block_bootstrap_losses = original
    for ctx, pol, blocks in decisions:
        for task, d in pol["tasks"].items():
            rows, err, m = blocks[task]
            dec_rows.append({**ctx, "task": task, "chosen_candidate": d["chosen"],
                             "validation_rel_gain": d["validation_rel_gain"], "validation_lcb": d["validation_lcb"],
                             "accept": d["accept"], "validation_blocks": m, "additivity_rel_error": err})


def check(dec, ref_dir: Path) -> dict:
    """Compare recomputed decisions with the existing results."""
    import pandas as pd
    out = {}
    for setting, fname, keys in (("transferred", "exp_gate_reps_gaussian.csv", ["rep", "task"]),
                                 ("in-domain", "exp_gate_indomain_folds_gaussian.csv", ["rep", "fold", "task"])):
        p = ref_dir / fname
        if not p.exists():
            out[setting] = f"missing {p}"
            continue
        ref = pd.read_csv(p)
        mine = dec[dec.setting == setting]
        m = mine.merge(ref, on=keys, suffixes=("", "_ref"), how="left")
        out[setting] = compare(m)
    return out


def compare(m) -> dict:
    """Compare recomputed (no suffix) with reference (_ref) decisions.

    Decisions must match EXACTLY: the chosen candidate and accept/reject. Numerical values (relative
    gain, lower bound) may differ by floating-point noise: continuous losses inherit tiny run-to-run
    differences from the allocation optimizer and multithreaded linear algebra. A numerical
    difference is accepted only if it is smaller than that decision's distance from the threshold,
    |reference bound - eta|, so it could not have changed the decision. NaN matches NaN (a value the
    gate leaves undefined)."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import prereg as R
    bad, rows, maxrel = 0, [], {}
    for c in ("chosen_candidate", "accept"):
        if c + "_ref" in m:
            a = m[c].astype(str).replace("nan", "")
            b = m[c + "_ref"].astype(str).replace("nan", "")
            diff = (a != b).to_numpy()
            bad += int(diff.sum()); rows += [(c, i, "decision differs") for i in np.where(diff)[0]]
    eta = m["task"].map(R.GATE_ETA).to_numpy(float)
    margin = np.abs(m["validation_lcb_ref"].to_numpy(float) - eta) if "validation_lcb_ref" in m else np.full(len(m), np.inf)
    cols = [c for c in ("validation_rel_gain", "validation_lcb") if c + "_ref" in m]
    for c in cols:
        a, b = m[c].to_numpy(float), m[c + "_ref"].to_numpy(float)
        both_nan = np.isnan(a) & np.isnan(b)
        d = np.where(both_nan, 0.0, np.abs(a - b))
        d = np.where(np.isnan(d), np.inf, d)                      # NaN on one side only: a real mismatch
        exceed = d >= np.where(np.isnan(margin), np.inf, margin)
        bad += int(exceed.sum()); rows += [(c, i, "difference reaches the threshold margin") for i in np.where(exceed)[0]]
        rel = d / np.maximum(np.abs(b), 1e-12)
        for t in m["task"].unique():
            sel = (m["task"] == t).to_numpy() & np.isfinite(rel)
            if sel.any():
                maxrel[f"{c}/{t}"] = max(maxrel.get(f"{c}/{t}", 0.0), float(rel[sel].max()))
    return {"decisions": len(m), "mismatches": bad,
            "rule": "decisions exact; numerical differences below each decision's margin |bound - eta|",
            "max_relative_difference": maxrel,
            "smallest_margin": float(np.nanmin(margin)) if np.isfinite(np.nanmin(margin)) else None,
            "mismatch_examples": [{"field": c, "why": why, **{k: (None if pd_isna(v) else v) for k, v in m.iloc[i][
                [k for k in ("rep", "fold", "task", c, c + "_ref") if k in m]].to_dict().items()}}
                for c, i, why in rows[:10]]}


def pd_isna(v):
    try:
        return bool(np.isnan(v))
    except TypeError:
        return False


def _unused():
    out = {}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workload", choices=["mobility", "acs"])
    ap.add_argument("--check", required=True, help="results directory of the primary run, for the reproduction check")
    ap.add_argument("--out", default="evaluation_results/gate_reliability")
    ap.add_argument("--acs-root", default="data/acs")
    a = ap.parse_args()
    sys.path.insert(0, str(REPO))
    import pandas as pd
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.workload == "mobility":
        import decision_experiments as DE
        config = f"block{DE.R.BLOCK}"
    else:
        from extensions.acs_income import acs_workload as W
        dep = json.loads((Path(a.check) / "acs_dependence.json").read_text())
        prep = W.prepare(a.acs_root, False, synthetic=bool(os.environ.get("DP_ACS_SYNTHETIC")))
        DE = W.install(prep, str(out / "acs_scratch"), use_clusters=bool(dep["use_clusters"]))
        config = "clusters" if dep["use_clusters"] else "single"
    blocks, dec = [], []
    run(DE, config, blocks, dec, a.workload)
    bdf, ddf = pd.DataFrame(blocks), pd.DataFrame(dec)
    tag = f"{a.workload}_{config}"
    bdf.to_csv(out / f"gate_block_losses_{tag}.csv", index=False)
    ddf.to_csv(out / f"gate_block_decisions_{tag}.csv", index=False)
    rep = check(ddf, Path(a.check))
    add = ddf[ddf.task.isin(ADDITIVE)].additivity_rel_error
    summary = {"workload": a.workload, "config": config, "decisions": len(ddf), "blocks_recorded": len(bdf),
               "validation_blocks_by_setting": ddf.groupby("setting").validation_blocks.agg(["min", "max"]).to_dict(),
               "additivity_max_rel_error": float(add.max()) if len(add) else None, "reproduction": rep}
    (out / f"gate_block_summary_{tag}.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    ok = all(isinstance(v, dict) and v["mismatches"] == 0 for v in rep.values()) and (add.max() < 1e-9 if len(add) else True)
    if not ok:
        raise SystemExit("gate_block_losses: reproduction or additivity check FAILED; do not use these block losses")
    print("checks passed: every decision reproduced exactly, block losses add up to the gate's losses")


if __name__ == "__main__":
    main()
