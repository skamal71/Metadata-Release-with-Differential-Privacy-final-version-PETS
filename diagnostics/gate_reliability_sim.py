"""Gate reliability: how often does the gate's rule accept when the true gain is known?
(Pre-registration: PREREG_GATE_RELIABILITY.md.)

  python diagnostics/gate_reliability_sim.py --dir evaluation_results/gate_reliability

Input: the gate_block_losses_*.csv / gate_block_decisions_*.csv written by gate_block_losses.py
(each must have passed its reproduction and additivity checks).

For each workload configuration, setting (in-domain, transferred), and additive task:
  * population: every recorded validation block (cell count, query-only loss, candidate loss);
  * true gain g, set exactly in two pre-registered ways, on the same draws (common random numbers):
      - additive (primary): candidate losses shifted by a constant per cell, which preserves the
        spread of the paired differences but can push small losses below zero;
      - multiplicative (sensitivity): candidate losses scaled by a constant, which keeps them
        non-negative but changes their spread; infeasible (and reported as such) when the
        candidate's losses are all zero or the target would need a negative loss;
    the conclusion is robust if the two shifts give the same verdict;
  * gains: 0 (no benefit), eta = 0.05 (the threshold, where the guarantee binds), and the
    quartiles of the observed validation gains of harmful (< 0) and beneficial (> eta) decisions
    for that task, from the real runs;
  * each replicate draws m blocks with replacement (m = the setting's real validation block
    count) and applies the gate's rule exactly: relative gain with the task's loss floor, B
    block-bootstrap replicates, lower bound at the alpha = 0.05 / 4 quantile, accept if > eta.
Outputs: gate_reliability_oc.csv (acceptance rates with Clopper-Pearson 95% intervals) and
gate_reliability_verdict.json (the pre-registered criterion).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ADDITIVE = ("estimation", "support", "clipping")


def clopper_pearson(k: int, n: int, level: float = 0.95):
    from scipy.stats import beta
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def shifted_population(n, lq, lm, g, floor):
    """Shift candidate losses by a constant per cell so the population relative gain equals g."""
    Lq = np.dot(n, lq) / n.sum()
    Lm = np.dot(n, lm) / n.sum()
    target_Lm = Lq - g * max(Lq, floor)
    return lm + (target_Lm - Lm)


def scaled_population(n, lq, lm, g, floor):
    """Scale candidate losses by a constant so the population relative gain equals g.
    Returns None when infeasible (all-zero candidate losses, or a negative target loss)."""
    Lq = np.dot(n, lq) / n.sum()
    Lm = np.dot(n, lm) / n.sum()
    target_Lm = Lq - g * max(Lq, floor)
    if Lm <= 0 or target_Lm < 0:
        return None
    return lm * (target_Lm / Lm)


def acceptance(n, lq, lms, m, reps, B, alpha, eta, floor, rng, chunk=200):
    """Accept counts of the gate's exact rule for each candidate-loss vector in `lms`, all on the
    SAME validation samples and bootstrap draws (common random numbers)."""
    N = len(n)
    Sq = n * lq
    Sms = [None if lm is None else n * lm for lm in lms]
    acc = [0] * len(lms)
    done = 0
    while done < reps:
        r = min(chunk, reps - done)
        draw = rng.integers(0, N, size=(r, m))                          # the validation sample
        boot = rng.integers(0, m, size=(r, B, m))                       # block bootstrap within it
        idx = np.take_along_axis(np.broadcast_to(draw[:, None, :], (r, B, m)), boot, axis=2)
        cq, cn = Sq[idx].sum(2), n[idx].sum(2)
        Lq_b = cq / cn
        for j, Sm in enumerate(Sms):
            if Sm is None:
                continue
            Lm_b = Sm[idx].sum(2) / cn
            gains = (Lq_b - Lm_b) / np.maximum(Lq_b, floor)
            acc[j] += int((np.quantile(gains, alpha, axis=1) > eta).sum())
        done += r
    return acc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="evaluation_results/gate_reliability")
    ap.add_argument("--reps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261111)
    a = ap.parse_args()
    sys.path.insert(0, str(REPO))
    import pandas as pd
    import prereg as R
    d = Path(a.dir)
    B, eta_all, floor_all = R.GATE_BOOTSTRAP, R.GATE_ETA, R.GATE_LOSS_FLOOR
    alpha = (1 - R.GATE_CONFIDENCE) / 4
    rng = np.random.default_rng(a.seed)
    rows = []
    for bf in sorted(d.glob("gate_block_losses_*.csv")):
        tag = bf.stem.replace("gate_block_losses_", "")
        blocks = pd.read_csv(bf)
        dec = pd.read_csv(d / f"gate_block_decisions_{tag}.csv")
        summ = json.loads((d / f"gate_block_summary_{tag}.json").read_text())
        rep_ok = all(isinstance(v, dict) and v["mismatches"] == 0 for v in summ["reproduction"].values())
        if not rep_ok or (summ["additivity_max_rel_error"] or 0) > 1e-9:
            raise SystemExit(f"{tag}: block losses did not pass their checks; not used")
        for (setting, task), pop in blocks[blocks.task.isin(ADDITIVE)].groupby(["setting", "task"]):
            eta, floor = eta_all[task], floor_all[task]
            m = int(dec[(dec.setting == setting) & (dec.task == task)].validation_blocks.mode().iloc[0])
            n = pop.n_cells.to_numpy(float); lq = pop.loss_query.to_numpy(float); lm0 = pop.loss_meta.to_numpy(float)
            obs = dec[(dec.setting == setting) & (dec.task == task)].validation_rel_gain.dropna().to_numpy() \
                if "validation_rel_gain" in dec else np.array([])
            grid = {"no benefit": 0.0, "threshold (eta)": eta}
            harm, ben = obs[obs < 0], obs[obs > eta]
            for lab, vals in (("harmful", harm), ("beneficial", ben)):
                for q in (0.25, 0.5, 0.75):
                    if vals.size:
                        grid[f"{lab} q{int(q * 100)}"] = float(np.quantile(vals, q))
            for lab, g in grid.items():
                lm_add = shifted_population(n, lq, lm0, g, floor)
                lm_mul = scaled_population(n, lq, lm0, g, floor)
                ks = acceptance(n, lq, [lm_add, lm_mul], m, a.reps, B, alpha, eta, floor, rng)
                for shift, lm, k in (("additive", lm_add, ks[0]), ("multiplicative", lm_mul, ks[1])):
                    feasible = lm is not None
                    lo, hi = clopper_pearson(k, a.reps) if feasible else (np.nan, np.nan)
                    rows.append({"shift": shift, "feasible": feasible,
                                 "share_negative_shifted_losses": float(np.mean(lm < 0)) if feasible else np.nan,
                                 "config": tag, "setting": setting, "task": task, "validation_blocks": m,
                                 "population_blocks": len(n), "true_gain_label": lab, "true_gain": g,
                                 "replicates": a.reps, "accepted": k if feasible else np.nan,
                                 "accept_rate": k / a.reps if feasible else np.nan,
                                 "cp_lo": lo, "cp_hi": hi, "nominal": alpha})
            print(f"{tag:18s} {setting:11s} {task:10s} m={m:3d} done", flush=True)
    oc = pd.DataFrame(rows)
    oc.to_csv(d / "gate_reliability_oc.csv", index=False)
    def verdict_for(at):
        at = at[at.feasible]
        sup, vio = bool((at.cp_hi <= 2 * alpha).all()), bool((at.cp_lo > alpha).any())
        return {"verdict": "violated" if vio else ("supported" if sup else "inconclusive"),
                "rows": int(len(at)),
                "at_threshold": at[["config", "setting", "task", "validation_blocks", "accept_rate", "cp_lo", "cp_hi",
                                    "share_negative_shifted_losses"]].to_dict("records")}
    at_all = oc[oc.true_gain_label == "threshold (eta)"]
    per = {sh: verdict_for(at_all[at_all["shift"] == sh]) for sh in ("additive", "multiplicative")}
    verdict = {"criterion": "at g = eta: supported if every cp_hi <= 2 x nominal; violated if any cp_lo > nominal; "
                            "primary = additive shift, sensitivity = multiplicative shift (pre-registered)",
               "nominal_per_task": alpha,
               "additive (primary)": per["additive"], "multiplicative (sensitivity)": per["multiplicative"],
               "infeasible_multiplicative_rows": int((~oc[oc["shift"] == "multiplicative"].feasible).sum()),
               "rows_with_negative_additive_losses": int((oc[oc["shift"] == "additive"].share_negative_shifted_losses > 0).sum())}
    same = per["additive"]["verdict"] == per["multiplicative"]["verdict"]
    verdict["conclusion"] = (f"robust: both shifts give '{per['additive']['verdict']}'" if same else
                             f"not robust: additive '{per['additive']['verdict']}', multiplicative "
                             f"'{per['multiplicative']['verdict']}'; report both")
    (d / "gate_reliability_verdict.json").write_text(json.dumps(verdict, indent=2, default=float))
    print(oc.round(4).to_string(index=False))
    print("\nCONCLUSION:", verdict["conclusion"])


if __name__ == "__main__":
    main()
