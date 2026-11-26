"""Regime-transfer diagnostic (evaluation only; the core is unchanged).

  DP_RESULTS_DIR=evaluation_results/regime_transfer python diagnostics/regime_transfer_diagnostic.py

Question 1. The regime cutoffs are derived on the public source (San Francisco) as absolute
values of the released Y and applied unchanged to the target (Rome). Where do Rome's released
answers fall under them, and how does the query-only analyst fare in each regime?

Question 2. If Rome's regimes were instead derived from Rome's *released* answers by the same
rule (Dalenius-Hodges on the released Y: "rank-matched" regimes), what would change? Deriving
cutoffs from the released answers is post-processing of an already private release, so it
would cost no privacy budget. Everything else is held fixed: the analyst models and the
allocations are fitted on San Francisco under San Francisco's cutoffs, and only the cutoffs
used to assign Rome's released Y to a regime differ.

Rome's true values are used only to score decisions, as in every target evaluation of the
paper. This is a diagnostic: it does not change the method, and it reports whatever it shows.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
POLICIES = ("query-only (full budget)", "query 0.5 + continuous", "query 0.5 + single:tau_count",
            "query 0.5 + single:tau_group_count")


def shares(y: np.ndarray, cut: dict) -> dict:
    r, s = cut["rural_max"], cut["suburban_max"]
    return {"Rural": float(np.mean(y <= r)), "Suburban": float(np.mean((y > r) & (y <= s))),
            "Urban": float(np.mean(y > s))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sf", default=None)
    ap.add_argument("--rome", default=None)
    a = ap.parse_args()
    sys.path.insert(0, str(REPO))
    import pandas as pd
    from scipy.stats import norm
    import decision_experiments as DE
    P, R, A = DE.P, DE.R, DE.A
    out = DE.OUT
    out.mkdir(parents=True, exist_ok=True)

    sf = DE.sf_cells(a.sf or P.SF_PATH)                  # derives San Francisco's cutoffs
    rome = DE.rome_cells(a.rome or P.ROME_PATH)
    DE.set_support_thresholds(sf)
    sf_cut = dict(P.TIER_CUTOFFS)

    # The same rule on both cities' released answers (20 query releases per occupied cell)
    y_sf = P.source_released_Y([c["cd"] for c in sf])
    y_rome = P.source_released_Y([c["cd"] for c in rome])
    q1, q2 = P.dalenius_hodges_cutoffs(y_rome)
    rome_cut = {"rural_max": q1, "suburban_max": q2}
    summary = {"sf_cutoffs": sf_cut, "rome_released_cutoffs": rome_cut,
               "released_Y_quantiles": {
                   "SF": {str(q): float(np.quantile(y_sf, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
                   "Rome": {str(q): float(np.quantile(y_rome, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}},
               "regime_shares": {"SF under SF cutoffs": shares(y_sf, sf_cut),
                                 "Rome under SF cutoffs (deployed)": shares(y_rome, sf_cut),
                                 "Rome under Rome-released cutoffs": shares(y_rome, rome_cut)}}

    # Models and allocations: fitted on San Francisco under San Francisco's cutoffs, once
    mq = A.build_models(sf, DE.MECH, R.QUERY_BUDGET, P.RANDOM_SEED)
    mB = A.build_models(sf, DE.MECH, R.TOTAL_BUDGET, P.RANDOM_SEED)
    pols = DE._policies(mq, mB)
    nt = DE._trials()
    tau = R.CLIPPING_TAU
    rows, regime_rows = [], []
    for cond, cut in (("SF cutoffs (deployed)", sf_cut), ("Rome-released cutoffs (rank-matched)", rome_cut)):
        P.TIER_CUTOFFS.update(cut)                         # only the assignment of Rome's Y changes
        for name in POLICIES:
            sim = DE._run(rome, pols[name], nt)
            pc, rc, fc, lc = DE.clipping_metrics(sim, tau)
            ps, rs, fs, ls = DE.support_metrics(sim, R.SUPPORT_SHARE_PRIMARY)
            rows.append({"condition": cond, "policy": name,
                         "mae": float(np.nanmean(np.abs(sim["mT"] - sim["T"]))),
                         "clipping_loss": float(np.mean(lc)), "clipping_precision": float(np.nanmean(pc)),
                         "clipping_recall": float(np.nanmean(rc)),
                         "support_loss": float(np.mean(ls)), "support_precision": float(np.nanmean(ps)),
                         "support_recall": float(np.nanmean(rs))})
            if name == "query-only (full budget)":
                # per regime (by each cell's true activity under this condition's cutoffs)
                T = np.array([c["T"] for c in rome])
                reg = np.array([P.assign_tier_from_Y(t) for t in T])
                p = norm.cdf(sim["mD"] / np.sqrt(np.maximum(sim["vD"], 1e-12)))
                truth = sim["K"] > tau * sim["N"]
                wrong = (p >= 0.5) != truth
                for t in P.TIERS:
                    m = reg == t
                    if m.any():
                        regime_rows.append({"condition": cond, "regime": t, "cells": int(m.sum()),
                                            "clipping_prevalence": float(truth[:, m].mean()),
                                            "query_only_clipping_error": float(wrong[:, m].mean()),
                                            "certified_share": float((p[:, m] >= 0.5).mean())})
    P.TIER_CUTOFFS.update(sf_cut)
    df, dr = pd.DataFrame(rows), pd.DataFrame(regime_rows)
    df.to_csv(out / "regime_transfer_policies.csv", index=False)
    dr.to_csv(out / "regime_transfer_by_regime.csv", index=False)
    (out / "regime_transfer_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("\nRome, by policy:"); print(df.round(4).to_string(index=False))
    print("\nRome, query-only clipping by regime:"); print(dr.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
