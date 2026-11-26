"""Systematic query/metadata privacy-budget frontier evaluation.

For each query budget q in a fixed total epsilon budget B, the remaining
budget B-q is re-optimized across metadata fields using the public
full-covariance allocator. The analyst model is rebuilt for each q because the
distribution of the released base output Y changes with query noise.

Reported metrics separate:
  * information gain: base posterior variance minus joint posterior variance;
  * inferential benefit: absolute error, nominal-90% coverage, and Gaussian
    negative log predictive density (NLPD; a proper scoring rule).

Laplace uses pure epsilon-DP. Gaussian uses approximate (epsilon, delta)-DP
with a fixed global delta and a public proportional delta-allocation policy.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

import dp_metadata_pipeline as P

DEFAULT_QUERY_BUDGETS = [round(x, 10) for x in np.arange(0.1, P.TOTAL_BUDGET + 1e-9, 0.1)]
GRID_SIZE = 20
SEED = P.RANDOM_SEED + 700
CALIBRATION_SEED = P.RANDOM_SEED


def gaussian_nlpd(T: float, mean: float, var: float) -> float:
    """Negative log predictive density under the analyst Gaussian posterior."""
    v = max(float(var), 1e-12)
    return float(0.5 * (np.log(2.0 * np.pi * v) + (float(T) - float(mean)) ** 2 / v))


def is_covered(T: float, mean: float, var: float, level: float = 0.90) -> bool:
    lo, hi = P.credible_interval(mean, var, level)
    return bool(lo <= T <= hi)


def zero_allocation() -> dict[str, float]:
    return {f: 0.0 for f in P.PAID_FIELDS}


def _allocation_rows(query_budget: float, metadata_budget: float, allocations: Mapping[str, Mapping[str, float]]):
    rows = []
    for tier in P.TIERS:
        rec = {
            "query_budget": float(query_budget),
            "metadata_budget": float(metadata_budget),
            "tier": tier,
        }
        rec.update({f: float(allocations[tier].get(f, 0.0)) for f in P.PAID_FIELDS})
        rows.append(rec)
    return rows


def run_sweep(
    filepath: str = P.ROME_PATH,
    sf_filepath=None,
    mechanism: str = P.MECHANISM,
    total_budget: float = P.TOTAL_BUDGET,
    query_budgets: Iterable[float] = DEFAULT_QUERY_BUDGETS,
    n_trials: int | None = None,
    out_dir: str = ".",
    save_events: bool = False,
):
    if mechanism not in {"laplace", "gaussian"}:
        raise ValueError("mechanism must be laplace or gaussian")
    if n_trials is None:
        n_trials = 3 if os.environ.get("DP_METADATA_SMOKE", "0") == "1" else 100

    query_budgets = sorted({float(q) for q in query_budgets})
    if not query_budgets:
        raise ValueError("query_budgets cannot be empty")
    for q in query_budgets:
        if not (0.0 < q <= total_budget + 1e-12):
            raise ValueError(f"query budget {q} must lie in (0,total_budget]")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    grid_data, cell_totals = P.preprocess_data(filepath, GRID_SIZE)
    sf_cells = P.public_calibration_cells(sf_filepath)

    per_cell_records: list[dict] = []
    event_records: list[dict] = []
    allocation_records: list[dict] = []

    # Pre-extract cell data and T once; this avoids repeated group filtering.
    cells = []
    for cell_idx, row in cell_totals.reset_index(drop=True).iterrows():
        cd = grid_data[(grid_data.cell_x == row.cell_x) & (grid_data.cell_y == row.cell_y)].copy()
        T = float(np.clip(cd.pings.to_numpy(float), 0.0, P.C).sum())
        cells.append((cell_idx, row.evaluation_stratum, cd, T))

    for split_idx, query_budget in enumerate(query_budgets):
        metadata_budget = max(float(total_budget) - float(query_budget), 0.0)
        # Use the same public-calibration random stream at every split.
        # This isolates the effect of the query budget and makes q=0.5 use
        # the same calibration seed as the main deployed experiment.
        cal_seed = CALIBRATION_SEED
        cal_models = P.build_public_calibration_models(
            sf_cells, mechanism, query_budget, seed=cal_seed
        )
        if metadata_budget > 1e-12:
            allocations = P.tier_allocations(
                mechanism,
                sf_cells,
                metadata_budget,
                query_budget,
                calibration_models=cal_models,
                seed=cal_seed,
            )
        else:
            allocations = {tier: zero_allocation() for tier in P.TIERS}
        allocation_records.extend(_allocation_rows(query_budget, metadata_budget, allocations))

        for cell_idx, stratum, cd, T in cells:
            trial_rows = []
            for trial in range(int(n_trials)):
                # Common random numbers for the base release across query-budget
                # points reduce Monte-Carlo noise in frontier comparisons.
                base_ss = np.random.SeedSequence([SEED, int(cell_idx), int(trial), 11])
                meta_ss = np.random.SeedSequence([SEED, int(split_idx), int(cell_idx), int(trial), 29])
                base_rng = np.random.default_rng(base_ss)
                meta_rng = np.random.default_rng(meta_ss)
                _, Y, true_noise = P.run_base_mechanism(cd, mechanism, query_budget, base_rng)
                base = P.posterior_summary(Y, {}, {}, cal_models, mechanism)

                tier = P.assign_tier_from_Y(Y)
                budgets = allocations[tier]
                if metadata_budget > 1e-12:
                    traces = P.generate_metadata(cd, T, Y, true_noise, mechanism, budgets, meta_rng)
                    joint = P.posterior_summary(Y, traces, budgets, cal_models, mechanism)
                else:
                    traces = {"tau_agg_comp": f"Sum(Clip(entity_contribution, {P.C:g}))"}
                    joint = base.copy()

                rec = {
                    "mechanism": mechanism,
                    "total_budget": float(total_budget),
                    "query_budget": float(query_budget),
                    "metadata_budget": float(metadata_budget),
                    "query_fraction": float(query_budget / total_budget),
                    "cell_idx": int(cell_idx),
                    "trial": int(trial),
                    "evaluation_stratum": stratum,
                    "T": T,
                    "tier": tier,
                    "base_var": float(base["var_base"]),
                    "joint_var": float(joint["var_post"]),
                    "information_utility": float(base["var_base"] - joint["var_post"]),
                    "base_abs_error": float(abs(base["mean_base"] - T)),
                    "joint_abs_error": float(abs(joint["mean_post"] - T)),
                    # Modeled-vs-realized comparison and bias/width diagnostics.
                    "base_sq_error": float((base["mean_base"] - T) ** 2),
                    "joint_sq_error": float((joint["mean_post"] - T) ** 2),
                    "joint_signed_error": float(joint["mean_post"] - T),
                    "joint_post_sd": float(np.sqrt(max(joint["var_post"], 0.0))),
                    "base_covered90": float(is_covered(T, base["mean_base"], base["var_base"])),
                    "joint_covered90": float(is_covered(T, joint["mean_post"], joint["var_post"])),
                    "base_nlpd": gaussian_nlpd(T, base["mean_base"], base["var_base"]),
                    "joint_nlpd": gaussian_nlpd(T, joint["mean_post"], joint["var_post"]),
                }
                rec["nlpd_improvement"] = rec["base_nlpd"] - rec["joint_nlpd"]
                rec["abs_error_improvement"] = rec["base_abs_error"] - rec["joint_abs_error"]
                rec["coverage_change"] = rec["joint_covered90"] - rec["base_covered90"]
                trial_rows.append(rec)
                if save_events:
                    event_records.append(rec)

            tdf = pd.DataFrame(trial_rows)
            base_var = float(tdf.base_var.mean())
            util = float(tdf.information_utility.mean())
            per_cell_records.append({
                "mechanism": mechanism,
                "total_budget": float(total_budget),
                "query_budget": float(query_budget),
                "metadata_budget": float(metadata_budget),
                "query_fraction": float(query_budget / total_budget),
                "cell_idx": int(cell_idx),
                "evaluation_stratum": stratum,
                "T": T,
                "base_var": base_var,
                "joint_var": float(tdf.joint_var.mean()),
                "information_utility": util,
                "ceiling_fraction": (util / base_var) if base_var > 0 else np.nan,
                "base_abs_error": float(tdf.base_abs_error.mean()),
                "joint_abs_error": float(tdf.joint_abs_error.mean()),
                "base_sq_error": float(tdf.base_sq_error.mean()),
                "joint_sq_error": float(tdf.joint_sq_error.mean()),
                "joint_abs_bias": float(abs(tdf.joint_signed_error.mean())),
                "joint_post_sd": float(tdf.joint_post_sd.mean()),
                "base_coverage90": float(tdf.base_covered90.mean()),
                "joint_coverage90": float(tdf.joint_covered90.mean()),
                "base_nlpd": float(tdf.base_nlpd.mean()),
                "joint_nlpd": float(tdf.joint_nlpd.mean()),
                "nlpd_improvement": float(tdf.nlpd_improvement.mean()),
            })

        print(
            f"[{mechanism}] query={query_budget:.3f} metadata={metadata_budget:.3f} "
            f"done ({len(cells)} cells x {n_trials} trials)"
        )

    cells_df = pd.DataFrame(per_cell_records)
    alloc_df = pd.DataFrame(allocation_records)

    def summarize_group(g: pd.DataFrame, stratum: str):
        base_var = float(g.base_var.mean())
        util = float(g.information_utility.mean())
        return {
            "evaluation_stratum": stratum,
            "cells": int(g.cell_idx.nunique()),
            "base_var": base_var,
            "joint_var": float(g.joint_var.mean()),
            "information_utility": util,
            "ceiling_fraction": util / base_var if base_var > 0 else np.nan,
            "base_abs_error": float(g.base_abs_error.mean()),
            "joint_abs_error": float(g.joint_abs_error.mean()),
            "base_sq_error": float(g.base_sq_error.mean()),
            "joint_sq_error": float(g.joint_sq_error.mean()),
            # Under a correctly specified analyst model this ratio is ~1.
            "realized_over_modeled_var": float(g.joint_sq_error.mean() / max(g.joint_var.mean(), 1e-12)),
            "joint_abs_bias": float(g.joint_abs_bias.mean()),
            "joint_post_sd": float(g.joint_post_sd.mean()),
            "base_coverage90": float(g.base_coverage90.mean()),
            "joint_coverage90": float(g.joint_coverage90.mean()),
            "base_nlpd": float(g.base_nlpd.mean()),
            "joint_nlpd": float(g.joint_nlpd.mean()),
            "nlpd_improvement": float(g.nlpd_improvement.mean()),
        }

    summary_records = []
    for (q, m), split in cells_df.groupby(["query_budget", "metadata_budget"], sort=True):
        common = {
            "mechanism": mechanism,
            "total_budget": float(total_budget),
            "query_budget": float(q),
            "metadata_budget": float(m),
            "query_fraction": float(q / total_budget),
        }
        for stratum, g in split.groupby("evaluation_stratum"):
            summary_records.append({**common, **summarize_group(g, stratum)})
        summary_records.append({**common, **summarize_group(split, "Global")})

    summary_df = pd.DataFrame(summary_records)

    cells_file = out_path / f"budget_frontier_cells_{mechanism}.csv"
    summary_file = out_path / f"budget_frontier_summary_{mechanism}.csv"
    alloc_file = out_path / f"budget_frontier_allocations_{mechanism}.csv"
    cells_df.to_csv(cells_file, index=False)
    summary_df.to_csv(summary_file, index=False)
    alloc_df.to_csv(alloc_file, index=False)
    if save_events:
        pd.DataFrame(event_records).to_csv(
            out_path / f"budget_frontier_events_{mechanism}.csv", index=False
        )

    manifest = {
        "mechanism": mechanism,
        "total_budget": total_budget,
        "query_budgets": query_budgets,
        "n_trials": int(n_trials),
        "grid_size": GRID_SIZE,
        "seed": SEED,
        "calibration_seed": CALIBRATION_SEED,
        "seed_strategy": "fixed public calibration seed across splits; common base-noise random numbers across query budgets",
        "delta_total": float(P.DELTA_TOTAL),
        "gaussian_delta_policy": "delta_i = delta_total * epsilon_i / epsilon_total",
        "note": "Laplace is pure epsilon-DP; Gaussian is analytic (epsilon,delta)-DP under basic composition.",
    }
    with open(out_path / f"budget_frontier_manifest_{mechanism}.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\nGlobal budget-frontier summary")
    print(summary_df[summary_df.evaluation_stratum == "Global"].to_string(index=False))
    return cells_df, summary_df, alloc_df


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rome", default=P.ROME_PATH)
    ap.add_argument("--sf", default=P.SF_PATH)
    ap.add_argument("--mechanism", choices=["laplace", "gaussian"], default=P.MECHANISM)
    ap.add_argument("--total-budget", type=float, default=P.TOTAL_BUDGET)
    ap.add_argument(
        "--query-budgets",
        nargs="*",
        type=float,
        default=None,
        help="Explicit query budgets. Default: 0.1,0.2,...,total budget.",
    )
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--out-dir", default="evaluation_results")
    ap.add_argument("--save-events", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    q = args.query_budgets
    if q is None:
        q = [round(x, 10) for x in np.arange(0.1, args.total_budget + 1e-9, 0.1)]
        if abs(q[-1] - args.total_budget) > 1e-9:
            q.append(float(args.total_budget))
    run_sweep(
        filepath=args.rome,
        sf_filepath=args.sf,
        mechanism=args.mechanism,
        total_budget=args.total_budget,
        query_budgets=q,
        n_trials=args.trials,
        out_dir=args.out_dir,
        save_events=args.save_events,
    )
