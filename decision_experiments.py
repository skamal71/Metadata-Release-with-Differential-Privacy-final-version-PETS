"""Decision-task experiments: what an analyst can accomplish with the released metadata.

All thresholds come from prereg.py (frozen before running). Every subcommand writes
exp_<name>_<mechanism>.csv (and, where noted, .json/.md) to $DP_RESULTS_DIR.

Subcommands
  tasks              Running example: hotspot selection (top-k overlap, regret, paired
                     differences) and contributor support N >= n (precision, recall, FPR,
                     decision loss) for every release policy at an identical total budget,
                     under the SF-calibrated model and a spatially cross-fitted Rome control.
  fields             Per-field justification: empirical distributions (incl. saturation at
                     C), signal-to-noise relative to residual variability, modeled and
                     realized value alone, after the other selected fields, and under a
                     matched total budget.
  clipping-bias      Controlled datasets with the same clipping count but different excess
                     magnitudes: what clipping count can and cannot distinguish.
  gate               Benefit gate with separate fitting / selection / validation partitions
                     (spatial blocks of SF), a frozen policy, then one evaluation on Rome.
                     Compares always-query-only, unguarded, and guarded release.
  heldout-calibration  Prediction error and interval coverage on SF blocks excluded from fitting.
  worked-example     One complete numerical walk-through of calibration, allocation scoring,
                     and posterior inference, with the numerical safeguards used.
  gate-indomain      The same gate with SF as source AND target: cross-fitted over spatial
                     blocks, each fold judged by a gate decided without it.
  situations         Per analyst situation, the framework on SF (in-domain) next to Rome
                     (transferred): analyst-facing metrics and gate outcomes.
  remap              Nonparametric Bayesian remapping (k-NN conditional distributions) vs
                     the deployed Gaussian analyst, on identical releases: held-out SF and Rome.
  transfer-decomposition  Evaluation-only attribution of the transfer harm: swap one component
                     of the SF model at a time for its Rome counterpart (metadata means, the
                     metadata-to-T link, variances, inter-field correlations, the query model).

Release-policy baselines in `tasks` (identical total budget): query-only, query-only with a
mechanism interval and no prior, a private contribution histogram, direct measurement of the
task quantity, best single field, fixed-cost, continuous, and continuous with a discounted
metadata update.

Use DP_METADATA_SMOKE=1 for a fast end-to-end check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

import dp_metadata_pipeline as P
import analysis_experiments as A
import prereg as R

OUT = Path(os.environ.get("DP_RESULTS_DIR", "evaluation_results"))
OUT.mkdir(parents=True, exist_ok=True)
MECH = P.MECHANISM
SMOKE = A.SMOKE
SEED = A.SEED
GRID = A.GRID_SIZE
GROUP = "tau_group_count"
HOTSPOT_SHARE = R.HOTSPOT_K_PRIMARY / float(GRID * GRID)   # k as a share of public grid cells


def _trials() -> int:
    return 2 if SMOKE else R.TRIALS


def _write(df: pd.DataFrame, stem: str) -> Path:
    path = OUT / f"{stem}_{MECH}.csv"
    df.to_csv(path, index=False)
    print(f"\n[{stem}] -> {path}")
    with pd.option_context("display.width", 220, "display.max_columns", 40, "display.max_rows", 80):
        print(df.to_string(index=False))
    return path


# =============================================================================
# Cells with grid coordinates and spatial blocks
# =============================================================================
def _record(idx: int, cd: pd.DataFrame, stratum: str, xy, fleet: Optional[float] = None) -> dict:
    p = cd["pings"].to_numpy(dtype=float)
    x, y = int(xy[0]), int(xy[1])
    nb = GRID // R.BLOCK
    return {"idx": int(idx), "cd": cd, "F": float(fleet) if fleet else np.nan,
            "T": float(np.clip(p, 0.0, P.C).sum()),
            "T_raw": float(p.sum()), "N": float(len(p)), "stratum": stratum,
            "x": x, "y": y, "block": int((x // R.BLOCK) * nb + (y // R.BLOCK))}


EMPTY_IDX_BASE = 100000      # ids of unoccupied cells; occupied cells keep their original ids


def _add_empty_cells(cells: List[dict], fleet) -> List[dict]:
    """The release covers every public grid cell, so the evaluation does too: unoccupied
    cells are added as empty records (T = N = K = 0). Occupied cells keep their ids, so
    their noise draws are unchanged."""
    if not R.EVAL_FULL_GRID:
        return cells
    have = {(c["x"], c["y"]) for c in cells}
    empty = pd.DataFrame({"pings": pd.Series([], dtype=float)})
    for x in range(GRID):
        for y in range(GRID):
            if (x, y) not in have:
                cells.append(_record(EMPTY_IDX_BASE + x * GRID + y, empty, "Empty", (x, y), fleet))
    return cells


def occupied_cols(sim) -> np.ndarray:
    """Columns of occupied cells (N > 0), for the secondary analysis."""
    return np.where(sim["N"][0] > 0)[0]


def rome_cells(path: str) -> List[dict]:
    """Same occupied cells and indices as analysis_experiments.rome_cells, plus coordinates,
    plus every unoccupied public grid cell (prereg.EVAL_FULL_GRID)."""
    gd, ct = P.preprocess_data(path, GRID)
    out = []
    for i, row in ct.reset_index(drop=True).iterrows():
        cd = gd[(gd.cell_x == row.cell_x) & (gd.cell_y == row.cell_y)][["pings"]].reset_index(drop=True)
        out.append(_record(i, cd, row.evaluation_stratum, (row.cell_x, row.cell_y), R.ROME_FLEET_PUBLISHED))
    return _add_empty_cells(out, R.ROME_FLEET_PUBLISHED)


def sf_cells(path: str) -> List[dict]:
    """Same cells and indices as analysis_experiments.sf_cells, plus coordinates."""
    base = A.sf_cells(path)
    coords = None
    if P.CALIBRATION_SOURCE == "gps":
        try:
            import mobility_data as M
            coords = M.sf_cell_coords(GRID, path or P.SF_PATH)
        except FileNotFoundError:
            coords = None
    if coords is None or len(coords) != len(base):
        if not SMOKE:
            raise RuntimeError("SF cell coordinates unavailable; spatial blocks need the GPS source")
        warnings.warn("smoke mode: synthetic calibration cells get pseudo coordinates")
        coords = [(i % GRID, (i // GRID) % GRID) for i in range(len(base))]
    import glob as _glob
    n_files = len(_glob.glob(os.path.join(path or P.SF_PATH, "new_*.txt")))
    if n_files == 0:
        if not SMOKE:
            raise RuntimeError("SF fleet size unavailable: no new_*.txt cab files found. The support "
                               "threshold needs the public fleet count; refusing to guess it.")
        warnings.warn("smoke mode only: SF fleet size set to 536 (the published Cabspotting fleet)")
        n_files = 536
    R.SF_FLEET = n_files                                     # public: cabs in the SF release
    cells = [_record(c["idx"], c["cd"], "SF", xy, R.SF_FLEET) for c, xy in zip(base, coords)]
    return _add_empty_cells(cells, R.SF_FLEET)


def _nreq(F, share: float):
    """Contributor threshold for a fleet of size F: ceil(share * F)."""
    return np.ceil(np.asarray(F, float) * share - 1e-9)


def set_support_thresholds(sf: Sequence[dict]) -> dict:
    """Support share = q-quantile of N / F_SF over occupied SF cells (public data only)."""
    F_sf = float(R.SF_FLEET)
    share = np.array([c["N"] for c in sf if c["N"] > 0], float) / F_sf
    q = lambda p: float(np.quantile(share, p))
    R.SUPPORT_SHARE_PRIMARY = q(R.SUPPORT_N_QUANTILE_PRIMARY)
    R.SUPPORT_SHARE_SECONDARY = tuple(q(p) for p in R.SUPPORT_N_QUANTILES_SECONDARY)
    shares = [R.SUPPORT_SHARE_PRIMARY, *R.SUPPORT_SHARE_SECONDARY]
    rec = {"share_primary": R.SUPPORT_SHARE_PRIMARY, "share_secondary": list(R.SUPPORT_SHARE_SECONDARY),
           "sf_fleet_public": F_sf, "rome_fleet_published": R.ROME_FLEET_PUBLISHED,
           "n_sf": [int(_nreq(F_sf, x)) for x in shares], "n_rome": [int(_nreq(R.ROME_FLEET_PUBLISHED, x)) for x in shares],
           "rule": f"share = quantile of N / F_SF over occupied SF cells at {R.SUPPORT_N_QUANTILE_PRIMARY} "
                   f"and {list(R.SUPPORT_N_QUANTILES_SECONDARY)}; n_city = ceil(share * F_city)",
           "sf_occupied_cells": int(share.size)}
    (OUT / f"exp_support_thresholds_{MECH}.json").write_text(json.dumps(rec, indent=2))
    return rec


def split_blocks(cells: Sequence[dict], rng: np.random.Generator, shares=R.SPLIT_SHARES):
    """Assign whole spatial blocks to partitions in the given shares (by block count).
    The last partition takes the remainder; every partition must be non-empty."""
    blocks = np.array(sorted({c["block"] for c in cells}))
    rng.shuffle(blocks)
    n = len(blocks)
    sizes = [max(1, int(round(sh * n))) for sh in shares[:-1]]
    bounds = np.cumsum([0] + sizes)
    parts = [set(blocks[bounds[i]:bounds[i + 1]]) for i in range(len(sizes))] + [set(blocks[bounds[-1]:])]
    if not all(parts):
        raise ValueError(f"{n} blocks cannot be split into {len(shares)} non-empty partitions; use a smaller block side")
    out = [[c for c in cells if c["block"] in pb] for pb in parts]
    verify_split(cells, out)
    return out


def crossfit_folds(cells: Sequence[dict], rng: np.random.Generator, k: int):
    """k disjoint folds of whole spatial blocks (equal block counts, remainder spread)."""
    blocks = np.array(sorted({c["block"] for c in cells}))
    rng.shuffle(blocks)
    fold_of = {b: i % k for i, b in enumerate(blocks)}
    out = [[c for c in cells if fold_of[c["block"]] == f] for f in range(k)]
    verify_split(cells, out)
    return out


def verify_split(cells, partitions) -> None:
    """Fail loudly unless the partitions are disjoint, share no block, and cover every cell once."""
    ids = [{c["idx"] for c in p} for p in partitions]
    blks = [{c["block"] for c in p} for p in partitions]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if ids[i] & ids[j]:
                raise AssertionError(f"partitions {i} and {j} share {len(ids[i] & ids[j])} cells")
            if blks[i] & blks[j]:
                raise AssertionError(f"partitions {i} and {j} share blocks {sorted(blks[i] & blks[j])}")
    if set().union(*ids) != {c["idx"] for c in cells} or sum(len(x) for x in ids) != len(cells):
        raise AssertionError("partitions do not cover every cell exactly once")


def grid_cells_in(cells: Sequence[dict]) -> int:
    """Public grid cells covered by the blocks these cells belong to (sets k)."""
    return len({c["block"] for c in cells}) * R.BLOCK * R.BLOCK


def k_for(n_grid_cells: int) -> int:
    return max(1, int(round(HOTSPOT_SHARE * n_grid_cells)))


# =============================================================================
# Joint posterior over (T, G) given Y and the released metadata
#   One Gaussian update gives T, the contributor count N (group count is the
#   unclipped N), and any linear combination such as K - tau*N. `discount` w in
#   (0, 1] inflates the metadata noise variance by 1/w in post-processing only.
# =============================================================================
K_FIELD = "tau_count"


def posterior_all(Y: float, traces, budgets, models, mechanism: str, discount: float = 1.0):
    """Posterior mean vector and covariance of H = (T, G_1..G_n) | Y, K_S."""
    mdl = P.model_for_Y(models, Y)
    mu_T, mu_G, V, c, W = mdl.moments(Y)
    mu = np.concatenate([[mu_T], mu_G])
    S = np.asarray(mdl.covariance, dtype=float)
    idx, k_obs, d = [], [], []
    for i, f in enumerate(mdl.fields):
        b = float(budgets.get(f, 0.0))
        if f in traces and b > P.ALLOCATION_EPS:
            idx.append(i); k_obs.append(float(traces[f]))
            d.append(P.field_noise_variance(P.SENSITIVITY[f], b, mechanism) / discount)
    if not idx:
        return mu, S, list(mdl.fields)
    ia = np.asarray(idx) + 1                                    # rows of G inside H
    Amat = P._nearest_psd(S[np.ix_(ia, ia)]) + np.diag(d)
    cross = S[:, ia]
    innov = np.asarray(k_obs) - mu[ia]
    try:
        gain = np.linalg.solve(Amat, cross.T).T
    except np.linalg.LinAlgError:
        gain = cross @ np.linalg.pinv(Amat, hermitian=True)
    mean = mu + gain @ innov
    cov = S - gain @ cross.T
    cov = 0.5 * (cov + cov.T)
    return mean, cov, list(mdl.fields)


def _lin(mean, cov, w):
    w = np.asarray(w, float)
    return float(w @ mean), max(float(w @ cov @ w), 1e-12)


# =============================================================================
# Policies and simulation (common random numbers, same seeds as analysis_experiments)
# =============================================================================
def candidate_allocations(models, names=R.GATE_CANDIDATES, discounts=(1.0,)) -> Dict[str, tuple]:
    """name -> (allocation by regime, discount). Discounts other than 1 apply to the
    continuous allocation only (the source-selected adjustment of item 11)."""
    out = {}
    for name in names:
        if name == "continuous":
            al = A.allocations_from(models, MECH, R.METADATA_BUDGET, R.QUERY_BUDGET, "full_covariance")
            out[name] = (al, 1.0)
            for w in discounts:
                if w != 1.0:
                    out[f"continuous (discount {w:g})"] = (al, float(w))
        elif name == "knapsack":
            out[name] = (A.allocations_from(models, MECH, R.METADATA_BUDGET, R.QUERY_BUDGET, "knapsack"), 1.0)
        elif name.startswith("single:"):
            f = name.split(":", 1)[1]
            out[name] = ({t: {g: (R.METADATA_BUDGET if g == f else 0.0) for g in P.PAID_FIELDS} for t in P.TIERS}, 1.0)
        else:
            raise ValueError(name)
    return out


def _hist(cd: pd.DataFrame) -> np.ndarray:
    """Counts of contributions equal to 1..C and above C (C+1 bins)."""
    p = cd["pings"].to_numpy(dtype=float)
    C = int(P.C)
    h = np.zeros(C + 1)
    if p.size:
        np.add.at(h, (np.minimum(p, C + 1) - 1).astype(int), 1)
    return h


HIST_WEIGHTS = None


def _hist_weights():
    C = int(P.C)
    return np.minimum(np.arange(1, C + 2), C).astype(float)


def simulate(cells: Sequence[dict], models, query_budget: float, alloc: Optional[dict],
             n_trials: int, seed: int = SEED, kind: str = "analyst", discount: float = 1.0) -> Dict[str, np.ndarray]:
    """Arrays of shape (trials, cells): truths and posterior moments of T, N and D = K - tau*N.

    kind
      analyst          query at `query_budget` (+ metadata `alloc`) through the analyst model
      mech_interval    query only; T estimated by the raw release with its mechanism interval
                       (no prior); N and D from the analyst model given the query
      direct_support   the whole budget measures N directly (no query, no prior)
      direct_clipping  the whole budget measures K - tau*N directly (no query, no prior)
      histogram        query at `query_budget` + a private contribution histogram at the
                       metadata budget; T, N, D derived from it without the analyst model
    """
    tau = R.CLIPPING_TAU
    nc = len(cells)
    keys = ("T", "N", "K", "mT", "vT", "mN", "vN", "mD", "vD", "mK", "vK", "cKN", "F")
    out = {k: np.full((n_trials, nc), np.nan) for k in keys}
    for j, c in enumerate(cells):
        out["F"][:, j] = c.get("F", np.nan)
    jN = 1 + list(P.PAID_FIELDS).index(GROUP)
    jK = 1 + list(P.PAID_FIELDS).index(K_FIELD)
    wN = np.zeros(1 + len(P.PAID_FIELDS)); wN[jN] = 1.0
    wD = np.zeros(1 + len(P.PAID_FIELDS)); wD[jK] = 1.0; wD[jN] = -tau
    wts = _hist_weights()
    for j, c in enumerate(cells):
        _, g = P.extract_calibration_signals(c["cd"])
        K = float(g[K_FIELD])
        h = _hist(c["cd"]) if kind == "histogram" else None
        for t in range(n_trials):
            base_rng = np.random.default_rng(np.random.SeedSequence([seed, c["idx"], t, 1]))
            meta_rng = np.random.default_rng(np.random.SeedSequence([seed, c["idx"], t, 2]))
            out["T"][t, j], out["N"][t, j], out["K"][t, j] = c["T"], c["N"], K
            if kind == "direct_support":
                s2 = P.field_noise_variance(1.0, R.TOTAL_BUDGET, MECH)
                out["mN"][t, j] = c["N"] + P.draw_noise(1.0, R.TOTAL_BUDGET, MECH, rng=meta_rng)
                out["vN"][t, j] = s2
                continue
            if kind == "direct_clipping":
                sens = max(tau, 1.0 - tau)
                out["mD"][t, j] = K - tau * c["N"] + P.draw_noise(sens, R.TOTAL_BUDGET, MECH, rng=meta_rng)
                out["vD"][t, j] = P.field_noise_variance(sens, R.TOTAL_BUDGET, MECH)
                continue
            _, Y, nu = P.run_base_mechanism(c["cd"], MECH, query_budget, base_rng)
            if kind == "histogram":
                sh2 = P.field_noise_variance(1.0, R.METADATA_BUDGET, MECH)
                hn = h + np.array([P.draw_noise(1.0, R.METADATA_BUDGET, MECH, rng=meta_rng) for _ in h])
                vq = P.query_noise_variance(MECH, query_budget)
                vh = sh2 * float(wts @ wts)
                out["mT"][t, j] = (Y / vq + float(wts @ hn) / vh) / (1 / vq + 1 / vh)
                out["vT"][t, j] = 1.0 / (1 / vq + 1 / vh)
                out["mN"][t, j], out["vN"][t, j] = float(hn.sum()), sh2 * len(h)
                out["mD"][t, j] = float(hn[-1] - tau * hn.sum())
                out["vD"][t, j] = sh2 * ((1 - tau) ** 2 + tau ** 2 * (len(h) - 1))
                out["mK"][t, j], out["vK"][t, j], out["cKN"][t, j] = float(hn[-1]), sh2, sh2
                continue
            budgets = dict(alloc[P.assign_tier_from_Y(Y)]) if alloc else {}
            budgets = {f: b for f, b in budgets.items() if b > P.ALLOCATION_EPS}
            traces = P.generate_metadata(c["cd"], c["T"], Y, nu, MECH, budgets, meta_rng) if budgets else {}
            mean, cov, _ = posterior_all(Y, traces, budgets, models, MECH, discount)
            out["mT"][t, j] = float(mean[0])
            out["vT"][t, j] = min(max(float(cov[0, 0]), 1e-12), float(P.model_for_Y(models, Y).covariance[0, 0]))
            out["mN"][t, j], out["vN"][t, j] = _lin(mean, cov, wN)
            out["mD"][t, j], out["vD"][t, j] = _lin(mean, cov, wD)
            out["mK"][t, j], out["vK"][t, j], out["cKN"][t, j] = float(mean[jK]), float(cov[jK, jK]), float(cov[jK, jN])
            if kind == "mech_interval":
                out["mT"][t, j] = Y
                out["vT"][t, j] = P.query_noise_variance(MECH, query_budget)
    return out


def concat_sims(parts: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts], axis=1) for k in parts[0]}


# =============================================================================
# Task losses (vectorized over trials; `cols` lets the block bootstrap resample cells)
# =============================================================================
def _binary(prob, truth, cost_fp, cost_fn, nc):
    cert = prob >= cost_fp / (cost_fp + cost_fn)   # Bayes rule for these costs
    tp = (cert & truth).sum(axis=1); fp = (cert & ~truth).sum(axis=1)
    fn = (~cert & truth).sum(axis=1); tn = (~cert & ~truth).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        recall = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        fpr = np.where(fp + tn > 0, fp / (fp + tn), np.nan)
    return precision, recall, fpr, (cost_fp * fp + cost_fn * fn) / nc


def per_trial_metrics(sim: Dict[str, np.ndarray], k: int, share: float, prob: float,
                      cols: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """`share` is the support requirement as a share of each cell's city fleet;
    `prob` is the support certification level; costs come from prereg.py."""
    g = (lambda a: a) if cols is None else (lambda a: a[:, cols])
    T, N, K, mT, vT, mN, vN, mD, vD = (g(sim[x]) for x in ("T", "N", "K", "mT", "vT", "mN", "vN", "mD", "vD"))
    n_req = _nreq(g(sim["F"]), share)
    trials, nc = T.shape
    k = min(k, nc)
    nan = np.full(trials, np.nan)
    out = {}
    if np.isfinite(mT).all():
        out["mae"] = np.abs(mT - T).mean(axis=1)
        out["coverage90"] = (np.abs(mT - T) <= A.Z90 * np.sqrt(vT)).mean(axis=1)
        true_top = np.argsort(-T, axis=1, kind="stable")[:, :k]
        sel = np.argsort(-mT, axis=1, kind="stable")[:, :k]
        best = np.take_along_axis(T, true_top, axis=1).sum(axis=1)
        got = np.take_along_axis(T, sel, axis=1).sum(axis=1)
        out["topk_regret"] = (best - got) / np.maximum(best, 1e-12)
        out["topk_overlap"] = np.array([len(set(true_top[i]) & set(sel[i])) / k for i in range(trials)])
    else:
        out["mae"] = out["coverage90"] = out["topk_regret"] = out["topk_overlap"] = nan
    if np.isfinite(mN).all():
        p_ok = 1.0 - norm.cdf((n_req - 0.5 - mN) / np.sqrt(np.maximum(vN, 1e-12)))
        cost_fp, cost_fn = R.SUPPORT_COST_FP, R.SUPPORT_COST_FN
        if prob != R.SUPPORT_CERTIFY_PROB:          # explicit certification level overrides the cost rule
            cost_fp, cost_fn = prob, 1.0 - prob
        pr, rc, fpr, loss = _binary(p_ok, N >= n_req, cost_fp, cost_fn, nc)
        if prob != R.SUPPORT_CERTIFY_PROB:          # but the loss is always scored with the prereg costs
            cert = p_ok >= prob; truth = N >= n_req
            loss = (R.SUPPORT_COST_FP * (cert & ~truth).sum(axis=1) + R.SUPPORT_COST_FN * (~cert & truth).sum(axis=1)) / nc
        out.update(support_precision=pr, support_recall=rc, support_fpr=fpr, support_loss=loss)
    else:
        out.update(support_precision=nan, support_recall=nan, support_fpr=nan, support_loss=nan)
    if np.isfinite(mD).all():
        p_clip = norm.cdf(mD / np.sqrt(np.maximum(vD, 1e-12)))
        pr, rc, fpr, loss = _binary(p_clip, K > R.CLIPPING_TAU * N, R.CLIPPING_COST_FP, R.CLIPPING_COST_FN, nc)
        out.update(clipping_precision=pr, clipping_recall=rc, clipping_fpr=fpr, clipping_loss=loss)
    else:
        out.update(clipping_precision=nan, clipping_recall=nan, clipping_fpr=nan, clipping_loss=nan)
    return out


def clipping_metrics(sim, tau: float, cost_ratio: float = 1.0):
    """Clipping incidence K > tau*N for any tau (ablation); cost_ratio = c_FP / c_FN."""
    T, N, K = sim["T"], sim["N"], sim["K"]
    if tau == R.CLIPPING_TAU and np.isfinite(sim["mD"]).all():
        mD, vD = sim["mD"], sim["vD"]
    elif np.isfinite(sim["mK"]).all() and np.isfinite(sim["mN"]).all():
        mD = sim["mK"] - tau * sim["mN"]
        vD = sim["vK"] + tau ** 2 * sim["vN"] - 2 * tau * sim["cKN"]
    else:
        return None
    p = norm.cdf(mD / np.sqrt(np.maximum(vD, 1e-12)))
    return _binary(p, K > tau * N, cost_ratio, 1.0, T.shape[1])


def support_metrics(sim, share: float, cost_ratio: float = 1.0):
    """Support N >= n with the Bayes cutoff c_FP / (c_FP + c_FN) for cost_ratio = c_FP / c_FN."""
    if not np.isfinite(sim["mN"]).all():
        return None
    n_req = _nreq(sim["F"], share)
    p = 1.0 - norm.cdf((n_req - 0.5 - sim["mN"]) / np.sqrt(np.maximum(sim["vN"], 1e-12)))
    return _binary(p, sim["N"] >= n_req, cost_ratio, 1.0, sim["T"].shape[1])


TASK_LOSS = {"estimation": "mae", "hotspot": "topk_regret", "support": "support_loss", "clipping": "clipping_loss"}


def task_loss(sim, task: str, k: int, cols=None) -> float:
    m = per_trial_metrics(sim, k, R.SUPPORT_SHARE_PRIMARY, R.SUPPORT_CERTIFY_PROB, cols)
    return float(np.nanmean(m[TASK_LOSS[task]]))


def _ci(x: np.ndarray, rng, B: int = 2000, level: float = 0.95):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan
    if x.size == 1:
        return float(x[0]), float(x[0]), float(x[0])
    bs = rng.choice(x, size=(B, x.size), replace=True).mean(axis=1)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(bs, a)), float(np.quantile(bs, 1 - a))


def block_bootstrap_losses(sim_q, sim_m, cells, task: str, k: int, rng, B: int):
    """Point losses and B block-bootstrap replicates of (loss_q, loss_m), whole blocks resampled."""
    blocks = np.array([c["block"] for c in cells])
    ub = np.unique(blocks)
    members = {b: np.where(blocks == b)[0] for b in ub}
    lq, lm = task_loss(sim_q, task, k), task_loss(sim_m, task, k)
    rq, rm = np.empty(B), np.empty(B)
    for i in range(B):
        cols = np.concatenate([members[b] for b in rng.choice(ub, size=len(ub), replace=True)])
        rq[i], rm[i] = task_loss(sim_q, task, k, cols), task_loss(sim_m, task, k, cols)
    return lq, lm, rq, rm


def gain_at_floor(lq, lm, floor):
    """Relative gain (loss_q - loss_m) / max(loss_q, floor); works on scalars or arrays."""
    return (np.asarray(lq) - np.asarray(lm)) / np.maximum(np.asarray(lq), floor)


def block_bootstrap_gain(sim_q, sim_m, cells, task: str, k: int, rng, B: int):
    """Relative gain with whole blocks resampled; returns point, replicates."""
    lq, lm, rq, rm = block_bootstrap_losses(sim_q, sim_m, cells, task, k, rng, B)
    floor = R.GATE_LOSS_FLOOR[task]
    return float(gain_at_floor(lq, lm, floor)), gain_at_floor(rq, rm, floor)


# =============================================================================
# 1. Running example: decision tasks under every policy (item 1)
# =============================================================================
def _policies(models_q, models_B):
    """name -> (models, query budget, allocation, kind, discount). Identical total budget."""
    cands = candidate_allocations(models_q, discounts=R.METADATA_DISCOUNTS)
    pol = {"query-only (full budget)": (models_B, R.TOTAL_BUDGET, None, "analyst", 1.0),
           "query-only, mechanism interval (no prior)": (models_B, R.TOTAL_BUDGET, None, "mech_interval", 1.0),
           "base (query 0.5, rest unused)": (models_q, R.QUERY_BUDGET, None, "analyst", 1.0),
           "query 0.5 + private histogram": (models_q, R.QUERY_BUDGET, None, "histogram", 1.0),
           "direct support measurement (N, full budget)": (models_q, R.TOTAL_BUDGET, None, "direct_support", 1.0),
           "direct clipping measurement (K - tau N, full budget)": (models_q, R.TOTAL_BUDGET, None, "direct_clipping", 1.0)}
    for name, (al, w) in cands.items():
        pol[f"query 0.5 + {name}"] = (models_q, R.QUERY_BUDGET, al, "analyst", w)
    return pol


def _run(cells, spec, nt, seed=SEED):
    mdl, q, al, kind, w = spec
    return simulate(cells, mdl, q, al, nt, seed, kind=kind, discount=w)


def cmd_tasks(a):
    rng = np.random.default_rng(SEED + 1)
    rome = rome_cells(a.rome)
    sf = sf_cells(a.sf)
    set_support_thresholds(sf)
    nt = _trials()
    sims: Dict[tuple, dict] = {}
    # SF -> Rome
    mq, mB = A.build_models(sf, MECH, R.QUERY_BUDGET, P.RANDOM_SEED), A.build_models(sf, MECH, R.TOTAL_BUDGET, P.RANDOM_SEED)
    for name, spec in _policies(mq, mB).items():
        sims[("SF->Rome", name)] = _run(rome, spec, nt)
    # In-domain control: spatially blocked cross-fit on Rome (evaluation-only)
    blocks = sorted({c["block"] for c in rome})
    perm = np.random.default_rng(SEED).permutation(blocks)
    fold_of = {b: i % R.CROSSFIT_FOLDS for i, b in enumerate(perm)}
    folds = 2 if SMOKE else R.CROSSFIT_FOLDS
    order = []
    parts: Dict[str, list] = {}
    for f in range(folds):
        test = [c for c in rome if fold_of[c["block"]] % folds == f]
        train = [c for c in rome if fold_of[c["block"]] % folds != f]
        if not test or len(train) < 10:
            continue
        order += [c["idx"] for c in test]
        fq = A.build_models(train, MECH, R.QUERY_BUDGET, P.RANDOM_SEED + 100 + f)
        fB = A.build_models(train, MECH, R.TOTAL_BUDGET, P.RANDOM_SEED + 100 + f)
        for name, spec in _policies(fq, fB).items():
            parts.setdefault(name, []).append(_run(test, spec, nt))
    # align the cross-fit columns to the SF->Rome column order (paired by cell)
    pos = {idx: i for i, idx in enumerate(order)}
    perm_cols = np.array([pos[c["idx"]] for c in rome if c["idx"] in pos])
    for name, ps in parts.items():
        s = concat_sims(ps)
        sims[("Rome->Rome (spatial cross-fit)", name)] = {k: v[:, perm_cols] for k, v in s.items()}

    k_full = k_for(GRID * GRID)
    recs, diffs = [], []
    settings = [(k_full, R.SUPPORT_SHARE_PRIMARY, R.SUPPORT_CERTIFY_PROB, "primary")]
    settings += [(kk, R.SUPPORT_SHARE_PRIMARY, R.SUPPORT_CERTIFY_PROB, f"k={kk}") for kk in R.HOTSPOT_K_SECONDARY]
    settings += [(k_full, nn, R.SUPPORT_CERTIFY_PROB, f"support_share={nn:.3f}") for nn in R.SUPPORT_SHARE_SECONDARY]
    for (cal, name), sim in sims.items():
        ref = sims[(cal, "query-only (full budget)")]
        runs = [(k, n_req, prob, tag, CELL_SETS[0], None) for k, n_req, prob, tag in settings]
        runs.append((k_full, R.SUPPORT_SHARE_PRIMARY, R.SUPPORT_CERTIFY_PROB, "primary", CELL_SETS[1], occupied_cols(sim)))
        for k, n_req, prob, tag, cs, cols in runs:
            m = per_trial_metrics(sim, k, n_req, prob, cols)
            mr = per_trial_metrics(ref, k, n_req, prob, cols)
            row = {"calibration": cal, "policy": name, "setting": tag, "cells": cs, "k": k,
                   "support_share": n_req, "certify_prob": prob}
            for key, v in m.items():
                mean, lo, hi = _ci(v, rng)
                row[key], row[key + "_lo"], row[key + "_hi"] = mean, lo, hi
            recs.append(row)
            for key in ("mae", "topk_regret", "topk_overlap", "support_loss", "clipping_loss"):
                mean, lo, hi = _ci(m[key] - mr[key], rng)       # paired by trial (common noise seeds)
                diffs.append({"calibration": cal, "policy": name, "setting": tag, "cells": cs, "metric": key,
                              "minus_query_only": mean, "lo": lo, "hi": hi})
    _write(pd.DataFrame(recs), "exp_tasks")
    _write(pd.DataFrame(diffs), "exp_tasks_paired_differences")
    # Ablations on the same simulations: decision-cost ratio and clipping threshold.
    abl = []
    for (cal, name), sim in sims.items():
        for ratio in R.ABLATION_COST_RATIOS:
            for task, fn in (("support", lambda: support_metrics(sim, R.SUPPORT_SHARE_PRIMARY, ratio)),
                             ("clipping", lambda: clipping_metrics(sim, R.CLIPPING_TAU, ratio))):
                res = fn()
                if res is not None:
                    pr, rc, fpr, loss = res
                    abl.append({"calibration": cal, "policy": name, "ablation": "cost_ratio_FP_to_FN",
                                "value": ratio, "task": task, "cutoff": ratio / (1 + ratio),
                                "precision": np.nanmean(pr), "recall": np.nanmean(rc), "fpr": np.nanmean(fpr),
                                "loss": float(np.mean(loss))})
        for tau in R.ABLATION_TAU:
            res = clipping_metrics(sim, tau, 1.0)
            if res is not None:
                pr, rc, fpr, loss = res
                abl.append({"calibration": cal, "policy": name, "ablation": "clipping_tau", "value": tau,
                            "task": "clipping", "cutoff": 0.5, "precision": np.nanmean(pr),
                            "recall": np.nanmean(rc), "fpr": np.nanmean(fpr), "loss": float(np.mean(loss))})
    _write(pd.DataFrame(abl), "exp_tasks_ablation")


# =============================================================================
# 2. Field-level justification (item 2)
# =============================================================================
def _sat_stats(cells, city):
    recs = []
    for f in P.PAID_FIELDS:
        vals, at_cap, n_cells = [], 0, 0
        for c in cells:
            _, g = P.extract_calibration_signals(c["cd"])
            v = g[f]; vals.append(v); n_cells += 1
            p = c["cd"]["pings"].to_numpy(float)
            cap = {"tau_sens": P.C - 1.0, "tau_row_contrib": P.C,
                   "tau_count": float(len(p)), "tau_group_count": np.nan}[f]
            if np.isfinite(cap) and len(p) > 0 and v >= cap - 1e-9:
                at_cap += 1
        v = np.asarray(vals)
        recs.append({"city": city, "field": f, "mean": v.mean(), "p10": np.percentile(v, 10),
                     "median": np.median(v), "p90": np.percentile(v, 90), "share_zero": (v == 0).mean(),
                     "share_at_cap": at_cap / max(n_cells, 1) if f != GROUP else np.nan,
                     "cap_definition": {"tau_sens": "range = C-1 (largest possible with contributions >= 1)",
                                        "tau_row_contrib": "max clipped contribution = C",
                                        "tau_count": "every contributor clipped",
                                        "tau_group_count": "no cap (unclipped count)"}[f]})
    return recs


def _opt_subset(mdl, subset, budget):
    V, c, W = float(mdl.covariance[0, 0]), mdl.covariance[1:, 0], mdl.covariance[1:, 1:]
    caps = np.array([budget if f in subset else 0.0 for f in P.PAID_FIELDS])
    if not subset:
        return np.zeros(len(P.PAID_FIELDS)), 0.0
    b = P.optimize_allocation_full_covariance(c, W, A.DELTAS, V, budget, MECH, caps)
    return b, float(P.full_covariance_utility(b, c, W, A.DELTAS, MECH, V))


def cmd_fields(a):
    rng = np.random.default_rng(SEED + 2)
    rome, sf = rome_cells(a.rome), sf_cells(a.sf)
    set_support_thresholds(sf)
    _write(pd.DataFrame(_sat_stats(sf, "SF") + _sat_stats(rome, "Rome")), "exp_fields_distribution")

    mq = A.build_models(sf, MECH, R.QUERY_BUDGET, P.RANDOM_SEED)
    mB = A.build_models(sf, MECH, R.TOTAL_BUDGET, P.RANDOM_SEED)
    cont = A.allocations_from(mq, MECH, R.METADATA_BUDGET, R.QUERY_BUDGET, "full_covariance")
    modeled = []
    for tier in P.TIERS:
        mdl = mq["tiers"][tier]
        V, c, W = float(mdl.covariance[0, 0]), mdl.covariance[1:, 0], mdl.covariance[1:, 1:]
        selected = {f for f, b in cont[tier].items() if b > P.ALLOCATION_EPS}
        _, u_sel = _opt_subset(mdl, selected, R.METADATA_BUDGET)
        _, u_all = _opt_subset(mdl, set(P.PAID_FIELDS), R.METADATA_BUDGET)
        for i, f in enumerate(P.PAID_FIELDS):
            s2 = P.field_noise_variance(P.SENSITIVITY[f], R.METADATA_BUDGET, MECH)
            beta = c[i] / V; r = W[i, i] - c[i] ** 2 / V
            _, u_alone = _opt_subset(mdl, {f}, R.METADATA_BUDGET)
            if f in selected:
                _, u_without = _opt_subset(mdl, selected - {f}, R.METADATA_BUDGET)
                marginal = u_sel - u_without
            else:
                _, u_with = _opt_subset(mdl, selected | {f}, R.METADATA_BUDGET)
                marginal = u_with - u_sel
            _, u_loo = _opt_subset(mdl, set(P.PAID_FIELDS) - {f}, R.METADATA_BUDGET)
            modeled.append({
                "tier": tier, "field": f, "in_selected_set": f in selected,
                # unit-free signal-to-noise: share of Var(T|Y) explained by the noisy field alone
                "explained_share_noisy": c[i] ** 2 / (V * (W[i, i] + s2)),
                "explained_share_noiseless": c[i] ** 2 / (V * W[i, i]) if W[i, i] > 0 else np.nan,
                "noise_over_residual": s2 / max(r, 1e-12),
                "signal_var_over_noise": beta ** 2 * V / s2,
                "U_alone": u_alone, "U_alone_share_of_V": u_alone / V,
                "U_marginal_given_selected": marginal,
                "U_leave_one_out_loss": u_all - u_loo,
                "selected_set": "+".join(sorted(x.replace("tau_", "") for x in selected)),
            })
    _write(pd.DataFrame(modeled), "exp_fields_modeled")

    nt = _trials()
    k = k_for(GRID * GRID)
    sim_q = simulate(rome, mB, R.TOTAL_BUDGET, None, nt)
    sim_b = simulate(rome, mq, R.QUERY_BUDGET, None, nt)
    sim_sel = simulate(rome, mq, R.QUERY_BUDGET, cont, nt)
    realized = []
    def _row(f, variant, sim):
        m = per_trial_metrics(sim, k, R.SUPPORT_SHARE_PRIMARY, R.SUPPORT_CERTIFY_PROB)
        mb = per_trial_metrics(sim_b, k, R.SUPPORT_SHARE_PRIMARY, R.SUPPORT_CERTIFY_PROB)
        mqo = per_trial_metrics(sim_q, k, R.SUPPORT_SHARE_PRIMARY, R.SUPPORT_CERTIFY_PROB)
        row = {"field": f, "variant": variant}
        for key in ("mae", "coverage90", "topk_regret", "support_loss"):
            row[key] = float(np.nanmean(m[key]))
            row[key + "_minus_base_0.5"] = _ci(m[key] - mb[key], rng)[0]
            row[key + "_minus_query_only"] = _ci(m[key] - mqo[key], rng)[0]
        realized.append(row)
    for f in P.PAID_FIELDS:
        alone = {t: {g: (R.METADATA_BUDGET if g == f else 0.0) for g in P.PAID_FIELDS} for t in P.TIERS}
        _row(f, "alone at 1.0 (total 1.5, matched to query-only)", simulate(rome, mq, R.QUERY_BUDGET, alone, nt))
        added = {}
        for t in P.TIERS:
            sel = {g for g, b in cont[t].items() if b > P.ALLOCATION_EPS}
            subset = sel - {f} if f in sel else sel | {f}
            b, _ = _opt_subset(mq["tiers"][t], subset, R.METADATA_BUDGET)
            added[t] = {g: float(b[i]) for i, g in enumerate(P.PAID_FIELDS)}
        tag = "selected set without it" if any(cont[t][f] > P.ALLOCATION_EPS for t in P.TIERS) else "selected set plus it"
        _row(f, tag, simulate(rome, mq, R.QUERY_BUDGET, added, nt))
    _row("(selected set)", "continuous allocation as deployed", sim_sel)
    _write(pd.DataFrame(realized), "exp_fields_realized")


# =============================================================================
# 3. Clipping count versus clipping bias (item 3)
# =============================================================================
def _noise_vec(sensitivity: float, eps: float, rng, size: int) -> np.ndarray:
    p = P.noise_param(sensitivity, eps, MECH)
    return rng.laplace(0.0, p, size) if MECH == "laplace" else rng.normal(0.0, p, size)


def cmd_clipping_bias(a):
    """Cells with identical clipped data but different excess above C.

    Clipping happens before any mechanism sees the data, so two cells with the same
    clipped contributions produce identically distributed releases for EVERY field and
    the query. No estimator built on the release can tell them apart.
    """
    n_contrib, eps = 40, R.METADATA_BUDGET
    base_unclipped = [1 + (i % int(P.C - 1)) for i in range(n_contrib)]      # values in [1, C-1]
    recs, nt = [], 200 if not SMOKE else 20
    for m in (0, 4, 12):
        for raw_clipped in (P.C + 1, P.C + 10, P.C + 100, 600.0):
            p = np.array(base_unclipped[: n_contrib - m] + [raw_clipped] * m, dtype=float)
            cd = pd.DataFrame({"pings": p})
            T, g = P.extract_calibration_signals(cd)
            lost = float(np.maximum(p - P.C, 0).sum())
            draws = []
            for t in range(nt):
                rng = np.random.default_rng(np.random.SeedSequence([SEED, m, t]))  # same seed for every excess
                _, Y, nu = P.run_base_mechanism(cd, MECH, R.QUERY_BUDGET, rng)
                tr = P.generate_metadata(cd, T, Y, nu, MECH, {f: eps / 4 for f in P.PAID_FIELDS}, rng)
                draws.append([Y] + [tr[f] for f in P.PAID_FIELDS])
            draws = np.asarray(draws)
            recs.append({"clipped_contributors_m": m, "raw_value_of_clipped": raw_clipped,
                         "excess_per_clipped": raw_clipped - P.C, "T_clipped": T,
                         "T_unclipped": float(p.sum()), "lost_mass": lost,
                         "clipping_count_true": g["tau_count"],
                         "release_fingerprint": float(np.round(draws.sum(), 6))})
    df = pd.DataFrame(recs)
    # identical releases across excess for the same m (same seeds, same clipped data)
    df["release_identical_within_m"] = df.groupby("clipped_contributors_m").release_fingerprint.transform(lambda s: s.nunique() == 1)
    # best possible lost-mass estimate from the release: one value per m; minimax error = half the range
    df["best_lost_mass_estimate_from_release"] = df.groupby("clipped_contributors_m").lost_mass.transform(lambda s: (s.min() + s.max()) / 2)
    df["error_of_that_estimate"] = (df.lost_mass - df.best_lost_mass_estimate_from_release).abs()
    _write(df.drop(columns="release_fingerprint"), "exp_clipping_bias")

    # What clipping count CAN distinguish: different numbers of clipped contributors.
    s2 = P.field_noise_variance(P.SENSITIVITY["tau_count"], eps, MECH)
    sd = float(np.sqrt(s2)); rows = []
    rng = np.random.default_rng(SEED + 3)
    for m0, m1 in ((0, 4), (4, 12), (0, 12)):
        thr = (m0 + m1) / 2.0
        z0 = m0 + _noise_vec(P.SENSITIVITY["tau_count"], eps, rng, 20000)
        z1 = m1 + _noise_vec(P.SENSITIVITY["tau_count"], eps, rng, 20000)
        acc = 0.5 * ((z0 < thr).mean() + (z1 >= thr).mean())
        rows.append({"distinguish_m": f"{m0} vs {m1}", "budget": eps, "noise_sd": sd,
                     "classification_accuracy": acc})
    _write(pd.DataFrame(rows), "exp_clipping_count_distinguishability")


# =============================================================================
# 5 + 7. Benefit gate with separate fitting / selection / validation (items 5, 7)
# =============================================================================
def gate_decide(sf_fit, sf_sel, sf_val, rep_seed: int, tasks=("estimation", "hotspot", "support", "clipping")):
    """Uses PUBLIC SF data only. Returns the frozen policy (no target data enters)."""
    nt = _trials()
    mq = A.build_models(sf_fit, MECH, R.QUERY_BUDGET, rep_seed)
    mB = A.build_models(sf_fit, MECH, R.TOTAL_BUDGET, rep_seed)
    cands = candidate_allocations(mq, discounts=R.METADATA_DISCOUNTS)
    k_sel, k_val = k_for(grid_cells_in(sf_sel)), k_for(grid_cells_in(sf_val))
    sel_q = simulate(sf_sel, mB, R.TOTAL_BUDGET, None, nt, SEED + rep_seed)
    sel_m = {n: simulate(sf_sel, mq, R.QUERY_BUDGET, al, nt, SEED + rep_seed, discount=w) for n, (al, w) in cands.items()}
    val_q = simulate(sf_val, mB, R.TOTAL_BUDGET, None, nt, SEED + rep_seed + 1)
    rng = np.random.default_rng(rep_seed)
    B = 50 if SMOKE else R.GATE_BOOTSTRAP
    policy = {"models": (mq, mB), "tasks": {}}
    val_q2_cache = {}
    for task in tasks:
        losses = {n: task_loss(s, task, k_sel) for n, s in sel_m.items()}
        chosen = min(losses, key=losses.get)                       # selection partition only
        al, w = cands[chosen]
        val_m = simulate(sf_val, mq, R.QUERY_BUDGET, al, nt, SEED + rep_seed + 1, discount=w)
        lq, lm, rq, rm = block_bootstrap_losses(val_q, val_m, sf_val, task, k_val, rng, B)
        floor = R.GATE_LOSS_FLOOR[task]
        point, reps = float(gain_at_floor(lq, lm, floor)), gain_at_floor(rq, rm, floor)
        alpha_task = (1 - R.GATE_CONFIDENCE) / len(tasks)          # Bonferroni over the tasks
        lcb = float(np.quantile(reps, alpha_task))
        # Loss-floor ablation: the same bootstrap draws, other floors (not for estimation,
        # whose floor is only a guard against division by zero)
        by_floor = {}
        if task != "estimation":
            for f_ in R.ABLATION_LOSS_FLOOR:
                l_ = float(np.quantile(gain_at_floor(rq, rm, f_), alpha_task))
                by_floor[str(f_)] = {"lcb": l_, "accept": bool(l_ > R.GATE_ETA[task])}
        # Monte Carlo stability: an independent noise replicate with more trials and draws
        f2 = R.MC_STABILITY_FACTOR
        if "q" not in val_q2_cache:                                # simulated once per decision set
            val_q2_cache["q"] = simulate(sf_val, mB, R.TOTAL_BUDGET, None, nt * f2, SEED + rep_seed + 7)
        val_q2 = val_q2_cache["q"]
        val_m2 = simulate(sf_val, mq, R.QUERY_BUDGET, al, nt * f2, SEED + rep_seed + 7, discount=w)
        lq2, lm2, rq2, rm2 = block_bootstrap_losses(val_q2, val_m2, sf_val, task, k_val,
                                                    np.random.default_rng(rep_seed + 7), B * f2)
        lcb2 = float(np.quantile(gain_at_floor(rq2, rm2, floor), alpha_task))
        policy["tasks"][task] = {"chosen": chosen, "allocation": al, "discount": w,
                                 "selection_loss": losses[chosen],
                                 "validation_rel_gain": point, "validation_lcb": lcb,
                                 "eta": R.GATE_ETA[task], "alpha_per_task": alpha_task,
                                 "accept": bool(lcb > R.GATE_ETA[task]),
                                 "validation_query_loss": float(lq),
                                 "below_loss_floor": bool(lq < floor),
                                 "effective_absolute_gain_required": float(R.GATE_ETA[task] * floor) if lq < floor else None,
                                 "lcb_by_floor": by_floor,
                                 "mc_replicate_lcb": lcb2,
                                 "mc_replicate_accept": bool(lcb2 > R.GATE_ETA[task]),
                                 "mc_decision_stable": bool((lcb2 > R.GATE_ETA[task]) == (lcb > R.GATE_ETA[task]))}
    return policy


ANALYST_METRICS = ("mae", "coverage90", "topk_overlap", "topk_regret", "support_precision", "support_recall",
                   "support_fpr", "support_loss", "clipping_precision", "clipping_recall", "clipping_fpr",
                   "clipping_loss")
SITUATIONS = {"hotspot": "Which 20 cells have the most activity?",
              "support": "Which cells have enough distinct contributors to analyze on their own?",
              "clipping": "In which cells were most contributors clipped?",
              "estimation": "How much activity does each cell have?"}


def _model_to_dict(m) -> dict:
    return {"fields": list(m.fields), "intercept": np.asarray(m.intercept).tolist(),
            "slope": np.asarray(m.slope).tolist(), "covariance": np.asarray(m.covariance).tolist(),
            "n_rows": int(m.n_rows), "y_center": float(m.y_center), "y_scale": float(m.y_scale)}


def _models_to_dict(models) -> dict:
    return {"tiers": {t: _model_to_dict(models["tiers"][t]) for t in P.TIERS},
            "global": _model_to_dict(models["global"]),
            "tier_cutoffs": dict(P.TIER_CUTOFFS)}


def _fingerprint(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def deployment_artifact(pol: dict, rep_seed: int, sf_path: str) -> dict:
    """Everything needed to reproduce a deployment from the frozen policy: the decisions and
    allocations, the fitted analyst models, every threshold and setting, the preprocessing
    configuration, seeds, library versions, and fingerprints of the code and the public input."""
    import platform, scipy
    import mobility_data as Mo
    here = Path(__file__).resolve().parent
    code = {f: _fingerprint(str(here / f)) for f in
            ("decision_experiments.py", "dp_metadata_pipeline.py", "mobility_data.py",
             "analysis_experiments.py", "prereg.py") if (here / f).exists()}
    mq, mB = pol["models"]
    return {"tasks": pol["tasks"],
            "analyst_models": {"query_plus_metadata": _models_to_dict(mq), "query_only": _models_to_dict(mB)},
            "thresholds": {"eta": R.GATE_ETA, "confidence": R.GATE_CONFIDENCE, "loss_floor": R.GATE_LOSS_FLOOR,
                           "bootstrap": R.GATE_BOOTSTRAP, "support_share": R.SUPPORT_SHARE_PRIMARY,
                           "sf_fleet": R.SF_FLEET, "rome_fleet_published": R.ROME_FLEET_PUBLISHED,
                           "clipping_tau": R.CLIPPING_TAU,
                           "costs": {"support": [R.SUPPORT_COST_FP, R.SUPPORT_COST_FN],
                                     "clipping": [R.CLIPPING_COST_FP, R.CLIPPING_COST_FN]},
                           "hotspot_k": k_for(GRID * GRID)},
            "privacy": {"mechanism": MECH, "total_epsilon": R.TOTAL_BUDGET, "query_epsilon": R.QUERY_BUDGET,
                        "metadata_epsilon": R.METADATA_BUDGET, "delta_total": P.DELTA_TOTAL, "C": P.C,
                        "sensitivity": dict(P.SENSITIVITY),
                        "regime_cutoffs": [P.TIER_CUTOFFS["rural_max"], P.TIER_CUTOFFS["suburban_max"]],
                        "regime_rule": P.REGIME_RULE},
            "design": {"grid": GRID, "block_side": R.BLOCK, "split_shares": list(R.SPLIT_SHARES),
                       "trials": _trials(), "rep_seed": int(rep_seed), "seed": SEED,
                       "full_grid": R.EVAL_FULL_GRID},
            "preprocessing": Mo.settings(),
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "scipy": scipy.__version__, "pandas": pd.__version__},
            "code_sha256": code,
            "public_input_id": Mo._source_id(sf_path)}


def _decision_diagnostics(d: dict) -> dict:
    """Flat columns for the loss-floor ablation and the Monte Carlo stability replicate."""
    out = {"validation_query_loss": d["validation_query_loss"], "below_loss_floor": d["below_loss_floor"],
           "mc_replicate_lcb": d["mc_replicate_lcb"], "mc_replicate_accept": d["mc_replicate_accept"],
           "mc_decision_stable": d["mc_decision_stable"]}
    for f_, v in d["lcb_by_floor"].items():
        out[f"accept_floor_{f_}"] = v["accept"]
    return out


def frozen_sims(cells, policy, nt, seed=SEED):
    """Simulations for a frozen policy: the query-only release and each task's chosen candidate."""
    mq, mB = policy["models"]
    q_only = simulate(cells, mB, R.TOTAL_BUDGET, None, nt, seed)
    cache, chosen = {}, {}
    for task, d in policy["tasks"].items():
        key = (d["chosen"], d["discount"])
        if key not in cache:
            cache[key] = simulate(cells, mq, R.QUERY_BUDGET, d["allocation"], nt, seed, discount=d["discount"])
        chosen[task] = cache[key]
    return q_only, chosen


def analyst_metrics(sim, k: int, cols=None) -> dict:
    m = per_trial_metrics(sim, k, R.SUPPORT_SHARE_PRIMARY, R.SUPPORT_CERTIFY_PROB, cols)
    with warnings.catch_warnings():               # precision is undefined when nothing is certified
        warnings.simplefilter("ignore", RuntimeWarning)
        return {key: float(np.nanmean(m[key])) for key in ANALYST_METRICS}


CELL_SETS = ("all grid cells (primary)", "occupied cells (secondary)")


def _cols_for(cell_set, sim):
    return None if cell_set.startswith("all") else occupied_cols(sim)


def cmd_gate(a):
    sf, rome = sf_cells(a.sf), rome_cells(a.rome)
    set_support_thresholds(sf)
    reps = 2 if SMOKE else R.SPLIT_REPETITIONS
    nt = _trials()
    k_rome = k_for(GRID * GRID)
    recs, situ = [], []
    for r in range(reps):
        fit, sel, val = split_blocks(sf, np.random.default_rng(P.RANDOM_SEED + 1000 + r))
        pol = gate_decide(fit, sel, val, P.RANDOM_SEED + 1000 + r)
        frozen = {**deployment_artifact(pol, P.RANDOM_SEED + 1000 + r, a.sf),
                  "sf_partitions_blocks": {"fit": sorted({c["block"] for c in fit}),
                                           "select": sorted({c["block"] for c in sel}),
                                           "validate": sorted({c["block"] for c in val})}}
        frozen_path = OUT / f"exp_gate_frozen_policy_rep{r}_{MECH}.json"
        frozen_bytes = json.dumps(frozen, indent=2, sort_keys=True, default=float).encode()
        frozen_path.write_bytes(frozen_bytes)
        frozen_hash = hashlib.sha256(frozen_bytes).hexdigest()
        # ---- frozen and hashed; only now is the target evaluated ----
        mq, mB = pol["models"]
        rome_q, rome_chosen = frozen_sims(rome, pol, nt)
        rng = np.random.default_rng(P.RANDOM_SEED + 2000 + r)
        B = 50 if SMOKE else R.GATE_BOOTSTRAP
        for task, d in pol["tasks"].items():
            rome_m = rome_chosen[task]
            g, rb = block_bootstrap_gain(rome_q, rome_m, rome, task, k_rome, rng, B)
            lq, lm = task_loss(rome_q, task, k_rome), task_loss(rome_m, task, k_rome)
            beneficial, harmful = g >= d["eta"], g < 0
            outcome = ("beneficial acceptance" if d["accept"] and beneficial else
                       "harmful acceptance" if d["accept"] and harmful else
                       "neutral acceptance" if d["accept"] else
                       "rejected beneficial" if beneficial else "correct abstention")
            recs.append({"rep": r, "task": task, "chosen_candidate": d["chosen"],
                         "validation_rel_gain": d["validation_rel_gain"], "validation_lcb": d["validation_lcb"],
                         "eta": d["eta"], "accept": d["accept"],
                         "rome_rel_gain": g, "rome_gain_lo": float(np.quantile(rb, 0.025)),
                         "rome_gain_hi": float(np.quantile(rb, 0.975)), "outcome": outcome,
                         "loss_always_query_only": lq, "loss_unguarded": lm,
                         "loss_guarded": lm if d["accept"] else lq,
                         "discount": d["discount"], "frozen_policy_sha256": frozen_hash,
                         **_decision_diagnostics(d),
                         "block_side": R.BLOCK, "fit_blocks": len({c["block"] for c in fit}),
                         "select_blocks": len({c["block"] for c in sel}),
                         "validate_blocks": len({c["block"] for c in val})})
            for pol_name, sim in (("always query-only", rome_q), ("unguarded", rome_m),
                                  ("guarded", rome_m if d["accept"] else rome_q)):
                for cs in CELL_SETS:
                    situ.append({"rep": r, "evaluated_on": "Rome (transferred from SF)", "task": task,
                                 "situation": SITUATIONS[task], "policy": pol_name, "cells": cs,
                                 "gate_accepted": d["accept"], "chosen_candidate": d["chosen"],
                                 **analyst_metrics(sim, k_rome, _cols_for(cs, sim))})
        if hashlib.sha256(frozen_path.read_bytes()).hexdigest() != frozen_hash:
            raise RuntimeError(f"Frozen policy changed during target evaluation (rep {r})")
    df = pd.DataFrame(recs)
    _write(df, "exp_gate_reps")
    _write(pd.DataFrame(situ), "exp_gate_situations_rome_reps")
    summ = []
    rng = np.random.default_rng(SEED + 5)
    for task, g in df.groupby("task"):
        row = {"task": task, "reps": len(g), "abstention_rate": 1 - g.accept.mean()}
        for o in ("beneficial acceptance", "harmful acceptance", "neutral acceptance",
                  "rejected beneficial", "correct abstention"):
            row[o] = float((g.outcome == o).mean())
        for pol in ("always_query_only", "unguarded", "guarded"):
            mean, lo, hi = _ci(g[f"loss_{pol}"].to_numpy(), rng)
            row[f"loss_{pol}"], row[f"loss_{pol}_lo"], row[f"loss_{pol}_hi"] = mean, lo, hi
        summ.append(row)
    _write(pd.DataFrame(summ), "exp_gate_summary")
    # eta ablation: the gate decision and the target classification at each eta
    eta_rows = []
    for eta in R.ABLATION_ETA:
        for task, g in df.groupby("task"):
            acc = g.validation_lcb > eta
            ben, harm = g.rome_rel_gain >= eta, g.rome_rel_gain < 0
            eta_rows.append({"eta": eta, "task": task, "reps": len(g), "accept_rate": float(acc.mean()),
                             "beneficial_acceptance": float((acc & ben).mean()),
                             "harmful_acceptance": float((acc & harm).mean()),
                             "rejected_beneficial": float((~acc & ben).mean()),
                             "loss_guarded_mean": float(np.where(acc, g.loss_unguarded, g.loss_always_query_only).mean()),
                             "loss_always_query_only_mean": float(g.loss_always_query_only.mean())})
    _write(pd.DataFrame(eta_rows), "exp_gate_eta_ablation")


def _outcome(accept, gain, eta):
    beneficial, harmful = gain >= eta, gain < 0
    return ("beneficial acceptance" if accept and beneficial else
            "harmful acceptance" if accept and harmful else
            "neutral acceptance" if accept else
            "rejected beneficial" if beneficial else "correct abstention")


def cmd_gate_indomain(a):
    """In-domain counterpart of the gate: the same procedure with SF as both source and target.

    Cross-fitting over spatial blocks: for each fold, the gate is fitted, selected, and
    decided (50/25/25) on the OTHER folds only, frozen, and evaluated on the held-out fold.
    Every SF cell is therefore judged by a gate that never saw it, and the folds together
    cover the full grid, so the situations (e.g. top-20 cells) match those on Rome."""
    sf = sf_cells(a.sf)
    set_support_thresholds(sf)
    reps = 2 if SMOKE else R.SPLIT_REPETITIONS
    nt, k_full = _trials(), k_for(GRID * GRID)
    B = 50 if SMOKE else R.GATE_BOOTSTRAP
    folds_n = 2 if SMOKE else R.CROSSFIT_FOLDS
    fold_recs, situ = [], []
    tasks = ("estimation", "hotspot", "support", "clipping")
    for r in range(reps):
        folds = crossfit_folds(sf, np.random.default_rng(P.RANDOM_SEED + 3000 + r), folds_n)
        parts = {t: {"always query-only": [], "unguarded": [], "guarded": []} for t in tasks}
        order = []
        accepted = {t: [] for t in tasks}
        for f, test in enumerate(folds):
            test_ids = {c["idx"] for c in test}
            rest = [c for c in sf if c["idx"] not in test_ids]
            seed = P.RANDOM_SEED + 4000 + 10 * r + f
            fit, sel, val = split_blocks(rest, np.random.default_rng(seed))
            pol = gate_decide(fit, sel, val, seed)                     # never sees `test`
            q_only, chosen = frozen_sims(test, pol, nt, SEED + r)
            order += [c["idx"] for c in test]
            rng = np.random.default_rng(seed)
            for task, d in pol["tasks"].items():
                parts[task]["always query-only"].append(q_only)
                parts[task]["unguarded"].append(chosen[task])
                parts[task]["guarded"].append(chosen[task] if d["accept"] else q_only)
                accepted[task].append(d["accept"])
                g, _ = block_bootstrap_gain(q_only, chosen[task], test, task, k_for(grid_cells_in(test)), rng, 1)
                fold_recs.append({"rep": r, "fold": f, "task": task, "chosen_candidate": d["chosen"],
                                  **_decision_diagnostics(d),
                                  "block_side": R.BLOCK, "validate_blocks": len({c["block"] for c in val}),
                                  "discount": d["discount"], "validation_lcb": d["validation_lcb"],
                                  "eta": d["eta"], "accept": d["accept"], "heldout_rel_gain": g,
                                  "outcome": _outcome(d["accept"], g, d["eta"])})
        for task in tasks:
            for pol_name, ps in parts[task].items():
                full = concat_sims(ps)                                   # every SF cell, once
                for cs in CELL_SETS:
                    situ.append({"rep": r, "evaluated_on": "SF held-out folds (in-domain)", "task": task,
                                 "situation": SITUATIONS[task], "policy": pol_name, "cells": cs,
                                 "gate_accepted": float(np.mean(accepted[task])), "chosen_candidate": "per fold",
                                 **analyst_metrics(full, k_full, _cols_for(cs, full))})
        print(f"in-domain gate rep {r + 1}/{reps} done")
    _write(pd.DataFrame(fold_recs), "exp_gate_indomain_folds")
    _write(pd.DataFrame(situ), "exp_gate_situations_sf_reps")


def cmd_situations(a):
    """One table per situation: the framework on SF (in-domain, held out) and on Rome (transferred)."""
    rng = np.random.default_rng(SEED + 19)
    frames = [pd.read_csv(OUT / f"exp_gate_situations_{w}_reps_{MECH}.csv") for w in ("sf", "rome")
              if (OUT / f"exp_gate_situations_{w}_reps_{MECH}.csv").exists()]
    if not frames:
        raise SystemExit("run `gate` and `gate-indomain` first")
    df = pd.concat(frames, ignore_index=True)
    rows = []
    for (task, where, pol, cs), g in df.groupby(["task", "evaluated_on", "policy", "cells"]):
        row = {"situation": SITUATIONS[task], "task": task, "evaluated_on": where, "policy": pol,
               "cells": cs, "reps": len(g), "gate_accept_rate": float(g.gate_accepted.mean())}
        for mtr in ANALYST_METRICS:
            mean, lo, hi = _ci(g[mtr].to_numpy(), rng)
            row[mtr], row[mtr + "_lo"], row[mtr + "_hi"] = mean, lo, hi
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["task", "cells", "evaluated_on", "policy"])
    _write(out, "exp_situations_summary")
    # outcome rates side by side
    oc = []
    for where, path in (("SF held-out folds (in-domain)", f"exp_gate_indomain_folds_{MECH}.csv"),
                        ("Rome (transferred from SF)", f"exp_gate_reps_{MECH}.csv")):
        if (OUT / path).exists():
            g = pd.read_csv(OUT / path)
            for task, h in g.groupby("task"):
                oc.append({"task": task, "evaluated_on": where, "decisions": len(h),
                           **{o: float((h.outcome == o).mean()) for o in
                              ("beneficial acceptance", "harmful acceptance", "neutral acceptance",
                               "rejected beneficial", "correct abstention")}})
    _write(pd.DataFrame(oc), "exp_situations_outcomes")
    _gate_tradeoffs(df)


def _gate_tradeoffs(situ: pd.DataFrame) -> None:
    """Acceptance together with missed benefit, realized gains, Monte Carlo stability,
    loss-floor sensitivity, and the cost to OTHER tasks of the budget spent on metadata;
    plus the hierarchy behind the pooled decision counts (they are not independent)."""
    rows = []
    srcs = (("SF held-out folds (in-domain)", f"exp_gate_indomain_folds_{MECH}.csv", "heldout_rel_gain"),
            ("Rome (transferred from SF)", f"exp_gate_reps_{MECH}.csv", "rome_rel_gain"))
    for where, path, gcol in srcs:
        if not (OUT / path).exists():
            continue
        g = pd.read_csv(OUT / path)
        for task, h in g.groupby("task"):
            acc = h.accept.astype(bool)
            missed = h[h.outcome == "rejected beneficial"][gcol]
            row = {"evaluated_on": where, "task": task, "decisions": len(h), "acceptances": int(acc.sum()),
                   "beneficial": int((h.outcome == "beneficial acceptance").sum()),
                   "harmful": int((h.outcome == "harmful acceptance").sum()),
                   "rejected_beneficial": int((h.outcome == "rejected beneficial").sum()),
                   "min_realized_gain_among_acceptances": float(h[acc][gcol].min()) if acc.any() else np.nan,
                   "mean_realized_gain_forgone_when_rejecting_beneficial": float(missed.mean()) if len(missed) else np.nan,
                   "mc_decision_stability": float(h.mc_decision_stable.mean()) if "mc_decision_stable" in h else np.nan,
                   "share_below_loss_floor": float(h.below_loss_floor.mean()) if "below_loss_floor" in h else np.nan}
            for c in [c for c in h.columns if c.startswith("accept_floor_")]:
                row["acceptance_rate_" + c.replace("accept_", "")] = float(h[c].astype(bool).mean())
            # secondary-task cost of the guarded policy (all grid cells), relative to query-only
            sit = situ[(situ.task == task) & (situ.evaluated_on == where) & (situ.cells == CELL_SETS[0])]
            if len(sit):
                gq = sit[sit.policy == "always query-only"].set_index("rep")
                gg = sit[sit.policy == "guarded"].set_index("rep")
                for m_ in ("mae", "topk_regret", "support_loss", "clipping_loss"):
                    row[f"guarded_minus_query_only_{m_}"] = float((gg[m_] - gq[m_]).mean())
            rows.append(row)
    _write(pd.DataFrame(rows), "exp_gate_tradeoffs")
    hier = [{"level": "city setting", "count": 2, "note": "SF in-domain (cross-fitted) and Rome (transferred)"},
            {"level": "repetition (random block assignment)", "count": R.SPLIT_REPETITIONS,
             "note": "all repetitions reuse the same two datasets; they measure split variation, not variation across cities"},
            {"level": "fold (in-domain only)", "count": R.CROSSFIT_FOLDS, "note": "each fold's gate is decided on the other folds"},
            {"level": "task", "count": 4, "note": "decisions for different tasks share the same data and splits"},
            {"level": "noise trial per cell", "count": _trials(), "note": "Monte Carlo replication within each decision"},
            {"level": "bootstrap draw", "count": R.GATE_BOOTSTRAP, "note": "resamples whole validation blocks"}]
    _write(pd.DataFrame(hier), "exp_decision_hierarchy")


# =============================================================================
# 6. Held-out source calibration and a worked example (item 6)
# =============================================================================
def cmd_heldout_calibration(a):
    sf = sf_cells(a.sf)
    reps = 2 if SMOKE else R.SPLIT_REPETITIONS
    nt, recs = _trials(), []
    for r in range(reps):
        fit, _, val = split_blocks(sf, np.random.default_rng(P.RANDOM_SEED + 1000 + r))
        mq = A.build_models(fit, MECH, R.QUERY_BUDGET, P.RANDOM_SEED + 1000 + r)
        mB = A.build_models(fit, MECH, R.TOTAL_BUDGET, P.RANDOM_SEED + 1000 + r)
        cont = A.allocations_from(mq, MECH, R.METADATA_BUDGET, R.QUERY_BUDGET, "full_covariance")
        for name, mdl, q, kind, al in [("base (query 0.5)", mq, R.QUERY_BUDGET, "base", None),
                                       ("query 0.5 + continuous", mq, R.QUERY_BUDGET, "joint", cont),
                                       ("query-only (full budget)", mB, R.TOTAL_BUDGET, "base", None)]:
            ev = A.evaluate(val, mdl, MECH, q, kind, al, R.METADATA_BUDGET if al else 0.0, nt, SEED + r)
            s = A.summarize(ev, by_stratum=False).iloc[0].to_dict()
            recs.append({"rep": r, "release": name, "heldout_cells": len(val),
                         **{k: s[k] for k in ("MAE", "coverage90", "NLPD", "RMSE2_over_modeled_var")}})
    df = pd.DataFrame(recs)
    _write(df, "exp_heldout_calibration_reps")
    agg = df.groupby("release").agg(MAE=("MAE", "mean"), MAE_min=("MAE", "min"), MAE_max=("MAE", "max"),
                                    coverage90=("coverage90", "mean"), coverage90_min=("coverage90", "min"),
                                    coverage90_max=("coverage90", "max"), NLPD=("NLPD", "mean"),
                                    realized_over_modeled=("RMSE2_over_modeled_var", "mean")).reset_index()
    _write(agg, "exp_heldout_calibration")


def cmd_worked_example(a):
    sf = sf_cells(a.sf)
    mq = A.build_models(sf, MECH, R.QUERY_BUDGET, P.RANDOM_SEED)
    rows = mq["rows"]
    # deterministic example: the SF cell whose T is closest to the SF median T
    Ts = np.array([c["T"] for c in sf]); ex = sf[int(np.argmin(np.abs(Ts - np.median(Ts))))]
    T, g = P.extract_calibration_signals(ex["cd"])
    ex_rows = rows[rows.cell_idx == ex["idx"]].head(5)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, ex["idx"], 0, 1]))
    _, Y, nu = P.run_base_mechanism(ex["cd"], MECH, R.QUERY_BUDGET, rng)
    tier = P.assign_tier_from_Y(Y)
    mdl = P.model_for_Y(mq, Y)
    mu_T, mu_G, V, c, W = mdl.moments(Y)
    cont = A.allocations_from(mq, MECH, R.METADATA_BUDGET, R.QUERY_BUDGET, "full_covariance")
    knap = A.allocations_from(mq, MECH, R.METADATA_BUDGET, R.QUERY_BUDGET, "knapsack")
    cands = {"all on group count": {f: (1.0 if f == GROUP else 0.0) for f in P.PAID_FIELDS},
             "all on clipping count": {f: (1.0 if f == "tau_count" else 0.0) for f in P.PAID_FIELDS},
             "even split": {f: 0.25 for f in P.PAID_FIELDS},
             "knapsack choice": knap[tier], "continuous optimum": cont[tier]}
    scores = {n: {"allocation": {f: float(b[f]) for f in P.PAID_FIELDS},
                  "U_joint": float(P.full_covariance_utility(np.array([b[f] for f in P.PAID_FIELDS]), c, W, A.DELTAS, MECH, V))}
              for n, b in cands.items()}
    budgets = {f: b for f, b in cont[tier].items() if b > P.ALLOCATION_EPS}
    meta_rng = np.random.default_rng(np.random.SeedSequence([SEED, ex["idx"], 0, 2]))
    traces = P.generate_metadata(ex["cd"], T, Y, nu, MECH, budgets, meta_rng)
    post = P.posterior_summary(Y, traces, budgets, mq, MECH)
    noise = {}
    for f, b in budgets.items():
        entry = {"budget": b, "sensitivity": P.SENSITIVITY[f],
                 "noise_variance": P.field_noise_variance(P.SENSITIVITY[f], b, MECH)}
        if MECH == "gaussian":
            entry["delta_i"] = P.component_delta(b, P.TOTAL_BUDGET, P.DELTA_TOTAL)
            entry["sigma_analytic_gaussian"] = float(np.sqrt(entry["noise_variance"]))
        else:
            entry["laplace_scale"] = P.SENSITIVITY[f] / b
        noise[f] = entry
    lo, hi = P.credible_interval(post["mean_post"], post["var_post"])
    out = {
        "mechanism": MECH,
        "1_source_observations": {"sf_cells": len(sf), "calibration_rows": int(len(rows)),
                                  "draws_per_cell": P.CALIBRATION_DRAWS_PER_CELL,
                                  "example_cell_true_T": T, "example_cell_true_fields": g,
                                  "example_cell_simulated_query_releases": ex_rows[["draw_idx", "Y", "tier"]].to_dict("records")},
        "2_regime_model": {"released_Y": Y, "regime": tier, "rows_in_regime": int(mdl.n_rows),
                           "fields": list(mdl.fields), "E[T|Y]": mu_T, "E[G|Y]": mu_G.tolist(),
                           "V=Var(T|Y)": V, "c=Cov(G,T|Y)": c.tolist(), "W=Cov(G|Y)": W.tolist()},
        "3_metadata_noise": noise,
        "4_posterior": {"released_metadata": {f: float(traces[f]) for f in budgets},
                        "posterior_mean_T": post["mean_post"], "posterior_var_T": post["var_post"],
                        "90pct_interval": [lo, hi], "base_mean_T": post["mean_base"], "base_var_T": post["var_base"]},
        "5_candidate_allocation_scores_U_joint": scores,
        "6_realized": {"true_T": T, "abs_error": abs(post["mean_post"] - T),
                       "covered_by_90pct_interval": bool(lo <= T <= hi)},
        "numerical_safeguards": {
            "covariance_regularization": "residual covariance projected to the nearest PSD matrix (eigenvalues floored at 1e-9); the active metadata block is projected again before adding the noise diagonal",
            "sparse_regimes": f"a regime with fewer than max(30, 4*(fields+1)) = {max(30, 4 * (len(P.PAID_FIELDS) + 1))} calibration rows uses the global (all-regime) model",
            "near_singular_systems": "linear solves fall back to a Hermitian pseudo-inverse on LinAlgError; posterior variance clipped to [1e-12, V]",
            "regression_conditioning": "conditional moments are regressed on standardized Y (centered and scaled) for numerical stability"},
    }
    p = OUT / f"exp_worked_example_{MECH}.json"
    p.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float)); print(f"\n[exp_worked_example] -> {p}")


# =============================================================================
# 11. Transfer decomposition by component swapping (item 11)
# =============================================================================
def _in_coords(src, dst):
    """src's mean regression expressed in dst's standardized-Y coordinates."""
    b = src.slope / src.y_scale
    a = src.intercept - b * src.y_center
    return a + b * dst.y_center, b * dst.y_scale


def _hybrid(sf, rome, part: str):
    import copy as _copy
    h = _copy.deepcopy(sf)
    r_int, r_slope = _in_coords(rome, sf)
    S, Sr = np.array(sf.covariance, float), np.array(rome.covariance, float)
    if part == "metadata means (intercept and slope on Y)":
        h.intercept[1:], h.slope[1:] = r_int[1:], r_slope[1:]
    elif part == "query model (T mean and variance)":
        h.intercept[0], h.slope[0] = r_int[0], r_slope[0]
        S[0, 0] = Sr[0, 0]
    elif part == "metadata-to-T link (Cov(G, T | Y))":
        S[0, 1:], S[1:, 0] = Sr[0, 1:], Sr[1:, 0]
    elif part == "metadata variances":
        sd_sf, sd_r = np.sqrt(np.diag(S)[1:]), np.sqrt(np.diag(Sr)[1:])
        ratio = np.where(sd_sf > 0, sd_r / np.maximum(sd_sf, 1e-12), 1.0)
        D = np.diag(np.concatenate([[1.0], ratio]))
        S = D @ S @ D                                   # rescale G rows/cols; correlations kept
    elif part == "inter-field correlations":
        sd = np.sqrt(np.maximum(np.diag(S)[1:], 1e-12)); sdr = np.sqrt(np.maximum(np.diag(Sr)[1:], 1e-12))
        Cr = Sr[1:, 1:] / np.outer(sdr, sdr)
        S[1:, 1:] = Cr * np.outer(sd, sd)
    elif part == "everything (Rome model)":
        return _copy.deepcopy(rome), {"projection_rel_change": 0.0, "unswapped_rel_change": 0.0}
    elif part != "nothing (SF model as deployed)":
        raise ValueError(part)
    Sp = P._nearest_psd(S)
    h.covariance = Sp
    # Projection side effects: overall, and on the entries the swap was meant to leave as in SF
    mask = _swapped_mask(part, S.shape[0])
    S_sf = np.asarray(sf.covariance, float)
    keep = ~mask
    info = {"projection_rel_change": float(np.linalg.norm(Sp - S) / max(np.linalg.norm(S), 1e-12)),
            "unswapped_rel_change": float(np.linalg.norm((Sp - S_sf)[keep]) / max(np.linalg.norm(S_sf[keep]), 1e-12))
            if keep.any() else 0.0}
    return h, info


def _swapped_mask(part: str, d: int) -> np.ndarray:
    """Covariance entries a swap is meant to change (True); the rest should stay as in SF."""
    m = np.zeros((d, d), bool)
    if part == "query model (T mean and variance)":
        m[0, 0] = True
    elif part == "metadata-to-T link (Cov(G, T | Y))":
        m[0, 1:] = m[1:, 0] = True
    elif part == "metadata variances":                 # rescaling changes every G row and column
        m[1:, :] = m[:, 1:] = True
    elif part == "inter-field correlations":
        m[1:, 1:] = True
        np.fill_diagonal(m, False)
    return m


TRANSFER_PARTS = ("nothing (SF model as deployed)", "metadata means (intercept and slope on Y)",
                  "metadata-to-T link (Cov(G, T | Y))", "metadata variances", "inter-field correlations",
                  "query model (T mean and variance)", "everything (Rome model)")


def _hybrid_models(mq, rq, part):
    infos = []
    tiers = {}
    for t in P.TIERS:
        tiers[t], info = _hybrid(mq["tiers"][t], rq["tiers"][t], part); infos.append(info)
    glob_, info = _hybrid(mq["global"], rq["global"], part); infos.append(info)
    return {"tiers": tiers, "global": glob_}, infos


def cmd_transfer_decomposition(a):
    """DESCRIPTIVE attribution of the transfer loss (evaluation only): replace one component of
    the deployed SF model at a time with its Rome counterpart and measure the change on Rome.
    Primary: the Rome components are fitted on held-out Rome folds (each fold's swap uses a
    Rome model fitted on the other folds), so no fit is evaluated on its own data. Secondary:
    the in-sample version. The covariance projection that keeps each hybrid valid can alter
    entries beyond the intended swap; its effect is reported. The shares are not additive and
    do not identify causal mechanisms."""
    rng = np.random.default_rng(SEED + 7)
    rome, sf = rome_cells(a.rome), sf_cells(a.sf)
    set_support_thresholds(sf)
    nt, k = _trials(), k_for(GRID * GRID)
    mq = A.build_models(sf, MECH, R.QUERY_BUDGET, P.RANDOM_SEED)
    cont = A.allocations_from(mq, MECH, R.METADATA_BUDGET, R.QUERY_BUDGET, "full_covariance")   # deployed, held fixed
    folds = crossfit_folds(rome, np.random.default_rng(P.RANDOM_SEED + 5000), 2 if SMOKE else R.CROSSFIT_FOLDS)
    rq_all = A.build_models(rome, MECH, R.QUERY_BUDGET, P.RANDOM_SEED + 50)
    # descriptive comparison of the components (in-sample Rome fit)
    desc = []
    for tier in P.TIERS:
        s_m, r_m = mq["tiers"][tier], rq_all["tiers"][tier]
        r_int, r_slope = _in_coords(r_m, s_m)
        S, Sr = np.asarray(s_m.covariance), np.asarray(r_m.covariance)
        for i, f in enumerate(P.PAID_FIELDS, start=1):
            desc.append({"tier": tier, "field": f,
                         "mean_at_center_SF": s_m.intercept[i], "mean_at_center_Rome": r_int[i],
                         "slope_on_Y_SF": s_m.slope[i], "slope_on_Y_Rome": r_slope[i],
                         "link_beta_SF": S[0, i] / S[0, 0], "link_beta_Rome": Sr[0, i] / Sr[0, 0],
                         "residual_var_SF": S[i, i] - S[0, i] ** 2 / S[0, 0],
                         "residual_var_Rome": Sr[i, i] - Sr[0, i] ** 2 / Sr[0, 0]})
    _write(pd.DataFrame(desc), "exp_transfer_components")
    recs = []
    for fit_mode in ("held-out Rome folds (primary)", "in-sample Rome (secondary)"):
        for part in TRANSFER_PARTS:
            infos = []
            if fit_mode.startswith("held-out"):
                parts_sims = []
                for f_idx, test in enumerate(folds):
                    test_ids = {c["idx"] for c in test}
                    rq_f = A.build_models([c for c in rome if c["idx"] not in test_ids], MECH, R.QUERY_BUDGET,
                                          P.RANDOM_SEED + 60 + f_idx)
                    hyb, inf = _hybrid_models(mq, rq_f, part); infos += inf
                    parts_sims.append(simulate(test, hyb, R.QUERY_BUDGET, cont, nt))
                sim = concat_sims(parts_sims)
            else:
                hyb, infos = _hybrid_models(mq, rq_all, part)
                sim = simulate(rome, hyb, R.QUERY_BUDGET, cont, nt)
            m = per_trial_metrics(sim, k, R.SUPPORT_SHARE_PRIMARY, R.SUPPORT_CERTIFY_PROB)
            row = {"rome_fit": fit_mode, "swapped_from_Rome": part,
                   "projection_rel_change_max": max(i_["projection_rel_change"] for i_ in infos),
                   "unswapped_entries_rel_change_max": max(i_["unswapped_rel_change"] for i_ in infos)}
            for key in ("mae", "coverage90", "topk_regret", "support_loss", "clipping_loss"):
                mean, lo, hi = _ci(m[key], rng)
                row[key], row[key + "_lo"], row[key + "_hi"] = mean, lo, hi
            recs.append(row)
    df = pd.DataFrame(recs)
    for fit_mode, g in df.groupby("rome_fit"):
        c0 = g.loc[g.swapped_from_Rome.str.startswith("nothing"), "coverage90"].iloc[0]
        c1 = g.loc[g.swapped_from_Rome.str.startswith("everything"), "coverage90"].iloc[0]
        # Only meaningful when the SF-vs-Rome coverage gap is material (>= 2 points).
        df.loc[g.index, "share_of_coverage_gap_closed"] = (g.coverage90 - c0) / (c1 - c0) if abs(c1 - c0) >= 0.02 else np.nan
    _write(df, "exp_transfer_decomposition")


# =============================================================================
# 10. Sensitivity grid and matched-spend comparison (item 10)
# =============================================================================
def cmd_sensitivity_values(a):
    """Derive the C grid from PUBLIC SF contributions (see prereg.SENS_C_QUANTILES)."""
    sf = sf_cells(a.sf)
    r = np.concatenate([c["cd"]["pings"].to_numpy(float) for c in sf])
    qs = {f"q{p:g}": int(np.ceil(np.quantile(r, p))) for p in R.SENS_C_QUANTILES}
    C_vals = sorted({R.SENS_C_PRIMARY, *qs.values()})
    rec = {"C_values": C_vals, "sf_contribution_quantiles": qs,
           "primary_C_quantile_in_SF": float((r <= R.SENS_C_PRIMARY).mean()),
           "share_clipped_at_each_C": {str(c): float((r > c).mean()) for c in C_vals},
           "taxi_cell_contributions": int(r.size)}
    p = OUT / "exp_sensitivity_values.json"
    p.write_text(json.dumps(rec, indent=2)); print(json.dumps(rec, indent=2)); print(f"-> {p}")


def matched_spend_allocations(models, knap):
    """Continuous allocation constrained to the knapsack's actual spend in each regime."""
    out = {}
    for t in P.TIERS:
        s_ = float(sum(knap[t].values()))
        if s_ <= P.ALLOCATION_EPS:
            out[t] = {f: 0.0 for f in P.PAID_FIELDS}; continue
        mdl = models["tiers"][t]
        V, c, W = float(mdl.covariance[0, 0]), mdl.covariance[1:, 0], mdl.covariance[1:, 1:]
        b = P.optimize_allocation_full_covariance(c, W, A.DELTAS, V, s_, MECH)
        out[t] = {f: float(b[i]) for i, f in enumerate(P.PAID_FIELDS)}
    return out


def _optimizer_check(models, budget, steps):
    """Optimizer value versus brute force on a dense simplex grid (convergence evidence)."""
    rows = []
    G = _simplex_grid_cached(len(P.PAID_FIELDS), steps)
    for t in P.TIERS:
        mdl = models["tiers"][t]
        V, c, W = float(mdl.covariance[0, 0]), mdl.covariance[1:, 0], mdl.covariance[1:, 1:]
        b = P.optimize_allocation_full_covariance(c, W, A.DELTAS, V, budget, MECH)
        u_opt = float(P.full_covariance_utility(b, c, W, A.DELTAS, MECH, V))
        u_bf = max(float(P.full_covariance_utility(x, c, W, A.DELTAS, MECH, V)) for x in G * (budget / steps))
        rows.append({"tier": t, "U_optimizer": u_opt, "U_bruteforce": u_bf, "bruteforce_steps": steps,
                     "optimizer_shortfall_relative": (u_bf - u_opt) / max(u_bf, 1e-12)})
    return rows


_GRID_CACHE = {}
def _simplex_grid_cached(k, steps):
    if (k, steps) not in _GRID_CACHE:
        _GRID_CACHE[(k, steps)] = P._simplex_grid(k, steps)
    return _GRID_CACHE[(k, steps)]


def cmd_sensitivity_setting(a):
    """One grid setting (from the environment): recalibrate and reselect on SF, evaluate on Rome."""
    rng = np.random.default_rng(SEED + 11)
    sf, rome = sf_cells(a.sf), rome_cells(a.rome)
    thr = set_support_thresholds(sf)
    nt = _trials()
    setting = {"mechanism": MECH, "total_eps": R.TOTAL_BUDGET, "query_eps": R.QUERY_BUDGET,
               "metadata_eps": R.METADATA_BUDGET, "delta": P.DELTA_TOTAL, "C": P.C}
    tag = f"eps{R.TOTAL_BUDGET:g}_C{P.C:g}_d{P.DELTA_TOTAL:g}"
    mq = A.build_models(sf, MECH, R.QUERY_BUDGET, P.RANDOM_SEED)
    mB = A.build_models(sf, MECH, R.TOTAL_BUDGET, P.RANDOM_SEED)
    cont = A.allocations_from(mq, MECH, R.METADATA_BUDGET, R.QUERY_BUDGET, "full_covariance")
    knap = A.allocations_from(mq, MECH, R.METADATA_BUDGET, R.QUERY_BUDGET, "knapsack")
    matched = matched_spend_allocations(mq, knap)
    policies = {"query-only (full budget)": (mB, R.TOTAL_BUDGET, None),
                "base (query only, rest unused)": (mq, R.QUERY_BUDGET, None),
                "continuous": (mq, R.QUERY_BUDGET, cont),
                "knapsack (fixed costs)": (mq, R.QUERY_BUDGET, knap),
                "continuous at knapsack's spend": (mq, R.QUERY_BUDGET, matched)}
    sims = {n: simulate(rome, m, q, al, nt) for n, (m, q, al) in policies.items()}
    recs = []
    n_values = [R.SUPPORT_SHARE_PRIMARY, *R.SUPPORT_SHARE_SECONDARY]
    for name, sim in sims.items():
        ref = sims["query-only (full budget)"]
        for k in R.SENS_K:
            for n_req in n_values:
                m = per_trial_metrics(sim, k, n_req, R.SUPPORT_CERTIFY_PROB)
                mr = per_trial_metrics(ref, k, n_req, R.SUPPORT_CERTIFY_PROB)
                row = {**setting, "policy": name, "k": k, "support_share": n_req,
                       "metadata_spend_by_regime": json.dumps({t: round(sum((policies[name][2] or {}).get(t, {}).values()), 4) for t in P.TIERS})}
                for key in ("mae", "coverage90", "topk_regret", "topk_overlap", "support_loss", "clipping_loss"):
                    row[key] = float(np.nanmean(m[key]))
                    mean, lo, hi = _ci(m[key] - mr[key], rng)
                    row[key + "_minus_query_only"], row[key + "_minus_query_only_lo"], row[key + "_minus_query_only_hi"] = mean, lo, hi
                recs.append(row)
    pd.DataFrame(recs).to_csv(OUT / f"exp_sensitivity_setting_{tag}_{MECH}.csv", index=False)
    # convergence evidence and modeled utilities at the knapsack's spend
    chk = _optimizer_check(mq, R.METADATA_BUDGET, 12 if SMOKE else 40)
    for t in P.TIERS:
        mdl = mq["tiers"][t]
        V, c, W = float(mdl.covariance[0, 0]), mdl.covariance[1:, 0], mdl.covariance[1:, 1:]
        u = lambda al: float(P.full_covariance_utility(np.array([al[t][f] for f in P.PAID_FIELDS]), c, W, A.DELTAS, MECH, V))
        row = next(r for r in chk if r["tier"] == t)
        row.update({"U_knapsack": u(knap), "U_continuous_at_knapsack_spend": u(matched),
                    "knapsack_spend": float(sum(knap[t].values())),
                    "matched_dominates_modeled": u(matched) >= u(knap) - 1e-9})
    pd.DataFrame([{**setting, **r} for r in chk]).to_csv(OUT / f"exp_sensitivity_optimizer_{tag}_{MECH}.csv", index=False)
    # signal-to-noise of the query at this setting, on public SF data (justifies the epsilon range)
    snr = []
    vq = P.query_noise_variance(MECH, R.QUERY_BUDGET)
    for t in P.TIERS:
        Ts = np.array([c["T"] for c in sf if P.assign_tier_from_Y(c["T"]) == t])
        if Ts.size > 1:
            snr.append({**setting, "tier": t, "sf_cells": int(Ts.size), "sf_sd_T": float(Ts.std(ddof=1)),
                        "query_noise_sd": float(np.sqrt(vq)), "noise_sd_over_sf_sd_T": float(np.sqrt(vq) / Ts.std(ddof=1))})
    pd.DataFrame(snr).to_csv(OUT / f"exp_sensitivity_snr_{tag}_{MECH}.csv", index=False)
    print(f"[sensitivity-setting] {tag} {MECH}: support n SF/Rome={thr['n_sf'][0]}/{thr['n_rome'][0]}, {len(recs)} rows, "
          f"max optimizer shortfall {max(r['optimizer_shortfall_relative'] for r in chk):.2e}")


def cmd_sensitivity_collect(a):
    import glob
    for kind in ("setting", "optimizer", "snr"):
        files = sorted(glob.glob(str(OUT / f"exp_sensitivity_{kind}_*_*.csv")))
        if files:
            df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
            df.to_csv(OUT / f"exp_sensitivity_{kind}_all.csv", index=False)
            print(f"[sensitivity-collect] {kind}: {len(files)} settings -> exp_sensitivity_{kind}_all.csv")


# =============================================================================
# Nonparametric Bayesian remapping (robustness of the Gaussian analyst)
#   T_hat(z) = argmin_a E[L(T, a) | Z = z], estimated without a Gaussian assumption:
#   the k nearest calibration releases (same regime, standardized features) give an
#   empirical conditional distribution of (T, N, K) given Z = z. Its mean is the
#   MSE-optimal estimate, its median the MAE-optimal one (Stone 1977: k-NN regression is
#   consistent when k -> inf and k/n -> 0). See PREREG_JUSTIFICATION.md.
# =============================================================================
def simulate_releases(cells, query_budget, alloc, n_trials, seed=SEED):
    """The released Z itself, with the SAME seeds as `simulate` (identical releases)."""
    nc = len(cells)
    fields = list(P.PAID_FIELDS)
    out = {"Y": np.zeros((n_trials, nc)), "tier": np.empty((n_trials, nc), dtype=object),
           "Kf": np.full((n_trials, nc, len(fields)), np.nan),
           "T": np.zeros((n_trials, nc)), "N": np.zeros((n_trials, nc)), "K": np.zeros((n_trials, nc)),
           "F": np.tile(np.array([c.get("F", np.nan) for c in cells], float), (n_trials, 1))}
    for j, c in enumerate(cells):
        _, g = P.extract_calibration_signals(c["cd"])
        for t in range(n_trials):
            base_rng = np.random.default_rng(np.random.SeedSequence([seed, c["idx"], t, 1]))
            meta_rng = np.random.default_rng(np.random.SeedSequence([seed, c["idx"], t, 2]))
            _, Y, nu = P.run_base_mechanism(c["cd"], MECH, query_budget, base_rng)
            tier = P.assign_tier_from_Y(Y)
            budgets = {f: b for f, b in (alloc[tier] if alloc else {}).items() if b > P.ALLOCATION_EPS}
            tr = P.generate_metadata(c["cd"], c["T"], Y, nu, MECH, budgets, meta_rng) if budgets else {}
            out["Y"][t, j], out["tier"][t, j] = Y, tier
            for i, f in enumerate(fields):
                if f in budgets:
                    out["Kf"][t, j, i] = tr[f]
            out["T"][t, j], out["N"][t, j], out["K"][t, j] = c["T"], c["N"], float(g[K_FIELD])
    return out


def _flatten(rel):
    n = rel["Y"].size
    return {"Y": rel["Y"].reshape(n), "tier": rel["tier"].reshape(n),
            "Kf": rel["Kf"].reshape(n, -1), "T": rel["T"].reshape(n), "N": rel["N"].reshape(n),
            "K": rel["K"].reshape(n), "F": rel["F"].reshape(n)}


def _silverman(x):
    """Silverman (1986) rule-of-thumb bandwidth: 0.9 * min(sd, IQR/1.34) * n^(-1/5)."""
    sd = np.std(x, ddof=1) if x.size > 1 else 0.0
    iqr = np.subtract(*np.percentile(x, [75, 25])) / 1.34 if x.size > 1 else 0.0
    spread = min(sd, iqr) if min(sd, iqr) > 0 else max(sd, iqr)
    return max(0.9 * spread * x.size ** (-0.2), 1e-6)


def knn_remap(cal, query, k: int, share: float, tau: float):
    """Empirical conditional distribution of (T, N, K) | Z from the k nearest calibration
    releases in the same regime. Returns per-release estimates."""
    q = _flatten(query) if query["Y"].ndim == 2 else query
    n = q["Y"].size
    out = {key: np.full(n, np.nan) for key in ("mean", "median", "lo", "hi", "nlpd", "pN", "pD")}
    for tier in np.unique(q["tier"]):
        qi = np.where(q["tier"] == tier)[0]
        ci = np.where(cal["tier"] == tier)[0]
        if ci.size < 5:                                   # too few: use all calibration rows
            ci = np.arange(cal["Y"].size)
        used = [i for i in range(cal["Kf"].shape[1])
                if np.isfinite(cal["Kf"][ci, i]).all() and np.isfinite(q["Kf"][qi, i]).all()]
        Xc = np.column_stack([cal["Y"][ci]] + [cal["Kf"][ci, i] for i in used])
        Xq = np.column_stack([q["Y"][qi]] + [q["Kf"][qi, i] for i in used])
        sd = Xc.std(axis=0, ddof=1); sd[~(sd > 0)] = 1.0
        Xc, Xq = Xc / sd, Xq / sd                         # standardized features
        kk = min(k, ci.size)
        Tc, Nc, Kc = cal["T"][ci], cal["N"][ci], cal["K"][ci]
        for start in range(0, qi.size, 2000):             # chunked distance computation
            sl = qi[start:start + 2000]
            d2 = ((Xq[start:start + 2000, None, :] - Xc[None, :, :]) ** 2).sum(axis=2)
            nb = np.argpartition(d2, kk - 1, axis=1)[:, :kk]
            Tn = Tc[nb]
            out["mean"][sl] = Tn.mean(axis=1)
            out["median"][sl] = np.median(Tn, axis=1)
            out["lo"][sl], out["hi"][sl] = np.percentile(Tn, 5, axis=1), np.percentile(Tn, 95, axis=1)
            out["pN"][sl] = (Nc[nb] >= _nreq(q["F"][sl], share)[:, None]).mean(axis=1)
            out["pD"][sl] = (Kc[nb] > tau * Nc[nb]).mean(axis=1)
            for r, row in enumerate(Tn):
                h = _silverman(row)
                dens = np.mean(np.exp(-0.5 * ((q["T"][sl[r]] - row) / h) ** 2)) / (h * np.sqrt(2 * np.pi))
                out["nlpd"][sl[r]] = -np.log(max(dens, 1e-300))
    shape = query["Y"].shape
    return {key: v.reshape(shape) for key, v in out.items()}


def _decide(prob, truth, nc, task: str):
    """Bayes decision and cost-weighted loss with the task's own error costs."""
    cfp, cfn = ((R.SUPPORT_COST_FP, R.SUPPORT_COST_FN) if task == "support"
                else (R.CLIPPING_COST_FP, R.CLIPPING_COST_FN))
    cert = prob >= cfp / (cfp + cfn)
    return (cfp * (cert & ~truth).sum(axis=1) + cfn * (~cert & truth).sum(axis=1)) / nc


def _remap_metrics(T, N, K, F, mean, median, lo, hi, nlpd, pN, pD, k_hot, rank_mean=None):
    """Per-trial metrics for any remapping, given its estimates (trials x cells). Hotspots are
    ranked by `rank_mean` when the remapping supplies one tuned for regret, else by `mean`."""
    trials, nc = T.shape
    regret = _regret(T, mean if rank_mean is None else rank_mean, k_hot)
    out = {"mae_median_estimate": np.abs(median - T).mean(axis=1),
           "mae_mean_estimate": np.abs(mean - T).mean(axis=1),
           "mse_mean_estimate": ((mean - T) ** 2).mean(axis=1),
           "coverage90": ((lo <= T) & (T <= hi)).mean(axis=1),
           "nlpd": nlpd.mean(axis=1),
           "topk_regret": regret}
    out["support_loss"] = _decide(pN, N >= _nreq(F, R.SUPPORT_SHARE_PRIMARY), nc, "support") if np.isfinite(pN).all() else np.full(trials, np.nan)
    out["clipping_loss"] = _decide(pD, K > R.CLIPPING_TAU * N, nc, "clipping") if np.isfinite(pD).all() else np.full(trials, np.nan)
    return out


def _gaussian_estimates(sim):
    sd = np.sqrt(np.maximum(sim["vT"], 1e-12))
    pN = 1.0 - norm.cdf((_nreq(sim["F"], R.SUPPORT_SHARE_PRIMARY) - 0.5 - sim["mN"]) / np.sqrt(np.maximum(sim["vN"], 1e-12)))
    pD = norm.cdf(sim["mD"] / np.sqrt(np.maximum(sim["vD"], 1e-12)))
    nlpd = 0.5 * np.log(2 * np.pi * sd ** 2) + 0.5 * ((sim["T"] - sim["mT"]) / sd) ** 2
    return dict(mean=sim["mT"], median=sim["mT"], lo=sim["mT"] - A.Z90 * sd, hi=sim["mT"] + A.Z90 * sd,
                nlpd=nlpd, pN=pN, pD=pD)


REMAP_K_GRID = (10, 20, 40, 80, 160)
# k is chosen separately for each target, each by a proper scoring rule (Gneiting &
# Raftery 2007), because the Bayes-optimal remapping, and so the best k, depends on the loss.
# Targets and their selection criteria. "interval" (interval score) and "density" (log score)
# are proper scoring rules for probabilistic forecasts; the others are decision losses for
# the specific estimate or decision the analyst reports.
REMAP_TARGETS = ("point", "mse", "hotspot", "interval", "density", "support", "clipping")


def _interval_score(lo, hi, T, alpha=0.10):
    """Gneiting & Raftery (2007) interval score for a central (1 - alpha) interval."""
    return (hi - lo) + (2 / alpha) * (lo - T) * (T < lo) + (2 / alpha) * (T - hi) * (T > hi)


def _regret(T, est, k):
    k = min(k, T.shape[1])
    true_top = np.argsort(-T, axis=1, kind="stable")[:, :k]
    sel = np.argsort(-est, axis=1, kind="stable")[:, :k]
    best = np.take_along_axis(T, true_top, axis=1).sum(axis=1)
    return (best - np.take_along_axis(T, sel, axis=1).sum(axis=1)) / np.maximum(best, 1e-12)


def _target_scores(e, rel, k_hot):
    T, N, K = rel["T"], rel["N"], rel["K"]
    nc = T.shape[1]
    return {"point": float(np.abs(e["median"] - T).mean()),
            "mse": float(((e["mean"] - T) ** 2).mean()),
            "hotspot": float(_regret(T, e["mean"], k_hot).mean()),
            "interval": float(_interval_score(e["lo"], e["hi"], T).mean()),
            "density": float(e["nlpd"].mean()),
            "support": float(np.mean(_decide(e["pN"], N >= _nreq(rel["F"], R.SUPPORT_SHARE_PRIMARY), nc, "support"))),
            "clipping": float(np.mean(_decide(e["pD"], K > R.CLIPPING_TAU * N, nc, "clipping")))}


def cmd_remap(a):
    """Gaussian (deployed) vs a nonparametric k-NN conditional-distribution estimate, on identical
    releases. This is a robustness comparison, not a finite-sample calibration or transfer guarantee."""
    rng = np.random.default_rng(SEED + 17)
    sf, rome = sf_cells(a.sf), rome_cells(a.rome)
    set_support_thresholds(sf)
    reps = 2 if SMOKE else R.SPLIT_REPETITIONS
    nt = _trials()
    n_cal = 3 if SMOKE else P.CALIBRATION_DRAWS_PER_CELL
    k_grid = (5, 20, 40) if SMOKE else REMAP_K_GRID
    recs = []
    for r in range(reps):
        fit, sel, val = split_blocks(sf, np.random.default_rng(P.RANDOM_SEED + 1000 + r))
        mq = A.build_models(fit, MECH, R.QUERY_BUDGET, P.RANDOM_SEED + 1000 + r)
        mB = A.build_models(fit, MECH, R.TOTAL_BUDGET, P.RANDOM_SEED + 1000 + r)
        cont = A.allocations_from(mq, MECH, R.METADATA_BUDGET, R.QUERY_BUDGET, "full_covariance")
        policies = {"query-only (full budget)": (mB, R.TOTAL_BUDGET, None),
                    "base (query 0.5, rest unused)": (mq, R.QUERY_BUDGET, None),
                    "query 0.5 + continuous": (mq, R.QUERY_BUDGET, cont)}
        for name, (mdl, q, al) in policies.items():
            cal = _flatten(simulate_releases(fit, q, al, n_cal, SEED + 500 + r))
            # choose k on the selection partition (median estimate, MAE)
            rel_sel = simulate_releases(sel, q, al, max(2, nt // 3), SEED + 600 + r)
            k_sel_hot = k_for(grid_cells_in(sel))
            scores = {k: _target_scores(knn_remap(cal, rel_sel, k, R.SUPPORT_SHARE_PRIMARY, R.CLIPPING_TAU), rel_sel, k_sel_hot)
                      for k in k_grid}
            k_best = {tg: min(k_grid, key=lambda k: scores[k][tg]) for tg in REMAP_TARGETS}
            for part, cells, seed in (("SF held-out blocks", val, SEED + 700 + r), ("Rome", rome, SEED)):
                rel = simulate_releases(cells, q, al, nt, seed)
                sim = simulate(cells, mdl, q, al, nt, seed)            # identical releases (same seeds)
                k_hot = k_for(grid_cells_in(cells)) if part != "Rome" else k_for(GRID * GRID)
                by_k = {k: knn_remap(cal, rel, k, R.SUPPORT_SHARE_PRIMARY, R.CLIPPING_TAU) for k in set(k_best.values())}
                knn = {"mean": by_k[k_best["mse"]]["mean"], "median": by_k[k_best["point"]]["median"],
                       "rank_mean": by_k[k_best["hotspot"]]["mean"],
                       "lo": by_k[k_best["interval"]]["lo"], "hi": by_k[k_best["interval"]]["hi"],
                       "nlpd": by_k[k_best["density"]]["nlpd"], "pN": by_k[k_best["support"]]["pN"],
                       "pD": by_k[k_best["clipping"]]["pD"]}
                est = {"gaussian (deployed)": _gaussian_estimates(sim),
                       "k-NN (nonparametric conditional-distribution estimate)": knn}
                if name.startswith("query-only") or name.startswith("base"):   # raw Y at both budgets
                    sdq = float(np.sqrt(P.query_noise_variance(MECH, q)))
                    Y = rel["Y"]
                    est["none (raw Y)"] = dict(mean=Y, median=Y, lo=Y - A.Z90 * sdq, hi=Y + A.Z90 * sdq,
                                               nlpd=0.5 * np.log(2 * np.pi * sdq ** 2) + 0.5 * ((rel["T"] - Y) / sdq) ** 2,
                                               pN=np.full(Y.shape, np.nan), pD=np.full(Y.shape, np.nan))
                for remap, e in est.items():
                    m = _remap_metrics(rel["T"], rel["N"], rel["K"], rel["F"], **e, k_hot=k_hot)
                    row = {"rep": r, "partition": part, "policy": name, "remapping": remap}
                    row.update({f"k_{tg}": (k_best[tg] if remap.startswith("k-NN") else np.nan) for tg in REMAP_TARGETS})
                    row.update({key: float(np.nanmean(v)) for key, v in m.items()})
                    recs.append(row)
        print(f"remap rep {r + 1}/{reps} done")
    df = pd.DataFrame(recs)
    _write(df, "exp_remap_reps")
    metrics = ["mae_median_estimate", "mae_mean_estimate", "mse_mean_estimate", "coverage90", "nlpd",
               "topk_regret", "support_loss", "clipping_loss"]
    summ = []
    for (part, pol, remap), g in df.groupby(["partition", "policy", "remapping"]):
        row = {"partition": part, "policy": pol, "remapping": remap, "reps": len(g)}
        row.update({f"k_{tg}_median": float(g[f"k_{tg}"].median()) for tg in REMAP_TARGETS})
        for mtr in metrics:
            mean, lo, hi = _ci(g[mtr].to_numpy(), rng)
            row[mtr], row[mtr + "_lo"], row[mtr + "_hi"] = mean, lo, hi
        summ.append(row)
    _write(pd.DataFrame(summ), "exp_remap_summary")
    # Does metadata still help under each remapping? (paired by repetition)
    ben = []
    for (part, remap), g in df.groupby(["partition", "remapping"]):
        piv = g.pivot_table(index="rep", columns="policy", values=metrics)
        for ref in ("base (query 0.5, rest unused)", "query-only (full budget)"):
            if ("mae_median_estimate", ref) not in piv.columns or ("mae_median_estimate", "query 0.5 + continuous") not in piv.columns:
                continue
            row = {"partition": part, "remapping": remap, "comparison": f"continuous minus {ref}"}
            for mtr in metrics:
                mean, lo, hi = _ci((piv[(mtr, "query 0.5 + continuous")] - piv[(mtr, ref)]).to_numpy(), rng)
                row[mtr], row[mtr + "_lo"], row[mtr + "_hi"] = mean, lo, hi
            ben.append(row)
    _write(pd.DataFrame(ben), "exp_remap_metadata_benefit")


# =============================================================================
# Block size from measured spatial autocorrelation (item 7)
# =============================================================================
def _morans_i_by_lag(xy: np.ndarray, z: np.ndarray, max_lag: int, n_perm: int, rng):
    """Moran's I at each Chebyshev lag d (weights 1 for pairs exactly d apart), with
    two-sided permutation p-values."""
    z = z - z.mean()
    D = np.max(np.abs(xy[:, None, :] - xy[None, :, :]), axis=2)
    n, ss = len(z), float(z @ z)
    rows = []
    for d in range(1, max_lag + 1):
        Wd = (D == d).astype(float)
        S0 = Wd.sum()
        if S0 == 0 or ss == 0:
            continue
        # elementwise sum instead of a BLAS matrix product (avoids spurious macOS warnings)
        stat = lambda v: (n / S0) * float(np.sum(Wd * np.outer(v, v))) / ss
        obs = stat(z)
        perm = np.array([stat(rng.permutation(z)) for _ in range(n_perm)])
        p = (1 + np.sum(np.abs(perm - perm.mean()) >= abs(obs - perm.mean()))) / (n_perm + 1)
        rows.append({"lag_cells": d, "morans_I": obs, "expected_under_null": -1.0 / (n - 1),
                     "perm_p_two_sided": float(p), "pairs": int(S0 / 2)})
    return rows


def _validation_blocks(n_blocks: int, shares=R.SPLIT_SHARES) -> int:
    sizes = [max(1, int(round(sh * n_blocks))) for sh in shares[:-1]]
    return n_blocks - sum(sizes)


def feasible_block_sides(candidates=(2, 4, 5, 10), min_val_blocks: int = 4):
    """Block sides whose validation partitions keep >= min_val_blocks blocks, both in the
    SF->Rome gate (all blocks split 50/25/25) and in the in-domain gate (the blocks left
    after holding out one of CROSSFIT_FOLDS folds, split 50/25/25). With m blocks a
    bootstrap has only C(2m-1, m) distinct resamples (1, 3, 10, 35 for m = 1..4), so
    m >= 4 is required for a non-degenerate interval."""
    ok = []
    for b in candidates:
        n = (GRID // b) ** 2
        rest = n - int(np.ceil(n / R.CROSSFIT_FOLDS))           # the largest held-out fold
        if _validation_blocks(n) >= min_val_blocks and _validation_blocks(rest) >= min_val_blocks:
            ok.append(b)
    return ok


def _cell_decision_errors(sim, task: str) -> np.ndarray:
    """Per-trial, per-cell cost of the Bayes decision for one binary task."""
    if task == "support":
        n_req = _nreq(sim["F"], R.SUPPORT_SHARE_PRIMARY)
        p = 1.0 - norm.cdf((n_req - 0.5 - sim["mN"]) / np.sqrt(np.maximum(sim["vN"], 1e-12)))
        truth, cfp, cfn = sim["N"] >= n_req, R.SUPPORT_COST_FP, R.SUPPORT_COST_FN
    else:
        p = norm.cdf(sim["mD"] / np.sqrt(np.maximum(sim["vD"], 1e-12)))
        truth, cfp, cfn = sim["K"] > R.CLIPPING_TAU * sim["N"], R.CLIPPING_COST_FP, R.CLIPPING_COST_FN
    cert = p >= cfp / (cfp + cfn)
    return cfp * (cert & ~truth) + cfn * (~cert & truth)


def _dependence_range(rows, alpha: float = 0.05) -> int:
    """Largest lag with significant POSITIVE autocorrelation (0 if none). Negative values
    reflect large-scale contrast, not the local dependence that blocks must contain. Testing
    each lag at alpha errs toward larger blocks, the conservative direction."""
    sig = [r["lag_cells"] for r in rows
           if r["perm_p_two_sided"] <= alpha and r["morans_I"] > r["expected_under_null"]]
    return max(sig) if sig else 0


def cmd_block_size(a):
    """Measure the spatial dependence of each task's per-cell paired loss difference on SF
    (metadata vs. full-budget query), after removing the public regime means (blocking cannot
    remove a city-wide trend, and the analyst conditions on regime). Blocks must exceed the
    dependence range (Roberts et al. 2017): the side is the smallest candidate larger than the
    largest range over the tasks, capped at the largest side that leaves >= 4 validation blocks
    in both gates (a computational safeguard, not a validity guarantee)."""
    rng = np.random.default_rng(SEED + 13)
    sf = sf_cells(a.sf)
    set_support_thresholds(sf)
    # Full trial count: Monte Carlo noise in the per-cell differences hides autocorrelation,
    # which would bias the rule toward blocks that are too small.
    nt = _trials()
    mq = A.build_models(sf, MECH, R.QUERY_BUDGET, P.RANDOM_SEED)
    mB = A.build_models(sf, MECH, R.TOTAL_BUDGET, P.RANDOM_SEED)
    cont = A.allocations_from(mq, MECH, R.METADATA_BUDGET, R.QUERY_BUDGET, "full_covariance")
    sq, sm = simulate(sf, mB, R.TOTAL_BUDGET, None, nt), simulate(sf, mq, R.QUERY_BUDGET, cont, nt)
    z_by_task = {"estimation": (np.abs(sm["mT"] - sm["T"]) - np.abs(sq["mT"] - sq["T"])).mean(axis=0),
                 "support": (_cell_decision_errors(sm, "support") - _cell_decision_errors(sq, "support")).mean(axis=0),
                 "clipping": (_cell_decision_errors(sm, "clipping") - _cell_decision_errors(sq, "clipping")).mean(axis=0)}
    regime = np.array([P.assign_tier_from_Y(c["T"]) for c in sf])                # public SF regime
    xy = np.array([[c["x"], c["y"]] for c in sf], float)
    per_task = {}
    for task, z in z_by_task.items():
        resid = z.astype(float).copy()
        for t in np.unique(regime):
            resid[regime == t] -= z[regime == t].mean()
        if np.allclose(resid, 0):
            per_task[task] = {"range": 0, "correlogram": [], "note": "no variation"}
            continue
        rows = _morans_i_by_lag(xy, resid, max_lag=10, n_perm=199 if SMOKE else 999, rng=rng)
        per_task[task] = {"range": _dependence_range(rows), "correlogram": rows}
    L = max(v["range"] for v in per_task.values())
    candidates = (2, 4, 5, 10)
    feasible = feasible_block_sides(candidates)
    wanted = next((b for b in candidates if b > L), max(candidates))
    block = max(b for b in feasible if b <= wanted) if any(b <= wanted for b in feasible) else min(feasible)
    exceeds = wanted > max(feasible)
    rec = {"recommended_block": int(block), "dependence_range_cells": int(L),
           "range_by_task": {t: v["range"] for t, v in per_task.items()},
           "block_wanted_by_dependence": int(wanted), "feasible_block_sides": feasible,
           "dependence_range_exceeds_feasible_blocks": bool(exceeds),
           "alternative_block_for_sensitivity": int(next(b for b in feasible if b != block)),
           "rule": "per task: largest lag with significant positive Moran's I after removing regime means; "
                   "block = smallest candidate larger than the largest range; capped at the largest side "
                   "leaving >= 4 validation blocks in both gates",
           "trials": nt, "correlograms": {t: v["correlogram"] for t, v in per_task.items()}}
    p = OUT / f"exp_block_size_{MECH}.json"
    p.write_text(json.dumps(rec, indent=2, default=float))
    print(json.dumps({k: v for k, v in rec.items() if k != "correlograms"}, indent=2)); print(f"-> {p}")

# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["tasks", "fields", "clipping-bias", "gate",
                                        "heldout-calibration", "worked-example", "transfer-decomposition",
                                        "sensitivity-values", "sensitivity-setting", "sensitivity-collect",
                                        "block-size", "remap", "gate-indomain", "situations"])
    ap.add_argument("--rome", default=P.ROME_PATH)
    ap.add_argument("--sf", default=P.SF_PATH)
    a = ap.parse_args()
    {"tasks": cmd_tasks, "fields": cmd_fields, "clipping-bias": cmd_clipping_bias, "gate": cmd_gate,
     "heldout-calibration": cmd_heldout_calibration, "worked-example": cmd_worked_example,
     "transfer-decomposition": cmd_transfer_decomposition, "sensitivity-values": cmd_sensitivity_values,
     "sensitivity-setting": cmd_sensitivity_setting, "sensitivity-collect": cmd_sensitivity_collect,
     "block-size": cmd_block_size, "remap": cmd_remap, "gate-indomain": cmd_gate_indomain,
     "situations": cmd_situations}[a.command](a)


if __name__ == "__main__":
    main()
