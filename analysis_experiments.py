"""Analysis experiments for the metadata-release framework.

Every subcommand writes exp_<name>_<mechanism>.csv to $DP_RESULTS_DIR (default
evaluation_results/). Mechanism is taken from
$DP_MECHANISM exactly as in dp_metadata_pipeline.py.

Subcommands (paper location in brackets):
  contrib-summary   Per-city contribution statistics (contributions per taxi-cell, share
                    clipped, entities per cell). Diagnostic for SF/Rome semantics. [Sec 6.1]
  kappa             Link ratios kappa_i, residual margins, and the exact modeled
                    single-field and joint precision trade-off vs. the query. [Table kappa]
  link-shift        Realized SF->Rome innovation bias of group count / clipping
                    count in the SD units of the mismatch stress test. [RQ4, Fig 4 marker]
  in-domain         SF->Rome vs cross-fitted Rome->Rome analyst models on identical
                    noise draws: base, isolated fields, deployed joint release. [Table in-domain]
  exact-laplace     Exact Laplace-likelihood posterior vs matched-variance Gaussian
                    under an identical structural analyst model. [RQ4] (Laplace only)
  validation-guard  Validation-constrained release: calibrate on SF-A, validate on
                    SF-B, deploy on Rome, repeated over SF splits. [RQ4]
  certificate       Concave-surrogate optimality certificate for the CI allocation. [App G]
                    (Laplace only)
  fixed-allocation  Continuous vs fixed-cost knapsack allocation (same objective and analyst
                    model), SF->Rome and cross-fitted Rome->Rome, vs base-at-0.5 and all-query.
  residual-bootstrap Cluster-bootstrap (over SF cells) CIs for residual correlations. [App G]

Use DP_METADATA_SMOKE=1 for a fast end-to-end check (few trials, few folds/splits).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

import dp_metadata_pipeline as P

OUT = Path(os.environ.get("DP_RESULTS_DIR", "evaluation_results"))
OUT.mkdir(parents=True, exist_ok=True)
MECH = P.MECHANISM
SMOKE = os.environ.get("DP_METADATA_SMOKE", "0") == "1"
SEED = P.RANDOM_SEED + 4242
GRID_SIZE = 20
Z90 = float(norm.ppf(0.95))
DELTAS = np.array([P.SENSITIVITY[f] for f in P.PAID_FIELDS], dtype=float)
FIELD_IDX = {f: i for i, f in enumerate(P.PAID_FIELDS)}


def _t(n_full: int, n_smoke: int = 2) -> int:
    return n_smoke if SMOKE else n_full


def _write(df: pd.DataFrame, stem: str) -> Path:
    path = OUT / f"{stem}_{MECH}.csv"
    df.to_csv(path, index=False)
    print(f"\n[{stem}] -> {path}")
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print(df.to_string(index=False))
    return path


# -----------------------------------------------------------------------------
# Cells and calibration helpers
# -----------------------------------------------------------------------------
def rome_cells(filepath: str, grid_size: int = GRID_SIZE) -> List[dict]:
    gd, ct = P.preprocess_data(filepath, grid_size)
    cells = []
    for i, row in ct.reset_index(drop=True).iterrows():
        cd = gd[(gd.cell_x == row.cell_x) & (gd.cell_y == row.cell_y)][["pings"]].reset_index(drop=True)
        cells.append(_cell_record(i, cd, row.evaluation_stratum))
    return cells


def sf_cells(filepath: str, grid_size: int = GRID_SIZE) -> List[dict]:
    raw = P.public_calibration_cells(filepath) if grid_size == GRID_SIZE else P.load_sf_cells(filepath, grid_size)
    return [_cell_record(i, cd.reset_index(drop=True), "SF") for i, cd in enumerate(raw)]


def _cell_record(idx: int, cd: pd.DataFrame, stratum: str) -> dict:
    p = cd["pings"].to_numpy(dtype=float)
    return {
        "idx": int(idx),
        "cd": cd,
        "T": float(np.clip(p, 0.0, P.C).sum()),
        "T_raw": float(p.sum()),
        "stratum": stratum,
    }


def build_models(cells: Sequence[dict], mechanism: str, query_budget: float, seed: int,
                 target: str = "T"):
    """Same fit as P.build_public_calibration_models, optionally with target T_raw."""
    frames = [c["cd"] for c in cells]
    rows = P.simulate_public_calibration_rows(frames, mechanism, query_budget,
                                              P.CALIBRATION_DRAWS_PER_CELL, seed)
    if target == "T_raw":
        traw = np.array([c["T_raw"] for c in cells])
        rows = rows.copy()
        rows["T"] = traw[rows["cell_idx"].to_numpy()]
    elif target != "T":
        raise ValueError(target)
    fields = P.PAID_FIELDS
    global_model = P._fit_linear_conditional_model(rows, fields)
    tier_models = {}
    min_rows = max(30, 4 * (len(fields) + 1))
    for tier in P.TIERS:
        sub = rows[rows["tier"] == tier]
        tier_models[tier] = P._fit_linear_conditional_model(sub, fields) if len(sub) >= min_rows else global_model
    return {"global": global_model, "tiers": tier_models, "rows": rows}


def allocations_from(models, mechanism: str, meta_budget: float, query_budget: float,
                     allocation_model: Optional[str] = None):
    """allocation_model None -> follow DP_ALLOCATION (continuous or knapsack)."""
    if meta_budget <= 1e-12:
        return {t: {f: 0.0 for f in P.PAID_FIELDS} for t in P.TIERS}
    return P.tier_allocations(mechanism, [], meta_budget, query_budget,
                              allocation_model=allocation_model, calibration_models=models)


def tier_moments(models, tier):
    S = models["tiers"][tier].covariance
    return float(S[0, 0]), np.asarray(S[1:, 0], float), np.asarray(S[1:, 1:], float)


# -----------------------------------------------------------------------------
# Generic evaluator (common random numbers across calibrations)
# -----------------------------------------------------------------------------
def evaluate(cells: Sequence[dict], models, mechanism: str, query_budget: float,
             release: str, allocations=None, meta_budget: float = 0.0,
             n_trials: int = 30, seed: int = SEED, target: str = "T") -> pd.DataFrame:
    """release: 'base' | 'joint' | a paid field name (isolated release with meta_budget).

    Base-query and metadata noise are seeded by (seed, cell idx, trial), so two
    calls with the same seed but different `models` see identical releases.
    """
    rows = []
    for c in cells:
        truth = c[target]
        for trial in range(n_trials):
            base_rng = np.random.default_rng(np.random.SeedSequence([seed, c["idx"], trial, 1]))
            meta_rng = np.random.default_rng(np.random.SeedSequence([seed, c["idx"], trial, 2]))
            _, Y, nu = P.run_base_mechanism(c["cd"], mechanism, query_budget, base_rng)
            tier = P.assign_tier_from_Y(Y)
            if release == "base":
                budgets = {}
            elif release == "joint":
                budgets = dict(allocations[tier])
            else:
                budgets = {release: meta_budget}
            traces = P.generate_metadata(c["cd"], c["T"], Y, nu, mechanism, budgets, meta_rng) if budgets else {}
            s = P.posterior_summary(Y, traces, budgets, models, mechanism)
            m, v = s["mean_post"], s["var_post"]
            err = m - truth
            rows.append({
                "cell_idx": c["idx"], "trial": trial, "stratum": c["stratum"], "tier": tier,
                "truth": truth, "mean": m, "var": v, "signed_err": err,
                "abs_err": abs(err), "sq_err": err * err,
                "covered": float(abs(err) <= Z90 * np.sqrt(v)),
                "nlpd": 0.5 * (np.log(2 * np.pi * max(v, 1e-12)) + err * err / max(v, 1e-12)),
                "utility": s["utility"],
            })
    return pd.DataFrame(rows)


def summarize(ev: pd.DataFrame, by_stratum: bool = True) -> pd.DataFrame:
    def one(g, name):
        per_cell_bias = g.groupby("cell_idx").signed_err.mean().abs()
        return {
            "stratum": name, "n_cells": int(g.cell_idx.nunique()),
            "MAE": g.abs_err.mean(), "RMSE2": g.sq_err.mean(),
            "modeled_var": g["var"].mean(),
            "RMSE2_over_modeled_var": g.sq_err.mean() / max(g["var"].mean(), 1e-12),
            "coverage90": g.covered.mean(), "NLPD": g.nlpd.mean(),
            "mean_post_sd": np.sqrt(g["var"]).mean(), "mean_abs_cell_bias": per_cell_bias.mean(),
            "info_utility": g.utility.mean(),
        }
    out = [one(ev, "Global")]
    if by_stratum:
        out += [one(g, s) for s, g in ev.groupby("stratum")]
    return pd.DataFrame(out)


# -----------------------------------------------------------------------------
# 0. Contribution semantics
# -----------------------------------------------------------------------------
def cmd_contrib_summary(a):
    recs = []
    for city, cells in [("SF", sf_cells(a.sf)), ("Rome", rome_cells(a.rome))]:
        p = np.concatenate([c["cd"]["pings"].to_numpy(float) for c in cells])
        n = np.array([len(c["cd"]) for c in cells])
        T = np.array([c["T"] for c in cells])
        recs.append({
            "city": city, "occupied_cells": len(cells), "entity_cell_records": len(p),
            "mean_entities_per_cell": n.mean(), "median_entities_per_cell": np.median(n),
            "contrib_p25": np.percentile(p, 25), "contrib_median": np.median(p),
            "contrib_p75": np.percentile(p, 75), "contrib_p95": np.percentile(p, 95),
            "share_contrib_gt_C": (p > P.C).mean(),
            "mean_clipped_contrib": np.clip(p, 0, P.C).mean(),
            "mean_T_over_entities": (T / np.maximum(n, 1)).mean(),
            "mean_T": T.mean(), "max_T": T.max(),
        })
    _write(pd.DataFrame(recs), "exp_contrib_summary")


# -----------------------------------------------------------------------------
# 1. kappa / modeled trade-off
# -----------------------------------------------------------------------------
def _qprec(eps: float, mechanism: str) -> float:
    return 0.0 if eps <= P.ALLOCATION_EPS else 1.0 / P.query_noise_variance(mechanism, eps)


def _joint_meta_precision(b, beta, R, mechanism):
    """Fisher information about T from active metadata: beta_S^T (R_S + D_S)^-1 beta_S."""
    act = np.flatnonzero(np.asarray(b) > P.ALLOCATION_EPS)
    if act.size == 0:
        return 0.0
    D = np.diag([P.field_noise_variance(DELTAS[i], b[i], mechanism) for i in act])
    A = P._nearest_psd(R[np.ix_(act, act)]) + D
    return float(beta[act] @ np.linalg.solve(A, beta[act]))


def _best_joint_precision(eps_m, beta, R, mechanism):
    k = len(beta)
    starts = [np.full(k, eps_m / k)] + [np.eye(k)[i] * eps_m for i in range(k)]
    best = max(_joint_meta_precision(x, beta, R, mechanism) for x in starts)
    cons = [{"type": "ineq", "fun": lambda x: eps_m - x.sum()}]
    for x0 in starts:
        res = minimize(lambda x: -_joint_meta_precision(x, beta, R, mechanism), x0, method="SLSQP",
                       bounds=[(0, eps_m)] * k, constraints=cons, options={"maxiter": 500, "ftol": 1e-12})
        if np.all(np.isfinite(res.x)):
            x = P._project_budget(res.x, eps_m)
            best = max(best, _joint_meta_precision(x, beta, R, mechanism))
    return best


def cmd_kappa(a):
    B = a.total_budget
    if a.calibration_city == "sf":
        cal = sf_cells(a.sf)
    else:
        sf_cells(a.sf)          # regime cutoffs come from the public source for every evaluation
        cal = rome_cells(a.rome)
    models = build_models(cal, MECH, a.query_budget, P.RANDOM_SEED)
    grid = np.round(np.arange(0.05, B + 1e-9, 0.05), 10)
    full_prec = _qprec(B, MECH)
    recs = []
    for tier in P.TIERS:
        V, c, W = tier_moments(models, tier)
        beta, r = P.compute_link_parameters(c, W, V)
        R = P.residual_covariance(c, W, V)
        lost = np.array([full_prec - _qprec(B - e, MECH) for e in grid])
        for f in ("tau_group_count", "tau_count"):
            i = FIELD_IDX[f]
            kap = abs(beta[i]) * P.C / DELTAS[i]
            gain = np.array([beta[i] ** 2 / (r[i] + P.field_noise_variance(DELTAS[i], e, MECH)) for e in grid])
            net = gain - lost
            rec = {"tier": tier, "field": f, "beta": beta[i], "residual_var": r[i], "kappa": kap,
                   "max_net_precision_gain": net.max(), "argmax_eps_meta": grid[net.argmax()],
                   "any_split_beats_all_query": bool(net.max() > 0)}
            if MECH == "laplace":
                estar = 2 * B / (1 + kap ** 2)
                ell = estar * (2 * B - estar) / (2 * P.C ** 2)
                rec["laplace_residual_margin"] = (beta[i] ** 2 / r[i] - ell) if (kap > 1 and r[i] > 0) else np.nan
            recs.append(rec)
        jnet = np.array([_best_joint_precision(e, beta, R, MECH) for e in grid]) - lost
        recs.append({"tier": tier, "field": "JOINT(all paid, full cov)", "max_net_precision_gain": jnet.max(),
                     "argmax_eps_meta": grid[jnet.argmax()], "any_split_beats_all_query": bool(jnet.max() > 0),
                     "all_query_precision": full_prec})
    df = pd.DataFrame(recs)
    df.insert(0, "calibration_city", a.calibration_city)
    _write(df, "exp_kappa" if a.calibration_city == "sf" else "exp_kappa_romefit")


# -----------------------------------------------------------------------------
# 2. Realized link shift
# -----------------------------------------------------------------------------
def cmd_link_shift(a):
    q, em = a.query_budget, a.total_budget - a.query_budget
    sf_m = build_models(sf_cells(a.sf), MECH, q, P.RANDOM_SEED)
    rome = rome_cells(a.rome)
    rome_rows = build_models(rome, MECH, q, P.RANDOM_SEED + 1)["rows"]
    recs = []
    for tier in list(P.TIERS) + ["All"]:
        sub = rome_rows if tier == "All" else rome_rows[rome_rows.tier == tier]
        if len(sub) == 0:
            continue
        for f in ("tau_group_count", "tau_count"):
            i = FIELD_IDX[f]
            innov, sds = [], []
            for _, row in sub.iterrows():
                mdl = P.model_for_Y(sf_m, row.Y)
                mu_T, mu_G, V, c, W = mdl.moments(row.Y)
                beta, r = P.compute_link_parameters(c, W, V)
                innov.append(row[f] - mu_G[i])
                sds.append(np.sqrt(r[i] + P.field_noise_variance(DELTAS[i], em, MECH)))
            innov, sds = np.array(innov), np.array(sds)
            recs.append({"tier": tier, "field": f, "rome_rows": len(sub),
                         "mean_innovation": innov.mean(), "sd_unit_SD_K_given_T": sds.mean(),
                         "shift_in_SD_units": (innov / sds).mean(),
                         "abs_shift_in_SD_units": np.abs(innov / sds).mean()})
        tin = np.array([row["T"] - P.model_for_Y(sf_m, row.Y).moments(row.Y)[0] for _, row in sub.iterrows()])
        Vs = np.array([P.model_for_Y(sf_m, row.Y).moments(row.Y)[2] for _, row in sub.iterrows()])
        recs.append({"tier": tier, "field": "T (base model)", "rome_rows": len(sub),
                     "mean_innovation": tin.mean(), "sd_unit_SD_K_given_T": np.sqrt(Vs).mean(),
                     "shift_in_SD_units": (tin / np.sqrt(Vs)).mean(),
                     "abs_shift_in_SD_units": np.abs(tin / np.sqrt(Vs)).mean()})
    _write(pd.DataFrame(recs), "exp_link_shift")


# -----------------------------------------------------------------------------
# 3. In-domain calibration control (cross-fitted)
# -----------------------------------------------------------------------------
def cmd_in_domain(a):
    q, em = a.query_budget, a.total_budget - a.query_budget
    n_trials, k = _t(a.trials, 2), (2 if SMOKE else a.folds)
    rome = rome_cells(a.rome)
    sf_m = build_models(sf_cells(a.sf), MECH, q, P.RANDOM_SEED)
    sf_alloc = allocations_from(sf_m, MECH, em, q)
    folds = np.random.default_rng(SEED).permutation(len(rome)) % k
    releases = ["base", "tau_group_count", "tau_count", "joint"]
    evs = {("SF->Rome", r): [] for r in releases}
    evs.update({("Rome->Rome (cross-fit)", r): [] for r in releases})
    for fold in range(k):
        test = [c for c, f in zip(rome, folds) if f == fold]
        train = [c for c, f in zip(rome, folds) if f != fold]
        rm = build_models(train, MECH, q, P.RANDOM_SEED + 100 + fold)
        r_alloc = allocations_from(rm, MECH, em, q)
        for rel in releases:
            for label, mdl, al in [("SF->Rome", sf_m, sf_alloc), ("Rome->Rome (cross-fit)", rm, r_alloc)]:
                evs[(label, rel)].append(evaluate(test, mdl, MECH, q, rel, al, em, n_trials, SEED + 7))
        print(f"fold {fold + 1}/{k} done")
    out = []
    for (label, rel), parts in evs.items():
        s = summarize(pd.concat(parts, ignore_index=True))
        s.insert(0, "release", rel)
        s.insert(0, "calibration", label)
        out.append(s)
    _write(pd.concat(out, ignore_index=True), "exp_in_domain")


# -----------------------------------------------------------------------------
# 4. Exact Laplace posterior vs matched-variance Gaussian (structural analyst)
# -----------------------------------------------------------------------------
def _log_laplace(x, b):
    return -np.log(2 * b) - np.abs(x) / b


def _log_lap_conv_gauss(x, b, s):
    """log density of Laplace(0,b) + N(0,s^2) at x (exponentially modified form)."""
    s2 = s * s
    base = s2 / (2 * b * b) - np.log(2 * b)
    t1 = -x / b + norm.logcdf((x - s2 / b) / s)
    t2 = x / b + norm.logcdf((-x - s2 / b) / s)
    return base + np.logaddexp(t1, t2)


def _grid_posterior(logpost, grid, truth):
    lp = logpost - logpost.max(axis=-1, keepdims=True)
    w = np.exp(lp)
    dx = grid[1] - grid[0]
    w /= w.sum(axis=-1, keepdims=True)
    mean = (w * grid).sum(-1)
    cdf = np.cumsum(w, -1)
    lo = grid[np.argmax(cdf >= 0.05, axis=-1)]
    hi = grid[np.argmax(cdf >= 0.95, axis=-1)]
    j = np.clip(np.searchsorted(grid, truth), 0, len(grid) - 1)
    dens = w[np.arange(w.shape[0]), j] / dx
    return mean, lo, hi, -np.log(np.maximum(dens, 1e-300))


def cmd_exact_laplace(a):
    if MECH != "laplace":
        raise SystemExit("exact-laplace applies to DP_MECHANISM=laplace only")
    q, em = a.query_budget, a.total_budget - a.query_budget
    sf = sf_cells(a.sf)
    rome = rome_cells(a.rome)
    Tsf = np.array([c["T"] for c in sf])
    Gsf = np.array([float(len(c["cd"])) for c in sf])
    mu0, V0 = Tsf.mean(), Tsf.var(ddof=1)
    X = np.column_stack([np.ones_like(Tsf), Tsf])
    (a0, b1), *_ = np.linalg.lstsq(X, Gsf, rcond=None)
    r = float(np.var(Gsf - (a0 + b1 * Tsf), ddof=2))
    bq, bm = P.C / q, 1.0 / em
    hi = max(Tsf.max(), max(c["T"] for c in rome)) * 1.3 + 20 * bq
    grid = np.linspace(0.0, hi, a.grid_points)
    logprior = -0.5 * (grid - mu0) ** 2 / V0
    n_trials = _t(a.trials, 3)
    recs = []
    for c in rome:
        rng = np.random.default_rng(np.random.SeedSequence([SEED, c["idx"], 99]))
        Y = c["T"] + rng.laplace(0, bq, n_trials)
        K = len(c["cd"]) + rng.laplace(0, bm, n_trials)
        Yd = Y[:, None] - grid[None, :]
        Kd = K[:, None] - (a0 + b1 * grid)[None, :]
        variants = {
            "base / Gaussian approx": logprior - 0.5 * Yd ** 2 / (2 * bq ** 2),
            "base / exact Laplace": logprior + _log_laplace(Yd, bq),
            "group / Gaussian approx": logprior - 0.5 * Yd ** 2 / (2 * bq ** 2) - 0.5 * Kd ** 2 / (r + 2 * bm ** 2),
            "group / exact Laplace": logprior + _log_laplace(Yd, bq) + _log_lap_conv_gauss(Kd, bm, np.sqrt(r)),
        }
        for name, lp in variants.items():
            mean, lo, hi_, nl = _grid_posterior(lp, grid, np.full(n_trials, c["T"]))
            for t in range(n_trials):
                recs.append({"variant": name, "cell_idx": c["idx"], "stratum": c["stratum"],
                             "abs_err": abs(mean[t] - c["T"]),
                             "covered": float(lo[t] <= c["T"] <= hi_[t]), "nlpd": nl[t]})
    ev = pd.DataFrame(recs)
    out = ev.groupby("variant", as_index=False).agg(MAE=("abs_err", "mean"), coverage90=("covered", "mean"),
                                                   NLPD=("nlpd", "mean"), events=("covered", "size"))
    out["note"] = (f"structural analyst: T~N({mu0:.2f},{V0:.2f}) from SF; "
                   f"G=a+bT+e, a={a0:.3f}, b={b1:.4f}, r={r:.3f} from SF; equal-tailed 90% intervals on grid")
    _write(out, "exp_exact_laplace")


# -----------------------------------------------------------------------------
# 5. Validation-constrained release
# -----------------------------------------------------------------------------
def cmd_validation_guard(a):
    B = a.total_budget
    qs = [0.5, 1.0, B] if SMOKE else [round(x, 10) for x in np.arange(0.1, B + 1e-9, 0.1)]
    sf, rome = sf_cells(a.sf), rome_cells(a.rome)
    n_val, n_test = _t(a.val_trials, 2), _t(a.trials, 2)
    recs = []
    for split in range(1 if SMOKE else a.splits):
        perm = np.random.default_rng(SEED + split).permutation(len(sf))
        cal = [sf[i] for i in perm[: len(sf) // 2]]
        val = [sf[i] for i in perm[len(sf) // 2:]]
        for q in qs:
            em = B - q
            m = build_models(cal, MECH, q, P.RANDOM_SEED + split)
            al = allocations_from(m, MECH, em, q)
            rel = "joint" if em > 1e-12 else "base"
            sv = summarize(evaluate(val, m, MECH, q, rel, al, em, n_val, SEED + 11), False).iloc[0]
            st = summarize(evaluate(rome, m, MECH, q, rel, al, em, n_test, SEED + 13), False).iloc[0]
            recs.append({"split": split, "query_budget": q, "metadata_budget": em,
                         **{f"val_{k}": sv[k] for k in ("MAE", "NLPD", "coverage90", "info_utility")},
                         **{f"rome_{k}": st[k] for k in ("MAE", "NLPD", "coverage90", "info_utility")}})
            print(f"split {split} q={q:.1f} done")
    df = pd.DataFrame(recs)
    _write(df, "exp_validation_guard_grid")
    choices = []
    for split, g in df.groupby("split"):
        bq = g[np.isclose(g.query_budget, B)].iloc[0]
        cand = g[g.metadata_budget > 1e-12]
        ok = cand[(cand.val_MAE <= (1 + a.tau_mae) * bq.val_MAE)
                  & (cand.val_NLPD <= bq.val_NLPD + a.tau_nlpd)
                  & ((cand.val_coverage90 - 0.90).abs() <= a.tau_cov)]
        pick = ok.loc[ok.val_info_utility.idxmax()] if len(ok) else bq
        # Would the same thresholds, applied to Rome outcomes, have admitted the pick?
        rome_ok = bool(np.isclose(pick.query_budget, B)) or bool(
            (pick.rome_MAE <= (1 + a.tau_mae) * bq.rome_MAE)
            and (pick.rome_NLPD <= bq.rome_NLPD + a.tau_nlpd)
            and (abs(pick.rome_coverage90 - 0.90) <= a.tau_cov))
        choices.append({"split": split, "n_admitted_on_SF_val": len(ok),
                        "admitted_query_budgets": ";".join(f"{x:.1f}" for x in ok.query_budget),
                        "chosen_query_budget": pick.query_budget, "abstained": len(ok) == 0,
                        "rome_MAE": pick.rome_MAE, "rome_NLPD": pick.rome_NLPD,
                        "rome_coverage90": pick.rome_coverage90,
                        "allquery_rome_MAE": bq.rome_MAE, "allquery_rome_coverage90": bq.rome_coverage90,
                        "choice_passes_guard_on_Rome": rome_ok})
    _write(pd.DataFrame(choices), "exp_validation_guard_choices")


# -----------------------------------------------------------------------------
# 7. Concave-surrogate certificate (Laplace CI objective)
# -----------------------------------------------------------------------------
def _phi_bar(e, beta, r, d, em):
    if r > 0 and em > np.sqrt(2) * d / np.sqrt(r):
        t = np.sqrt(2) * d / np.sqrt(r)
        return beta ** 2 / (2 * np.sqrt(2 * d * d * r)) * e if e <= t else beta ** 2 / (r + 2 * d * d / e ** 2)
    return beta ** 2 * em / (r * em ** 2 + 2 * d * d) * e


def cmd_certificate(a):
    if MECH != "laplace":
        raise SystemExit("certificate applies to DP_MECHANISM=laplace only")
    q, em = a.query_budget, a.total_budget - a.query_budget
    models = build_models(sf_cells(a.sf), MECH, q, P.RANDOM_SEED)
    recs = []
    for tier in P.TIERS:
        V, c, W = tier_moments(models, tier)
        beta, r = P.compute_link_parameters(c, W, V)
        b_ci = P.optimize_allocation_ci(c, W, V, DELTAS, em, MECH)
        u_ci = P.U_conditional_independence(b_ci, beta, r, DELTAS, V, MECH)

        def ubar(x):
            s = sum(_phi_bar(max(x[i], 0.0), beta[i], r[i], DELTAS[i], em) for i in range(len(x)))
            return V - 1.0 / (1.0 / V + s)
        k = len(beta)
        best = 0.0
        for x0 in [np.full(k, em / k)] + [np.eye(k)[i] * em for i in range(k)]:
            res = minimize(lambda x: -ubar(x), x0, method="SLSQP", bounds=[(0, em)] * k,
                           constraints=[{"type": "ineq", "fun": lambda x: em - x.sum()}],
                           options={"maxiter": 1000, "ftol": 1e-14})
            best = max(best, ubar(P._project_budget(res.x, em)), ubar(x0))
        recs.append({"tier": tier, "U_CI_at_SLSQP": u_ci, "max_Ubar_CI": best,
                     "certified_fraction": u_ci / best if best > 0 else np.nan,
                     **{f"ci_alloc_{f}": b_ci[i] for i, f in enumerate(P.PAID_FIELDS)}})
    _write(pd.DataFrame(recs), "exp_certificate")


# -----------------------------------------------------------------------------
# 8. Continuous vs fixed-cost (knapsack) allocation, head to head
# -----------------------------------------------------------------------------
def _subset_alloc(S) -> Dict[str, Dict[str, float]]:
    return {t: {f: (P.FIXED_COSTS[f] if f in S else 0.0) for f in P.PAID_FIELDS} for t in P.TIERS}


def cmd_fixed_allocation(a):
    """Same noise draws, same full-covariance analyst model; only the optimizer differs.
    Releases: base (query 0.5 only), all-query (query 1.5), continuous, knapsack
    (+ every feasible fixed subset with --all-subsets). Calibrations: SF->Rome and
    cross-fitted Rome->Rome."""
    from itertools import combinations
    q, B = a.query_budget, a.total_budget
    em = B - q
    n_trials, k = _t(a.trials, 2), (2 if SMOKE else a.folds)
    rome = rome_cells(a.rome)
    folds = np.random.default_rng(SEED).permutation(len(rome)) % k
    sf = sf_cells(a.sf)
    sf_q, sf_B = build_models(sf, MECH, q, P.RANDOM_SEED), build_models(sf, MECH, B, P.RANDOM_SEED)
    subsets = [S for r_ in range(1, len(P.PAID_FIELDS) + 1) for S in combinations(P.PAID_FIELDS, r_)
               if sum(P.FIXED_COSTS[f] for f in S) <= em + 1e-12]
    evs: Dict[tuple, list] = {}
    chosen = []

    def releases_for(models, label):
        kn = allocations_from(models, MECH, em, q, "knapsack")
        chosen.append({"calibration": label, **{t: "+".join(f.replace("tau_", "") for f in P.PAID_FIELDS
                                                             if kn[t][f] > 0) or "none" for t in P.TIERS}})
        rel = {"base (query 0.5 only)": ("base", None, q),
               "all-query (query 1.5)": ("base", None, B),
               "continuous": ("joint", allocations_from(models, MECH, em, q, "full_covariance"), q),
               "knapsack (fixed costs)": ("joint", kn, q)}
        if a.all_subsets:
            for S in subsets:
                lab = "fixed {" + "+".join(x.replace("tau_", "") for x in S) + "}"
                rel[lab] = ("joint", _subset_alloc(S), q)
        return rel

    for fold in range(k):
        test = [c for c, f in zip(rome, folds) if f == fold]
        train = [c for c, f in zip(rome, folds) if f != fold]
        rm_q = build_models(train, MECH, q, P.RANDOM_SEED + 100 + fold)
        rm_B = build_models(train, MECH, B, P.RANDOM_SEED + 100 + fold)
        for label, mq, mB in [("SF->Rome", sf_q, sf_B), ("Rome->Rome (cross-fit)", rm_q, rm_B)]:
            for rel, (kind, al, qb) in releases_for(mq, label).items():
                mdl = mB if qb == B else mq
                ev = evaluate(test, mdl, MECH, qb, kind, al, em if kind == "joint" else 0.0, n_trials, SEED + 7)
                evs.setdefault((label, rel), []).append(ev)
        print(f"fold {fold + 1}/{k} done")

    out = []
    for (label, rel), parts in evs.items():
        s_ = summarize(pd.concat(parts, ignore_index=True))
        s_.insert(0, "release", rel)
        s_.insert(0, "calibration", label)
        out.append(s_)
    df = pd.concat(out, ignore_index=True)
    for label in df.calibration.unique():
        for st in df.stratum.unique():
            m = (df.calibration == label) & (df.stratum == st)
            b05 = df[m & (df.release == "base (query 0.5 only)")].MAE.values
            bB = df[m & (df.release == "all-query (query 1.5)")].MAE.values
            if len(b05) and len(bB):
                df.loc[m, "MAE_change_vs_base_0.5_pct"] = 100 * (df.loc[m, "MAE"] / b05[0] - 1)
                df.loc[m, "MAE_change_vs_all_query_pct"] = 100 * (df.loc[m, "MAE"] / bB[0] - 1)
    _write(df, "exp_fixed_allocation")
    _write(pd.DataFrame(chosen).drop_duplicates(), "exp_fixed_allocation_knapsack_choices")

# -----------------------------------------------------------------------------
# 9. Cluster-bootstrap CIs for residual correlations (Appendix G)
# -----------------------------------------------------------------------------
def _resid_corr(model):
    S = model.covariance
    V, c, W = float(S[0, 0]), S[1:, 0], S[1:, 1:]
    R = P.residual_covariance(c, W, V)
    d = np.sqrt(np.maximum(np.diag(R), 1e-15))
    return R / np.outer(d, d)


def cmd_residual_bootstrap(a):
    """Resample SF CELLS with replacement (the 20 calibration draws per cell are not
    independent), refit each regime's analyst model, and report percentile CIs for every
    pairwise residual correlation and for the mean absolute off-diagonal correlation."""
    sf = sf_cells(a.sf)
    rows = build_models(sf, MECH, a.query_budget, P.RANDOM_SEED)["rows"]
    fields = P.PAID_FIELDS
    k = len(fields)
    iu = np.triu_indices(k, 1)
    pair_names = [f"{fields[i].replace('tau_', '')}~{fields[j].replace('tau_', '')}" for i, j in zip(*iu)]
    n_boot = 20 if SMOKE else a.boot
    rng = np.random.default_rng(SEED + 31)
    min_rows = max(30, 4 * (k + 1))
    recs = []
    for tier in P.TIERS:
        sub = rows[rows.tier == tier]
        model_used = tier
        if len(sub) < min_rows:  # mirror the pipeline: sparse regimes use the global fit
            sub, model_used = rows, "global (fallback)"
        cells = np.unique(sub.cell_idx.to_numpy())
        by_cell = {c_: g for c_, g in sub.groupby("cell_idx")}
        point = _resid_corr(P._fit_linear_conditional_model(sub, fields))
        draws = []
        for _ in range(n_boot):
            pick = rng.choice(cells, size=len(cells), replace=True)
            bs = pd.concat([by_cell[c_] for c_ in pick], ignore_index=True)
            if len(bs) < min_rows:
                continue
            try:
                draws.append(_resid_corr(P._fit_linear_conditional_model(bs, fields)))
            except Exception:
                continue
        draws = np.array(draws)
        for p_, (i, j) in enumerate(zip(*iu)):
            v = draws[:, i, j]
            recs.append({"tier": tier, "quantity": pair_names[p_], "point": point[i, j],
                         "ci_low": np.nanpercentile(v, 2.5), "ci_high": np.nanpercentile(v, 97.5),
                         "n_cells": len(cells), "n_boot_ok": len(draws), "model": model_used})
        mabs = np.array([np.nanmean(np.abs(D[iu])) for D in draws])
        recs.append({"tier": tier, "quantity": "mean |offdiag|", "point": np.nanmean(np.abs(point[iu])),
                     "ci_low": np.nanpercentile(mabs, 2.5), "ci_high": np.nanpercentile(mabs, 97.5),
                     "n_cells": len(cells), "n_boot_ok": len(draws), "model": model_used})
    _write(pd.DataFrame(recs), "exp_residual_bootstrap")

# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["contrib-summary", "kappa", "link-shift", "in-domain", "exact-laplace",
                                        "validation-guard", "certificate", "fixed-allocation",
                                        "residual-bootstrap"])
    ap.add_argument("--rome", default=P.ROME_PATH)
    ap.add_argument("--sf", default=P.SF_PATH)
    ap.add_argument("--total-budget", type=float, default=P.TOTAL_BUDGET)
    ap.add_argument("--query-budget", type=float, default=P.QUERY_BUDGET)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--val-trials", type=int, default=20)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--grid-points", type=int, default=4000)
    ap.add_argument("--tau-mae", type=float, default=0.05, help="relative MAE tolerance")
    ap.add_argument("--tau-nlpd", type=float, default=0.10)
    ap.add_argument("--tau-cov", type=float, default=0.05)
    ap.add_argument("--boot", type=int, default=1000, help="residual-bootstrap replicates")
    ap.add_argument("--all-subsets", action="store_true", help="fixed-allocation: also every feasible fixed subset")
    ap.add_argument("--calibration-city", choices=["sf", "rome"], default="sf",
                    help="kappa only: 'rome' fits on Rome cells (evaluation-only diagnostic)")
    a = ap.parse_args()
    {"contrib-summary": cmd_contrib_summary, "kappa": cmd_kappa, "link-shift": cmd_link_shift,
     "in-domain": cmd_in_domain, "exact-laplace": cmd_exact_laplace, "validation-guard": cmd_validation_guard,
     "certificate": cmd_certificate,
     "fixed-allocation": cmd_fixed_allocation, "residual-bootstrap": cmd_residual_bootstrap}[a.command](a)


if __name__ == "__main__":
    main()
