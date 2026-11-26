"""
Continuous privacy-budget allocation pipeline for continuous privacy-budget allocation for mechanism-level
metadata under Laplace/pure epsilon-DP and Gaussian/(epsilon,delta)-DP.

Core design decisions
--------------------------------------
1. Privacy unit / adjacency: each spatial cell is represented as one record per
   taxi/entity, namely that entity's number of pings in the cell. The base
   statistic sums entity contributions clipped to [0, C], so add/remove-one-
   entity sensitivity is C.
2. Allocation and analyst inference are calibrated only from public data.
3. The analyst posterior never uses the private exact number of taxis/entities.
4. The posterior model is the same full-covariance linear-Gaussian model used by
   the allocation theory. For Laplace metadata, the analyst model uses the
   variance-matched Gaussian approximation; the released mechanism itself is
   still exact Laplace and remains pure epsilon-DP.
5. Release-time adaptation depends only on the already released Y via a public
   tier map h(Y).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import os
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize, brentq
from scipy.special import log_ndtr
from scipy.stats import norm

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
OUTPUT_DIR = Path(os.environ.get("DP_RESULTS_DIR", "evaluation_results"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MECHANISM = os.environ.get("DP_MECHANISM", "gaussian").strip().lower()  # the paper uses the analytic Gaussian
if MECHANISM not in {"laplace", "gaussian"}:
    raise ValueError("DP_MECHANISM must be laplace or gaussian")

C = float(os.environ.get("DP_CLIP", "5.0"))  # clipping bound; override only for sensitivity runs

# Public calibration source.
#   gps   (default, primary analysis): raw Cabspotting GPS traces for SF; both cities use the
#         slot-based contribution unit, a fixed 21-day window, and public bounding boxes
#         (see mobility_data.py).
#   trips (incompatible-definition case): the trip-level SF file (one row per trip start)
#         with Rome contributions counted as raw GPS reports and data-quantile grid bounds.
CALIBRATION_SOURCE = os.environ.get("DP_CALIBRATION_SOURCE", "gps").strip().lower()
if CALIBRATION_SOURCE not in {"gps", "trips"}:
    raise ValueError("DP_CALIBRATION_SOURCE must be gps or trips")
def _first_existing(*paths):
    return next((q for q in paths if os.path.exists(q)), paths[0])


# Raw data locations (override with DP_SF_PATH / DP_ROME_PATH). SF: the folder extracted
# from cabspottingdata.tar.gz, under either name. Rome: the CRAWDAD file as downloaded.
SF_PATH = os.environ.get(
    "DP_SF_PATH",
    _first_existing("data/cabspotting", "data/cabspottingdata") if CALIBRATION_SOURCE == "gps" else "data/sf_dataset.csv",
)
ROME_PATH = os.environ.get("DP_ROME_PATH", _first_existing("data/taxi_february.txt", "data/tax.csv"))

# Budget allocation across metadata fields.
#   continuous (default): continuous optimization of the full-covariance objective.
#   knapsack: fixed per-field costs; choose the subset maximizing the SAME full-covariance
#             objective subject to the metadata budget. Only the optimizer differs.
ALLOCATION = os.environ.get("DP_ALLOCATION", "continuous").strip().lower()
if ALLOCATION not in {"continuous", "knapsack"}:
    raise ValueError("DP_ALLOCATION must be continuous or knapsack")
FIXED_COSTS = {"tau_sens": 0.6, "tau_count": 0.4, "tau_group_count": 0.3, "tau_row_contrib": 0.6}
# epsilon_total for both mechanisms. Overridable only for the sensitivity grid
# (run_sensitivity_grid.sh); the query keeps the reference share 1/3 = 0.5/1.5 so the
# grid isolates the total budget (the frontier studies the split separately).
TOTAL_BUDGET = float(os.environ.get("DP_TOTAL_EPS", "1.5"))
QUERY_BUDGET = TOTAL_BUDGET / 3.0  # epsilon_query (= 0.5 at the default 1.5)
REMAIN_BUDGET = TOTAL_BUDGET - QUERY_BUDGET
# Gaussian approximate-DP failure probability.  We split delta across the base
# query and metadata releases in the same proportions as epsilon, so basic
# composition gives sum epsilon_i <= TOTAL_BUDGET and sum delta_i <= DELTA_TOTAL.
DELTA_TOTAL = float(os.environ.get("DP_DELTA_TOTAL", "1e-5"))
ALLOCATION_EPS = 1e-8  # allocations below this are treated as omission
if not (0.0 < DELTA_TOTAL < 1.0):
    raise ValueError("DP_DELTA_TOTAL must lie in (0,1)")

RANDOM_SEED = 20260920
CALIBRATION_DRAWS_PER_CELL = 3 if os.environ.get("DP_METADATA_SMOKE", "0") == "1" else 20

# Regime cutoffs on the released Y. They are derived from the public source, never fixed by
# hand: the Dalenius-Hodges minimum-variance stratification rule (Dalenius & Hodges, JASA 1959;
# Cochran, Sampling Techniques, 1977, Sec. 5A.7) applied to the source's released Y, i.e.
# CALIBRATION_DRAWS_PER_CELL query releases per occupied source cell under the runtime
# mechanism, query budget, and public seed. Boundaries are where cumulative sqrt(frequency)
# reaches 1/3 and 2/3 of its total, on a histogram with the Freedman-Diaconis bin width
# 2 IQR n^(-1/3) (Freedman & Diaconis 1981). Because they are computed under the runtime
# configuration, every setting (budget, C, mechanism) gets its own cutoffs. They are set
# when the public source is loaded (load_sf_cells); assigning a regime before that raises.
# (Earlier versions used fixed cutoffs Y <= 30 and Y <= 200 from the original design, which
# had no basis; an ablation showed they affected the query-only analyst; CORRECTIONS.md #12.)
TIER_CUTOFFS = {"rural_max": float("nan"), "suburban_max": float("nan")}
TIERS = ("Rural", "Suburban", "Urban")
REGIME_RULE = "dalenius-hodges"


def dalenius_hodges_cutoffs(y: np.ndarray, strata: int = 3) -> List[float]:
    """Stratum boundaries by the cum-sqrt(f) rule on a Freedman-Diaconis histogram of y."""
    y = np.asarray(y, float)
    q25, q75 = np.quantile(y, [0.25, 0.75])
    h = 2.0 * (q75 - q25) * len(y) ** (-1.0 / 3.0)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Freedman-Diaconis bin width is not positive")
    edges = np.arange(y.min(), y.max() + h, h)
    f, edges = np.histogram(y, bins=edges)
    c = np.cumsum(np.sqrt(f))
    targets = c[-1] * np.arange(1, strata) / strata
    return [float(edges[int(np.searchsorted(c, t)) + 1]) for t in targets]


def source_released_Y(frames, mechanism: Optional[str] = None, query_budget: Optional[float] = None,
                      draws: Optional[int] = None, seed: Optional[int] = None) -> np.ndarray:
    """The public source's released Y: `draws` query releases per occupied source cell."""
    rng = np.random.default_rng(RANDOM_SEED if seed is None else seed)
    mech = mechanism or MECHANISM
    q = QUERY_BUDGET if query_budget is None else query_budget
    k = CALIBRATION_DRAWS_PER_CELL if draws is None else draws
    return np.array([run_base_mechanism(fr, mech, q, rng)[1]
                     for fr in frames if len(fr) > 0 for _ in range(k)], float)


def set_regime_cutoffs(frames, mechanism: Optional[str] = None, query_budget: Optional[float] = None) -> Dict[str, float]:
    """Derive the regime cutoffs from the public source and install them."""
    q1, q2 = dalenius_hodges_cutoffs(source_released_Y(frames, mechanism, query_budget))
    if not q1 < q2:
        raise ValueError(f"regime cutoffs must increase, got {q1}, {q2}")
    TIER_CUTOFFS.update({"rural_max": q1, "suburban_max": q2})
    return dict(TIER_CUTOFFS)

PAID_FIELDS = [
    "tau_sens",
    "tau_count",
    "tau_group_count",
    "tau_row_contrib",
]

SENSITIVITY = {
    "tau_sens": C,
    "tau_count": 1.0,
    "tau_group_count": 1.0,
    "tau_row_contrib": C,
}

# -----------------------------------------------------------------------------
# Mechanism primitives
# -----------------------------------------------------------------------------
def component_delta(
    epsilon: float,
    total_epsilon: float = TOTAL_BUDGET,
    delta_total: float = DELTA_TOTAL,
) -> float:
    """Public delta split used by the Gaussian approximate-DP instantiation.

    Each released component with epsilon allocation ``epsilon`` receives
    delta_i = delta_total * epsilon / total_epsilon.  Therefore, whenever the
    epsilon allocations sum to at most ``total_epsilon``, the corresponding
    deltas sum to at most ``delta_total``.  This keeps the continuous allocator
    one-dimensional while giving an explicit (epsilon_i, delta_i) guarantee to
    every Gaussian component.
    """
    e = max(float(epsilon), 0.0)
    E = float(total_epsilon)
    if E <= 0.0:
        raise ValueError("total_epsilon must be positive")
    return float(delta_total) * e / E


def _gaussian_privacy_delta(unit_sigma: float, epsilon: float) -> float:
    """Exact Gaussian-mechanism delta for sigma/Delta = unit_sigma.

    Uses the necessary-and-sufficient analytic Gaussian condition of
    Balle & Wang (ICML 2018):
      Phi(1/(2s)-eps*s) - exp(eps) Phi(-1/(2s)-eps*s).
    """
    s = float(unit_sigma)
    eps = float(epsilon)
    if s <= 0.0:
        return 1.0
    a = 1.0 / (2.0 * s) - eps * s
    b = -1.0 / (2.0 * s) - eps * s
    # Numerically stable form: delta = Phi(a) * (1 - exp(eps + log Phi(b) - log Phi(a))).
    # Direct subtraction of the two CDF terms cancels catastrophically when both are tiny.
    la, lb = float(log_ndtr(a)), float(log_ndtr(b))
    r = eps + lb - la
    if r >= 0.0:
        return 0.0
    return float(np.exp(la) * -np.expm1(r))


@lru_cache(maxsize=200000)
def _analytic_gaussian_unit_sigma_cached(epsilon_key: float, delta_key: float) -> float:
    eps = float(epsilon_key)
    delt = float(delta_key)
    if eps <= 0.0 or delt <= 0.0:
        return np.inf
    if delt >= 1.0:
        return 0.0

    def f(s):
        return _gaussian_privacy_delta(s, eps) - delt

    lo = 1e-12
    hi = 1.0
    # delta(s) decreases monotonically to 0 as s grows.
    while f(hi) > 0.0:
        hi *= 2.0
        if hi > 1e12:
            raise FloatingPointError(
                f"Could not bracket analytic Gaussian scale for eps={eps}, delta={delt}"
            )
    return float(brentq(f, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=250))


DELTA_SAFETY_MARGIN = 1e-6      # used only if mpmath is unavailable (double-precision check)


def _true_delta(unit_sigma: float, epsilon: float) -> float:
    """Exact analytic-Gaussian delta, in 50-digit arithmetic when mpmath is available."""
    try:
        import mpmath as mp
    except ImportError:                                   # pragma: no cover
        return _gaussian_privacy_delta(unit_sigma, epsilon) / (1.0 - DELTA_SAFETY_MARGIN)
    with mp.workdps(50):
        s_, e_ = mp.mpf(unit_sigma), mp.mpf(epsilon)
        return float(mp.ncdf(1 / (2 * s_) - e_ * s_) - mp.e ** e_ * mp.ncdf(-1 / (2 * s_) - e_ * s_))


@lru_cache(maxsize=200000)
def _verified_unit_sigma(s_unit: float, eps: float, delt: float) -> float:
    step = 1e-9
    for _ in range(200):                                  # geometric steps: always terminates
        if _true_delta(s_unit, eps) <= delt:
            return s_unit
        s_unit *= 1.0 + step
        step = min(step * 2.0, 1.0)
    raise FloatingPointError(f"analytic Gaussian scale failed verification for eps={eps}, delta={delt}")


def analytic_gaussian_sigma(
    sensitivity: float,
    epsilon: float,
    delta: Optional[float] = None,
    *,
    total_epsilon: float = TOTAL_BUDGET,
    delta_total: float = DELTA_TOTAL,
) -> float:
    """Minimal sigma satisfying the analytic Gaussian (epsilon,delta)-DP test."""
    eps = float(epsilon)
    if eps <= ALLOCATION_EPS:
        return np.inf
    delt = component_delta(eps, total_epsilon, delta_total) if delta is None else float(delta)
    if not (0.0 < delt < 1.0):
        raise ValueError(f"Gaussian delta must lie in (0,1); got {delt}")
    # Rounding only stabilizes cache keys. The returned scale is then VERIFIED against the
    # unrounded (eps, delta) with a high-precision evaluation of the exact condition, and
    # increased if needed, so the guarantee relies on neither rounding nor floating point.
    s_unit = _analytic_gaussian_unit_sigma_cached(round(eps, 14), round(delt, 20))
    s_unit = _verified_unit_sigma(s_unit, eps, delt)
    return float(abs(sensitivity) * s_unit)


def noise_param(
    sensitivity: float,
    budget: float,
    mechanism: str = MECHANISM,
    *,
    total_epsilon: float = TOTAL_BUDGET,
    delta_total: float = DELTA_TOTAL,
) -> float:
    """Laplace scale or Gaussian sigma. ``budget`` is epsilon for both."""
    b = float(budget)
    if mechanism == "laplace":
        return float(sensitivity) / max(b, 1e-15)
    if mechanism == "gaussian":
        return analytic_gaussian_sigma(
            sensitivity, b, total_epsilon=total_epsilon, delta_total=delta_total
        )
    raise ValueError(f"Unknown mechanism: {mechanism}")


def draw_noise(
    sensitivity: float,
    budget: float,
    mechanism: str = MECHANISM,
    rng: Optional[np.random.Generator] = None,
    *,
    total_epsilon: float = TOTAL_BUDGET,
    delta_total: float = DELTA_TOTAL,
) -> float:
    rng = np.random.default_rng() if rng is None else rng
    p = noise_param(
        sensitivity, budget, mechanism,
        total_epsilon=total_epsilon, delta_total=delta_total
    )
    if mechanism == "laplace":
        return float(rng.laplace(0.0, p))
    if mechanism == "gaussian":
        return float(rng.normal(0.0, p))
    raise ValueError(f"Unknown mechanism: {mechanism}")


def query_noise_variance(
    mechanism: str = MECHANISM,
    query_budget: float = QUERY_BUDGET,
    *,
    total_epsilon: float = TOTAL_BUDGET,
    delta_total: float = DELTA_TOTAL,
) -> float:
    if mechanism == "laplace":
        return 2.0 * (C / max(query_budget, 1e-15)) ** 2
    if mechanism == "gaussian":
        sig = analytic_gaussian_sigma(
            C, query_budget, total_epsilon=total_epsilon, delta_total=delta_total
        )
        return float(sig * sig)
    raise ValueError(f"Unknown mechanism: {mechanism}")


def field_noise_variance(
    sensitivity: float,
    allocation: float,
    mechanism: str,
    *,
    total_epsilon: float = TOTAL_BUDGET,
    delta_total: float = DELTA_TOTAL,
) -> float:
    """D_ii used by the full-covariance utility/posterior model."""
    if allocation <= ALLOCATION_EPS:
        return np.inf
    if mechanism == "laplace":
        # Variance-matched Gaussian approximation to Laplace(Delta/epsilon).
        return 2.0 * (sensitivity / allocation) ** 2
    if mechanism == "gaussian":
        # Exact variance of the analytically calibrated Gaussian mechanism.
        sig = analytic_gaussian_sigma(
            sensitivity, allocation,
            total_epsilon=total_epsilon, delta_total=delta_total
        )
        return float(sig * sig)
    raise ValueError(f"Unknown mechanism: {mechanism}")

# -----------------------------------------------------------------------------
# Release-time tiering (post-processing of Y)
# -----------------------------------------------------------------------------
def assign_tier_from_Y(Y: float) -> str:
    if not (np.isfinite(TIER_CUTOFFS["rural_max"]) and np.isfinite(TIER_CUTOFFS["suburban_max"])):
        raise RuntimeError("regime cutoffs are not set: load the public source (load_sf_cells or "
                           "public_calibration_cells) or call set_regime_cutoffs first")
    if Y <= TIER_CUTOFFS["rural_max"]:
        return "Rural"
    if Y <= TIER_CUTOFFS["suburban_max"]:
        return "Suburban"
    return "Urban"

# -----------------------------------------------------------------------------
# Data processing and privacy unit
# -----------------------------------------------------------------------------
def preprocess_data(filepath: str, grid_size: int = 20):
    """Preprocess Rome traces into one entity-contribution record per cell/taxi.

    The raw trace consists of many GPS pings. Differential privacy is applied
    after deterministic preprocessing: for each occupied spatial cell, one
    record corresponds to one taxi/entity and stores that entity's ping count in
    the cell. Neighboring cell datasets therefore differ by one entity record.
    """
    if CALIBRATION_SOURCE == "gps":
        # Slot-based contributions (distinct time slots per taxi-cell), fixed window, public box.
        import mobility_data as _M
        counts = _M.rome_counts(filepath, grid_size)
    else:
        df = pd.read_csv(filepath, sep=";", names=["taxi_id", "timestamp", "point"])
        xy = df["point"].astype(str).str.extract(r"POINT\(([-\d\.]+)\s+([-\d\.]+)\)").astype(float)
        df["coord_1"], df["coord_2"] = xy[0], xy[1]

        lo1, hi1 = df["coord_1"].quantile([0.001, 0.999])
        lo2, hi2 = df["coord_2"].quantile([0.001, 0.999])
        df = df[df["coord_1"].between(lo1, hi1) & df["coord_2"].between(lo2, hi2)].copy()

        df["cell_x"] = pd.cut(df["coord_1"], bins=grid_size, labels=False)
        df["cell_y"] = pd.cut(df["coord_2"], bins=grid_size, labels=False)

        counts = (
            df.groupby(["cell_x", "cell_y", "taxi_id"])
            .size()
            .reset_index(name="pings")
        )
    cell_totals = (
        counts.groupby(["cell_x", "cell_y"])["pings"]
        .sum()
        .reset_index(name="total_pings")
    )

    # Evaluation strata are descriptive only and use the realized Rome data.
    # They are NOT the release-time allocation tiers keyed by Y.
    q40, q80 = cell_totals["total_pings"].quantile([0.40, 0.80])

    def eval_stratum(v: float) -> str:
        if v >= q80:
            return "High-density"
        if v >= q40:
            return "Mid-density"
        return "Low-density"

    cell_totals["evaluation_stratum"] = cell_totals["total_pings"].apply(eval_stratum)
    counts = counts.merge(
        cell_totals[["cell_x", "cell_y", "evaluation_stratum"]],
        on=["cell_x", "cell_y"],
        how="left",
    )
    return counts, cell_totals


def run_base_mechanism(
    cell_data: pd.DataFrame,
    mechanism: str = MECHANISM,
    query_budget: float = QUERY_BUDGET,
    rng: Optional[np.random.Generator] = None,
):
    contributions = cell_data["pings"].to_numpy(dtype=float)
    clipped = np.clip(contributions, 0.0, C)
    T = float(clipped.sum())
    nu = draw_noise(C, query_budget, mechanism, rng=rng)
    return T, T + nu, nu


def extract_calibration_signals(cell: pd.DataFrame):
    p = np.asarray(cell["pings"].values, dtype=float)
    cl = np.clip(p, 0.0, C)
    T = float(cl.sum())
    g = {
        "tau_sens": float(cl.max() - cl.min()) if len(cl) > 1 else 0.0,
        "tau_count": float((p > C).sum()),
        "tau_group_count": float(len(p)),
        "tau_row_contrib": float(cl.max()) if len(cl) else 0.0,
    }
    return T, g


def generate_metadata(
    cell_data: pd.DataFrame,
    T: float,
    Y: float,
    true_noise: float,
    mechanism: str = MECHANISM,
    budgets: Optional[Mapping[str, float]] = None,
    rng: Optional[np.random.Generator] = None,
):
    """Instantiate only paid fields with strictly positive allocation."""
    budgets = {} if budgets is None else dict(budgets)
    rng = np.random.default_rng() if rng is None else rng

    _, g = extract_calibration_signals(cell_data)
    traces: Dict[str, object] = {}
    for fld in PAID_FIELDS:
        b = float(budgets.get(fld, 0.0))
        if b > ALLOCATION_EPS:
            traces[fld] = g[fld] + draw_noise(SENSITIVITY[fld], b, mechanism, rng=rng)

    # Public configuration field: zero additional privacy cost.
    traces["tau_agg_comp"] = f"Sum(Clip(entity_contribution, {C:g}))"
    return traces

# -----------------------------------------------------------------------------
# Public calibration model: (T, G) | Y
# -----------------------------------------------------------------------------
@dataclass
class ConditionalGaussianModel:
    fields: Tuple[str, ...]
    intercept: np.ndarray  # d-vector at standardized Y = 0
    slope: np.ndarray      # d-vector per one standard deviation of Y
    covariance: np.ndarray # residual covariance of H|Y
    n_rows: int
    y_center: float = 0.0
    y_scale: float = 1.0

    def moments(self, Y: float):
        # Evaluate the regression in standardized-Y coordinates. This avoids
        # catastrophic scaling/cancellation when public calibration Y spans a
        # wide numerical range.
        z = (float(Y) - self.y_center) / self.y_scale
        mu = self.intercept + self.slope * z
        Sigma = self.covariance
        V = float(Sigma[0, 0])
        c = np.asarray(Sigma[1:, 0], dtype=float)
        W = np.asarray(Sigma[1:, 1:], dtype=float)
        return float(mu[0]), np.asarray(mu[1:], dtype=float), V, c, W


def _nearest_psd(A: np.ndarray, floor: float = 1e-9) -> np.ndarray:
    A = 0.5 * (np.asarray(A, dtype=float) + np.asarray(A, dtype=float).T)
    vals, vecs = np.linalg.eigh(A)
    vals = np.maximum(vals, floor)
    return (vecs * vals) @ vecs.T


def _fit_linear_conditional_model(df: pd.DataFrame, fields: Sequence[str]) -> ConditionalGaussianModel:
    fields = tuple(fields)
    Hcols = ["T"] + list(fields)
    if len(df) <= len(Hcols) + 2:
        raise ValueError("Insufficient public calibration rows for conditional model")

    H = df[Hcols].to_numpy(dtype=float)
    y = df["Y"].to_numpy(dtype=float)
    if not np.all(np.isfinite(H)) or not np.all(np.isfinite(y)):
        raise ValueError("Public calibration contains non-finite T/G/Y values")

    # Regress on standardized Y rather than raw Y. The fitted conditional mean
    # is mathematically equivalent to an intercept + slope*Y model, but this
    # parameterization is much more numerically stable on real calibration data.
    y_center = float(np.mean(y))
    y_scale = float(np.std(y))
    if not np.isfinite(y_scale) or y_scale <= 1e-12:
        y_scale = 1.0
        z = np.zeros_like(y)
    else:
        z = (y - y_center) / y_scale

    X = np.column_stack([np.ones(len(df), dtype=float), z])
    coef, *_ = np.linalg.lstsq(X, H, rcond=None)
    if not np.all(np.isfinite(coef)):
        raise FloatingPointError("Non-finite coefficients in public conditional calibration")

    # Avoid BLAS matmul here so overflow/invalid arithmetic cannot be hidden by
    # an ill-scaled design matrix.
    pred = coef[0][None, :] + z[:, None] * coef[1][None, :]
    if not np.all(np.isfinite(pred)):
        raise FloatingPointError("Non-finite predictions in public conditional calibration")

    resid = H - pred
    Sigma = np.cov(resid, rowvar=False, ddof=1)
    if not np.all(np.isfinite(Sigma)):
        raise FloatingPointError("Non-finite residual covariance in public conditional calibration")
    Sigma = _nearest_psd(Sigma)
    return ConditionalGaussianModel(
        fields=fields,
        intercept=np.asarray(coef[0], dtype=float),
        slope=np.asarray(coef[1], dtype=float),
        covariance=Sigma,
        n_rows=len(df),
        y_center=y_center,
        y_scale=y_scale,
    )


def simulate_public_calibration_rows(
    cal_cells: Sequence[pd.DataFrame],
    mechanism: str = MECHANISM,
    query_budget: float = QUERY_BUDGET,
    draws_per_cell: int = CALIBRATION_DRAWS_PER_CELL,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Create public calibration observations with repeated base-mechanism draws.

    Repeated Y draws avoid the unstable one-random-draw-per-cell tier assignment
    that can otherwise make allocations vary across clean reruns.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for cell_idx, cell in enumerate(cal_cells):
        T, g = extract_calibration_signals(cell)
        for draw_idx in range(draws_per_cell):
            Y = T + draw_noise(C, query_budget, mechanism, rng=rng)
            row = {
                "cell_idx": cell_idx,
                "draw_idx": draw_idx,
                "T": T,
                "Y": Y,
                "tier": assign_tier_from_Y(Y),
            }
            row.update(g)
            rows.append(row)
    return pd.DataFrame(rows)


def build_public_calibration_models(
    cal_cells: Sequence[pd.DataFrame],
    mechanism: str = MECHANISM,
    query_budget: float = QUERY_BUDGET,
    fields: Sequence[str] = PAID_FIELDS,
    draws_per_cell: int = CALIBRATION_DRAWS_PER_CELL,
    seed: int = RANDOM_SEED,
):
    rows = simulate_public_calibration_rows(
        cal_cells, mechanism, query_budget, draws_per_cell, seed
    )
    global_model = _fit_linear_conditional_model(rows, fields)
    tier_models: Dict[str, ConditionalGaussianModel] = {}
    min_rows = max(30, 4 * (len(fields) + 1))
    for tier in TIERS:
        sub = rows[rows["tier"] == tier]
        if len(sub) >= min_rows:
            tier_models[tier] = _fit_linear_conditional_model(sub, fields)
        else:
            tier_models[tier] = global_model
    return {"global": global_model, "tiers": tier_models, "rows": rows}


def model_for_Y(calibration_models, Y: float) -> ConditionalGaussianModel:
    return calibration_models["tiers"].get(assign_tier_from_Y(Y), calibration_models["global"])

# -----------------------------------------------------------------------------
# Full-covariance posterior used by the analyst/evaluator
# -----------------------------------------------------------------------------
def posterior_summary(
    Y: float,
    traces: Mapping[str, object],
    budgets: Mapping[str, float],
    calibration_models,
    mechanism: str = MECHANISM,
):
    """Posterior mean/variance using only public calibration, Y, and released K.

    The conditional model is (T,G)|Y ~ Gaussian from public calibration.
    For Gaussian metadata this update is exact under that model for the analytically calibrated Gaussian noise variance. For Laplace
    metadata, D uses the same-variance Gaussian approximation used in the
    allocation objective. No exact private group count or support bound enters.
    """
    mdl = model_for_Y(calibration_models, Y)
    mu_T, mu_G, V, c, W = mdl.moments(Y)
    V = max(float(V), 1e-12)

    active_idx = []
    k_obs = []
    d = []
    for j, fld in enumerate(mdl.fields):
        b = float(budgets.get(fld, 0.0))
        if fld in traces and b > ALLOCATION_EPS:
            active_idx.append(j)
            k_obs.append(float(traces[fld]))
            d.append(field_noise_variance(SENSITIVITY[fld], b, mechanism))

    if not active_idx:
        return {
            "mean_base": mu_T,
            "var_base": V,
            "mean_post": mu_T,
            "var_post": V,
            "utility": 0.0,
            "tier": assign_tier_from_Y(Y),
        }

    idx = np.asarray(active_idx, dtype=int)
    c_a = c[idx]
    W_a = W[np.ix_(idx, idx)]
    mu_G_a = mu_G[idx]
    A = _nearest_psd(W_a) + np.diag(np.asarray(d, dtype=float))
    innovation = np.asarray(k_obs, dtype=float) - mu_G_a

    try:
        solve_c = np.linalg.solve(A, c_a)
        solve_innov = np.linalg.solve(A, innovation)
    except np.linalg.LinAlgError:
        Ainv = np.linalg.pinv(A, hermitian=True)
        solve_c = Ainv @ c_a
        solve_innov = Ainv @ innovation

    reduction = float(c_a @ solve_c)
    reduction = min(max(reduction, 0.0), V)
    post_var = max(V - reduction, 1e-12)
    post_mean = float(mu_T + c_a @ solve_innov)

    return {
        "mean_base": float(mu_T),
        "var_base": float(V),
        "mean_post": post_mean,
        "var_post": post_var,
        "utility": float(V - post_var),
        "tier": assign_tier_from_Y(Y),
    }


def credible_interval(mean: float, var: float, level: float = 0.90) -> Tuple[float, float]:
    z = float(norm.ppf(0.5 + level / 2.0))
    sd = np.sqrt(max(float(var), 0.0))
    return float(mean - z * sd), float(mean + z * sd)


def calculate_utilities(
    cell_data,
    T,
    Y,
    traces,
    mechanism=MECHANISM,
    budgets=None,
    calibration_models=None,
):
    if calibration_models is None:
        raise ValueError("Public calibration models are required for analyst utility.")
    budgets = {} if budgets is None else budgets
    out = {"tau_agg_comp": 0.0}
    base = posterior_summary(Y, {}, {}, calibration_models, mechanism)
    for fld in PAID_FIELDS:
        if fld in traces and budgets.get(fld, 0.0) > 1e-12:
            s = posterior_summary(
                Y,
                {fld: traces[fld]},
                {fld: budgets[fld]},
                calibration_models,
                mechanism,
            )
            out[fld] = s["utility"]
    return out, base["var_base"], False


def joint_variance_reduction(
    cell_data,
    T,
    Y,
    traces,
    S,
    mechanism=MECHANISM,
    budgets=None,
    calibration_models=None,
):
    if calibration_models is None:
        raise ValueError("Public calibration models are required for analyst utility.")
    budgets = {} if budgets is None else budgets
    filt_traces = {f: traces[f] for f in S if f in traces and f in PAID_FIELDS}
    filt_budgets = {f: budgets[f] for f in filt_traces}
    return posterior_summary(Y, filt_traces, filt_budgets, calibration_models, mechanism)["utility"]

# -----------------------------------------------------------------------------
# Section 5.5 allocation objectives
# -----------------------------------------------------------------------------
def residual_covariance(c_cond, W_cond, V_cond):
    V = max(float(V_cond), 1e-12)
    R = np.asarray(W_cond, dtype=float) - np.outer(c_cond, c_cond) / V
    return 0.5 * (R + R.T)


def compute_link_parameters(c_cond, W_cond, V_cond):
    V = max(float(V_cond), 1e-12)
    beta = np.asarray(c_cond, dtype=float) / V
    R = residual_covariance(c_cond, W_cond, V_cond)
    r = np.maximum(np.diag(R), 0.0)
    return beta, r


def full_covariance_utility(b, c_cond, W_cond, deltas, mechanism, V_cond=None):
    b = np.asarray(b, dtype=float)
    c_cond = np.asarray(c_cond, dtype=float)
    W_cond = np.asarray(W_cond, dtype=float)
    deltas = np.asarray(deltas, dtype=float)
    active = np.flatnonzero(b > ALLOCATION_EPS)
    if active.size == 0:
        return 0.0
    c = c_cond[active]
    W = W_cond[np.ix_(active, active)]
    D = np.diag([
        field_noise_variance(deltas[i], b[i], mechanism) for i in active
    ])
    A = _nearest_psd(W) + D
    try:
        u = float(c @ np.linalg.solve(A, c))
    except np.linalg.LinAlgError:
        u = float(c @ np.linalg.pinv(A, hermitian=True) @ c)
    if V_cond is not None:
        u = min(u, max(float(V_cond), 0.0))
    return max(u, 0.0)


def U_conditional_independence(b, beta, r, deltas, V_cond, mechanism):
    b = np.asarray(b, dtype=float)
    V = max(float(V_cond), 1e-12)
    gain = 0.0
    for i, bi in enumerate(b):
        if bi <= ALLOCATION_EPS:
            continue
        gain += beta[i] ** 2 / (r[i] + field_noise_variance(deltas[i], bi, mechanism))
    return float(V - 1.0 / (1.0 / V + gain))


def _project_budget(b, budget, caps=None):
    b = np.maximum(np.asarray(b, dtype=float), 0.0)
    if caps is not None:
        b = np.minimum(b, np.asarray(caps, dtype=float))
    s = float(b.sum())
    if s > budget and s > 0:
        b *= budget / s
    return b


def _simplex_grid(k, steps):
    """All nonnegative integer vectors of length k with sum <= steps (deterministic order)."""
    from itertools import combinations
    pts = []
    # stars and bars over k+1 bins (the extra bin is unused budget)
    for bars in combinations(range(steps + k), k):
        prev, v = -1, []
        for b in bars:
            v.append(b - prev - 1)
            prev = b
        pts.append(v)
    return np.asarray(pts, dtype=float)


def optimize_allocation_full_covariance(
    c_cond,
    W_cond,
    deltas,
    V_cond,
    budget,
    mechanism,
    field_caps=None,
    grid_steps=20,
    n_polish=5,
):
    """Deterministic global search followed by local refinement.

    1. Evaluate the objective on a regular grid over the budget simplex
       (resolution budget/grid_steps; pure numpy, so the result does not depend on
       the SciPy version).
    2. Refine the best grid points (plus the uniform and single-field allocations)
       with SLSQP, keeping any feasible improvement regardless of the solver's
       reported status.

    The objective is not claimed to be convex; the grid makes the chosen basin
    reproducible, and refinement only improves within it.
    """
    k = len(c_cond)
    if k == 0 or budget <= 0:
        return np.zeros(k)
    caps = np.full(k, budget) if field_caps is None else np.asarray(field_caps, dtype=float)
    caps = np.clip(caps, 0.0, budget)
    bounds = [(0.0, float(caps[i])) for i in range(k)]
    cons = [{"type": "ineq", "fun": lambda x: budget - np.sum(x)}]

    def util(x):
        return full_covariance_utility(x, c_cond, W_cond, deltas, mechanism, V_cond)

    grid = _simplex_grid(k, grid_steps) * (budget / grid_steps)
    grid = grid[np.all(grid <= caps + 1e-12, axis=1)]
    gu = np.array([util(x) for x in grid])
    order = np.argsort(-gu, kind="stable")
    best, best_u = grid[order[0]].copy(), float(gu[order[0]])

    starts = [grid[o] for o in order[:n_polish]]
    starts.append(_project_budget(np.full(k, budget / k), budget, caps))
    for i in range(k):
        x = np.zeros(k)
        x[i] = min(caps[i], budget)
        starts.append(x)
    for x0 in starts:
        res = minimize(lambda x: -util(x), x0, method="SLSQP", bounds=bounds, constraints=cons,
                       options={"maxiter": 1000, "ftol": 1e-12})
        if np.all(np.isfinite(res.x)):
            cand = _project_budget(res.x, budget, caps)
            u = util(cand)
            if u > best_u + 1e-12:
                best, best_u = cand.copy(), u
    return best


def optimize_allocation_ci(
    c_cond,
    W_cond,
    V_cond,
    deltas,
    budget,
    mechanism,
    field_caps=None,
):
    """Numerically optimize the CI special-case objective for diagnostics.

    We use deterministic multi-start SLSQP here as well. The CI exact objective
    need not be globally concave for every mechanism/parameterization, so a
    single local start is unnecessarily fragile.
    """
    beta, r = compute_link_parameters(c_cond, W_cond, V_cond)
    k = len(beta)
    if k == 0 or budget <= 0:
        return np.zeros(k)
    caps = np.full(k, budget) if field_caps is None else np.asarray(field_caps, dtype=float)
    caps = np.clip(caps, 0.0, budget)
    bounds = [(0.0, float(caps[i])) for i in range(k)]
    cons = [{"type": "ineq", "fun": lambda x: budget - np.sum(x)}]

    starts = [_project_budget(np.full(k, budget / k), budget, caps)]
    for i in range(k):
        x = np.zeros(k)
        x[i] = min(caps[i], budget)
        starts.append(x)
    rng = np.random.default_rng(RANDOM_SEED + 1)
    for _ in range(16):
        starts.append(_project_budget(rng.dirichlet(np.ones(k)) * budget, budget, caps))

    def obj(x):
        return -U_conditional_independence(x, beta, r, deltas, V_cond, mechanism)

    best = starts[0]
    best_u = -obj(best)
    for x0 in starts:
        u0 = -obj(x0)
        if u0 > best_u:
            best, best_u = x0.copy(), u0
        res = minimize(
            obj,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": 1000, "ftol": 1e-12},
        )
        if res.success and np.all(np.isfinite(res.x)):
            cand = _project_budget(res.x, budget, caps)
            u = -obj(cand)
            if u > best_u:
                best, best_u = cand.copy(), u
    return best

# -----------------------------------------------------------------------------
# Public calibration data loaders
# -----------------------------------------------------------------------------
def load_sf_cells(filepath: Optional[str] = None, grid_size: int = 20):
    """Load the public San Francisco source and derive the regime cutoffs from it."""
    frames = _load_sf_frames(filepath, grid_size)
    set_regime_cutoffs(frames)
    return frames


def _load_sf_frames(filepath: Optional[str] = None, grid_size: int = 20):
    """Load the public San Francisco trajectory CSV.

    Supports both the Figshare schema (taxi_id, source_point) and the older
    local preprocessing schema (trajectory, start_point).
    """
    filepath = filepath or SF_PATH
    if CALIBRATION_SOURCE == "gps":
        # Raw Cabspotting GPS traces (directory of new_<cab>.txt files).
        import mobility_data as _M
        return _M.sf_cell_frames(grid_size, filepath)
    df = pd.read_csv(filepath)
    if "taxi_id" in df.columns:
        df["_taxi_id"] = df["taxi_id"].astype(str)
    elif "trajectory" in df.columns:
        df["_taxi_id"] = df["trajectory"].astype(str).str.strip().str.split("_").str[0]
    else:
        raise ValueError("SF CSV must contain taxi_id or trajectory")

    point_col = next((c for c in ["source_point", "start_point", "point"] if c in df.columns), None)
    if point_col is None:
        raise ValueError("SF CSV must contain source_point, start_point, or point")
    pts = df[point_col].astype(str).str.extract(r"POINT\(([-\d\.]+)\s+([-\d\.]+)\)").astype(float)
    df["coord_1"], df["coord_2"] = pts[0], pts[1]

    lo1, hi1 = df["coord_1"].quantile([0.001, 0.999])
    lo2, hi2 = df["coord_2"].quantile([0.001, 0.999])
    d = df[df["coord_1"].between(lo1, hi1) & df["coord_2"].between(lo2, hi2)].copy()
    d["cx"] = pd.cut(d["coord_1"], grid_size, labels=False)
    d["cy"] = pd.cut(d["coord_2"], grid_size, labels=False)
    per = d.groupby(["cx", "cy", "_taxi_id"]).size().reset_index(name="pings")
    return [g[["pings"]].reset_index(drop=True) for _, g in per.groupby(["cx", "cy"])]


def synthesize_calibration_cells(n_per_tier: int = 80, seed: int = RANDOM_SEED):
    rng = np.random.default_rng(seed)
    specs = [(2, 6, 1.0, 3.0), (8, 20, 3.0, 6.0), (30, 80, 6.0, 12.0)]
    cells = []
    for n_lo, n_hi, lam_lo, lam_hi in specs:
        for _ in range(n_per_tier):
            n = int(rng.integers(n_lo, n_hi + 1))
            lam = float(rng.uniform(lam_lo, lam_hi))
            p = np.maximum(rng.poisson(lam, size=n), 1)
            cells.append(pd.DataFrame({"pings": p}))
    return cells


def public_calibration_cells(filepath: Optional[str] = None):
    """Load public calibration cells.

    Full experiment runs fail loudly if the public calibration file is missing.
    Synthetic calibration is permitted only when DP_METADATA_SMOKE=1 so an accidental
    filename/path mistake cannot silently change the reported experiment.
    """
    try:
        return load_sf_cells(filepath)
    except FileNotFoundError:
        if os.environ.get("DP_METADATA_SMOKE", "0") == "1":
            print(f"[warning] {filepath!r} not found; using synthetic calibration for smoke testing only.")
            frames = synthesize_calibration_cells()
            set_regime_cutoffs(frames)
            return frames
        raise

# -----------------------------------------------------------------------------
# Tier-level continuous allocations
# -----------------------------------------------------------------------------
def optimize_allocation_knapsack(c, W, deltas, V, budget, mechanism, costs=None):
    """Fixed-cost allocation: each field is either omitted or released at its fixed cost.

    Enumerates every subset of paid fields whose total fixed cost fits in `budget` and
    returns the one maximizing the full-covariance objective (the same objective as the
    continuous optimizer). With four fields this is exact (at most 15 subsets)."""
    from itertools import combinations
    costs = FIXED_COSTS if costs is None else costs
    cost_vec = np.array([costs[f] for f in PAID_FIELDS], dtype=float)
    best_b, best_u = np.zeros(len(PAID_FIELDS)), 0.0
    for k in range(1, len(PAID_FIELDS) + 1):
        for S in combinations(range(len(PAID_FIELDS)), k):
            if cost_vec[list(S)].sum() > budget + 1e-12:
                continue
            b = np.zeros(len(PAID_FIELDS))
            b[list(S)] = cost_vec[list(S)]
            u = full_covariance_utility(b, c, W, deltas, mechanism, V)
            if u > best_u + 1e-12:
                best_b, best_u = b, u
    return best_b


def tier_allocations(
    mechanism: str = MECHANISM,
    cal_cells: Optional[Sequence[pd.DataFrame]] = None,
    budget: float = REMAIN_BUDGET,
    query_budget: float = QUERY_BUDGET,
    allocation_model: Optional[str] = None,
    field_caps: Optional[Mapping[str, float]] = None,
    calibration_models=None,
    seed: int = RANDOM_SEED,
):
    if allocation_model is None:
        allocation_model = "knapsack" if ALLOCATION == "knapsack" else "full_covariance"
    if cal_cells is None:
        cal_cells = public_calibration_cells()
    if calibration_models is None:
        calibration_models = build_public_calibration_models(
            cal_cells, mechanism, query_budget, seed=seed
        )

    deltas = np.asarray([SENSITIVITY[f] for f in PAID_FIELDS], dtype=float)
    caps = np.asarray([
        budget if field_caps is None else field_caps.get(f, budget) for f in PAID_FIELDS
    ], dtype=float)
    caps = np.clip(caps, 0.0, budget)

    out = {}
    for tier in TIERS:
        mdl = calibration_models["tiers"][tier]
        # Covariance is already conditional on Y within the tier-specific public model.
        Sigma = mdl.covariance
        V = float(Sigma[0, 0])
        c = np.asarray(Sigma[1:, 0], dtype=float)
        W = np.asarray(Sigma[1:, 1:], dtype=float)
        if allocation_model in {"full_covariance", "full"}:
            b = optimize_allocation_full_covariance(c, W, deltas, V, budget, mechanism, caps)
        elif allocation_model == "knapsack":
            b = optimize_allocation_knapsack(c, W, deltas, V, budget, mechanism)
        elif allocation_model in {"conditional_independence", "ci"}:
            b = optimize_allocation_ci(c, W, V, deltas, budget, mechanism, caps)
        else:
            raise ValueError("allocation_model must be full_covariance, knapsack, or conditional_independence")
        out[tier] = {f: float(b[i]) for i, f in enumerate(PAID_FIELDS)}
    return out

# -----------------------------------------------------------------------------
# Bootstrap helpers
# -----------------------------------------------------------------------------
def bootstrap_mean_ci(values, n_boot: int = 2000, seed: int = RANDOM_SEED, level: float = 0.95):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    a = (1.0 - level) / 2.0
    return float(x.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1.0 - a))

# -----------------------------------------------------------------------------
# Main Rome experiment and timing benchmark
# -----------------------------------------------------------------------------
def run_scalability_test(
    filepath: str = ROME_PATH,
    sf_filepath: Optional[str] = None,
    mechanism: str = MECHANISM,
):
    """Benchmark release latency separately from analyst-side posterior evaluation."""
    cal_cells = public_calibration_cells(sf_filepath)
    cal_models = build_public_calibration_models(cal_cells, mechanism, QUERY_BUDGET)
    allocations = tier_allocations(
        mechanism, cal_cells, REMAIN_BUDGET, QUERY_BUDGET,
        calibration_models=cal_models,
    )
    rng = np.random.default_rng(RANDOM_SEED + 99)
    rows = []
    for g in [5, 10, 15, 20]:
        grid_data, cell_totals = preprocess_data(filepath, grid_size=g)
        base_sec = metadata_sec = analyst_sec = 0.0
        for _, row in cell_totals.iterrows():
            cd = grid_data[(grid_data.cell_x == row.cell_x) & (grid_data.cell_y == row.cell_y)]
            t0 = time.perf_counter()
            T, Y, nu = run_base_mechanism(cd, mechanism, QUERY_BUDGET, rng)
            base_sec += time.perf_counter() - t0

            tier = assign_tier_from_Y(Y)
            b = allocations[tier]
            t1 = time.perf_counter()
            traces = generate_metadata(cd, T, Y, nu, mechanism, b, rng)
            metadata_sec += time.perf_counter() - t1

            t2 = time.perf_counter()
            _ = posterior_summary(Y, traces, b, cal_models, mechanism)
            analyst_sec += time.perf_counter() - t2

        rows.append({
            "Grid_Size": f"{g}x{g}",
            "Total_Cells": len(cell_totals),
            "Base_Release_sec": base_sec,
            "Metadata_Release_Overhead_sec": metadata_sec,
            "Joint_Release_sec": base_sec + metadata_sec,
            "Analyst_Posterior_sec": analyst_sec,
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / f"scalability_results_{mechanism}.csv", index=False)
    return out


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    try:
        grid_data, cell_totals = preprocess_data(ROME_PATH, grid_size=20)
    except FileNotFoundError:
        print(f"Dataset '{ROME_PATH}' not found.")
        return

    cal_cells = public_calibration_cells(SF_PATH)
    cal_models = build_public_calibration_models(cal_cells, MECHANISM, QUERY_BUDGET)
    allocations = tier_allocations(
        MECHANISM, cal_cells, REMAIN_BUDGET, QUERY_BUDGET,
        allocation_model="full_covariance", calibration_models=cal_models,
    )

    print("=" * 80)
    print(f"CONTINUOUS METADATA ALLOCATION PIPELINE [{MECHANISM}]")
    print(f"Total={TOTAL_BUDGET}; query={QUERY_BUDGET}; metadata={REMAIN_BUDGET}")
    print("Analyst model: public full-covariance conditional Gaussian calibration")
    print("=" * 80)
    for tier in TIERS:
        print(tier, {k: round(v, 4) for k, v in allocations[tier].items()})

    trials = 3 if os.environ.get("DP_METADATA_SMOKE", "0") == "1" else 30
    cell_rows = []
    for cell_idx, row in cell_totals.reset_index(drop=True).iterrows():
        cd = grid_data[(grid_data.cell_x == row.cell_x) & (grid_data.cell_y == row.cell_y)]
        T = float(np.clip(cd["pings"].to_numpy(dtype=float), 0.0, C).sum())
        u, vb, errs = [], [], []
        tiers = []
        for _ in range(trials):
            _, Y, nu = run_base_mechanism(cd, MECHANISM, QUERY_BUDGET, rng)
            tier = assign_tier_from_Y(Y)
            b = allocations[tier]
            traces = generate_metadata(cd, T, Y, nu, MECHANISM, b, rng)
            s = posterior_summary(Y, traces, b, cal_models, MECHANISM)
            u.append(s["utility"])
            vb.append(s["var_base"])
            errs.append(abs(s["mean_post"] - T))
            tiers.append(tier)
        cell_rows.append({
            "Cell": cell_idx,
            "Evaluation_Stratum": row.evaluation_stratum,
            "True_Sum": T,
            "Var_Base_Mean": float(np.mean(vb)),
            "Allocation_Utility_Mean": float(np.mean(u)),
            "Posterior_AbsError_Mean": float(np.mean(errs)),
            "Most_Common_Allocation_Tier": pd.Series(tiers).mode().iloc[0],
            "Allocation_Model": "public_full_covariance",
        })

    df = pd.DataFrame(cell_rows)
    df.to_csv(OUTPUT_DIR / f"experiment_results_{MECHANISM}.csv", index=False)

    summaries = []
    order = ["Low-density", "Mid-density", "High-density"]
    for sname in order + ["Global"]:
        sub = df if sname == "Global" else df[df.Evaluation_Stratum == sname]
        vb = sub.Var_Base_Mean.to_numpy(dtype=float)
        uu = sub.Allocation_Utility_Mean.to_numpy(dtype=float)
        ratio_of_means = float(uu.mean() / max(vb.mean(), 1e-15))
        rng_boot = np.random.default_rng(RANDOM_SEED + len(summaries))
        boot = []
        for _ in range(2000):
            idx = rng_boot.integers(0, len(sub), size=len(sub))
            boot.append(float(uu[idx].mean() / max(vb[idx].mean(), 1e-15)))
        lo, hi = np.quantile(boot, [0.025, 0.975])
        summaries.append({
            "Evaluation_Stratum": sname,
            "Cells": len(sub),
            "Avg_True_Sum": sub.True_Sum.mean(),
            "Var_Base": vb.mean(),
            "Utility": uu.mean(),
            "Ceiling_Fraction": ratio_of_means,
            "Ceiling_Fraction_CI_Low": float(lo),
            "Ceiling_Fraction_CI_High": float(hi),
        })
    pd.DataFrame(summaries).to_csv(OUTPUT_DIR / f"framework_summary_{MECHANISM}.csv", index=False)
    run_scalability_test(ROME_PATH, SF_PATH, MECHANISM)


if __name__ == "__main__":
    main()