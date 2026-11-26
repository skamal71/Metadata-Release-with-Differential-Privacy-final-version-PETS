"""The operational release interface: executes a frozen task policy on target data.

Information flow for one target cell (see INFORMATION_FLOW.md):

  public, before any target access
    P1  grid, bounding box, slot length, fixed window, clipping bound C (public configuration)
    P2  analyst model and per-regime allocations, fitted on SF only      (public calibration)
    P3  the gate's decision for the task, frozen and hashed              (public policy)
  target access, each through a DP mechanism
    A1  T = clipped sum of the cell's contributions -> released as Y = T + noise
    A2  G = metadata field values                   -> released as K_i = G_i + noise_i,
                                                       only if the policy releases metadata
  selection
    S1  regime = f(Y)                         (post-processing of the released Y)
    S2  field presence and budgets = allocation[regime]   (public table lookup)
  visible outputs
    O1  Y for EVERY public grid cell, occupied or not
    O2  K_i for the fields with positive budget in that cell's regime
    O3  the public configuration and the frozen policy

The policy decides between two releases. If the gate rejected metadata, the whole budget
goes to the query. Otherwise the query is released at the query budget and the metadata
fields of the cell's regime at their budgets. Every allocation table is checked against the
metadata budget before any target data are read.

Randomness: operational releases draw fresh entropy and expose no seed and no override.
Reproducible, seeded releases for simulation and testing live in release_testing.py, which
this module does not import. NumPy's generator is not a cryptographically secure source; a
production deployment should also use a secure sampler and guard against floating-point
attacks on the noise (Mironov, CCS 2012).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

import dp_metadata_pipeline as P

EMPTY_CELL = pd.DataFrame({"pings": np.zeros(0, dtype=float)})
BUDGET_TOLERANCE = 1e-9


def validate_allocations(public_allocations: Mapping[str, Mapping[str, float]],
                         metadata_budget: float) -> None:
    """Refuse any allocation table that could exceed the metadata budget in some regime."""
    missing = [t for t in P.TIERS if t not in public_allocations]
    if missing:
        raise ValueError(f"allocation table lacks regimes {missing}")
    for tier in P.TIERS:
        row = public_allocations[tier]
        unknown = [f for f in row if f not in P.PAID_FIELDS]
        if unknown:
            raise ValueError(f"regime {tier}: unknown fields {unknown}")
        vals = [float(v) for v in row.values()]
        if any((not math.isfinite(v)) or v < 0 for v in vals):
            raise ValueError(f"regime {tier}: budgets must be finite and nonnegative, got {row}")
        if sum(vals) > metadata_budget + BUDGET_TOLERANCE:
            raise ValueError(f"regime {tier}: metadata budgets sum to {sum(vals):.6f} "
                             f"> metadata budget {metadata_budget:.6f}")


def runtime_privacy_config(mechanism: Optional[str] = None) -> Dict[str, object]:
    """The privacy configuration the noise calibration actually uses at runtime."""
    return {"mechanism": (mechanism or P.MECHANISM), "total_epsilon": float(P.TOTAL_BUDGET),
            "query_epsilon": float(P.QUERY_BUDGET), "delta_total": float(P.DELTA_TOTAL),
            "C": float(P.C), "sensitivity": {f: float(v) for f, v in P.SENSITIVITY.items()},
            # which fields are released at which budget depends on the regime of Y, so the
            # cutoffs are part of the configuration a policy was decided under
            "regime_cutoffs": [float(P.TIER_CUTOFFS["rural_max"]), float(P.TIER_CUTOFFS["suburban_max"])]}


def _config_mismatches(declared: Mapping, runtime: Mapping, rel_tol: float = 1e-12) -> list:
    out = []
    for key in ("mechanism", "total_epsilon", "query_epsilon", "delta_total", "C", "sensitivity", "regime_cutoffs"):
        if key not in declared:
            out.append(f"{key}: missing from the policy")
            continue
        a, b = declared[key], runtime[key]
        if key == "mechanism":
            if str(a) != str(b):
                out.append(f"mechanism: policy {a}, runtime {b}")
        elif key == "regime_cutoffs":
            ok = (len(a) == len(b) == 2 and all(math.isfinite(float(x)) and math.isclose(float(x), float(y), rel_tol=rel_tol)
                                               for x, y in zip(a, b)))
            if not ok:
                out.append(f"regime_cutoffs: policy {list(a)}, runtime {list(b)}")
        elif key == "sensitivity":
            for f in b:
                if f not in a or not math.isclose(float(a[f]), float(b[f]), rel_tol=rel_tol):
                    out.append(f"sensitivity[{f}]: policy {a.get(f)}, runtime {b[f]}")
        elif not math.isclose(float(a), float(b), rel_tol=rel_tol):
            out.append(f"{key}: policy {a}, runtime {b}")
    return out


def _deep_freeze(allocations: Mapping[str, Mapping[str, float]]):
    """A deep, read-only copy: later changes to the caller's dictionaries cannot reach it,
    and the result itself cannot be modified."""
    return MappingProxyType({str(t): MappingProxyType({str(f): float(v) for f, v in row.items()})
                             for t, row in allocations.items()})


@dataclass(frozen=True)
class TaskPolicy:
    """A frozen gate decision for one task, with the complete privacy configuration it was
    decided under. `release_metadata=False` is the full-budget fallback.

    The allocations are deep-copied and frozen on construction. Every release re-validates the
    policy and refuses to run if the runtime's noise calibration (mechanism, epsilon, delta, C,
    sensitivities) differs from the policy's configuration."""
    release_metadata: bool
    allocations: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    privacy: Mapping[str, object] = field(default_factory=runtime_privacy_config)

    def __post_init__(self):
        object.__setattr__(self, "allocations", _deep_freeze(self.allocations))
        pr = dict(self.privacy)
        if isinstance(pr.get("sensitivity"), Mapping):
            pr["sensitivity"] = MappingProxyType(dict(pr["sensitivity"]))
        object.__setattr__(self, "privacy", MappingProxyType(pr))
        self.validate()

    @property
    def total_budget(self) -> float:
        return float(self.privacy["total_epsilon"])

    @property
    def query_budget(self) -> float:
        return float(self.privacy["query_epsilon"])

    @property
    def query_epsilon(self) -> float:
        return self.query_budget if self.release_metadata else self.total_budget

    def validate(self, mechanism: Optional[str] = None) -> None:
        """Budget contract and runtime-configuration check; called before every release."""
        tb, qb = self.total_budget, self.query_budget
        if not (math.isfinite(tb) and math.isfinite(qb) and 0 < qb <= tb):
            raise ValueError(f"need finite budgets with 0 < query_epsilon <= total_epsilon (got {qb}, {tb})")
        d = float(self.privacy.get("delta_total", float("nan")))
        if not (math.isfinite(d) and 0 < d < 1):
            raise ValueError(f"delta_total must be in (0, 1), got {d}")
        if self.release_metadata:
            validate_allocations(self.allocations, tb - qb)
        bad = _config_mismatches(self.privacy, runtime_privacy_config(mechanism or self.privacy.get("mechanism")))
        if mechanism is not None and str(mechanism) != str(self.privacy.get("mechanism")):
            bad.append(f"mechanism: policy {self.privacy.get('mechanism')}, release call {mechanism}")
        if bad:
            raise ValueError("policy configuration differs from the runtime noise calibration; "
                             "refusing to release: " + "; ".join(bad))


def policy_from_artifact(artifact: Mapping, task: str) -> TaskPolicy:
    """Build the task policy from a frozen deployment artifact (decision, allocation, and the
    complete privacy configuration). Raises if that configuration differs from the runtime."""
    d = artifact["tasks"][task]
    pr = artifact["privacy"]
    privacy = {"mechanism": pr.get("mechanism"), "total_epsilon": pr.get("total_epsilon"),
               "query_epsilon": pr.get("query_epsilon"), "delta_total": pr.get("delta_total"),
               "C": pr.get("C"), "sensitivity": pr.get("sensitivity", {})}
    if "regime_cutoffs" in pr:
        privacy["regime_cutoffs"] = pr["regime_cutoffs"]
    return TaskPolicy(release_metadata=bool(d["accept"]), allocations=d["allocation"], privacy=privacy)


def select_budgets(Y: float, public_allocations: Mapping[str, Mapping[str, float]]) -> Dict[str, float]:
    """Field presence and budgets for one cell. Inputs: released Y and the public table only."""
    tier = P.assign_tier_from_Y(Y)
    return {f: float(b) for f, b in public_allocations[tier].items() if b > P.ALLOCATION_EPS}


def _release_cell_core(cell_data: pd.DataFrame, policy: TaskPolicy, mechanism: str,
                       rng_query: np.random.Generator, rng_meta: np.random.Generator,
                       Y_override=None) -> dict:
    """Shared core. Not part of the operational API (see release_testing.py for tests)."""
    policy.validate(mechanism)                         # re-validated immediately before release
    T, Y, nu = P.run_base_mechanism(cell_data, mechanism, policy.query_epsilon, rng_query)
    if Y_override is not None:
        Y, nu = float(Y_override), float(Y_override) - T
    budgets = select_budgets(Y, policy.allocations) if policy.release_metadata else {}   # S1-S2
    traces = P.generate_metadata(cell_data, T, Y, nu, mechanism, budgets, rng_meta) if budgets else {}
    return {"Y": float(Y), "regime": P.assign_tier_from_Y(Y), "query_epsilon": policy.query_epsilon,
            "budgets": budgets, "metadata": {f: float(traces[f]) for f in budgets}}


def release_cell(cell_data: pd.DataFrame, policy: TaskPolicy, mechanism: str) -> dict:
    """Operational release of one cell, with fresh entropy."""
    rng = np.random.default_rng()
    return _release_cell_core(cell_data, policy, mechanism, rng, rng)


def release_grid(target_cells: Mapping[Tuple[int, int], pd.DataFrame], grid_size: int,
                 policy: TaskPolicy, mechanism: str) -> list:
    """Operational release of EVERY public grid cell; unoccupied cells are released as empty."""
    out = []
    for x in range(grid_size):
        for y in range(grid_size):
            rec = release_cell(target_cells.get((x, y), EMPTY_CELL), policy, mechanism)
            rec.update({"cell_x": x, "cell_y": y})
            out.append(rec)
    return out
