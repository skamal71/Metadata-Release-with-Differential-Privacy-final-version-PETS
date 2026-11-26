"""Run the unchanged core pipeline on the ACS occupation-income workload.

Nothing in the core modules is edited. This adapter (1) loads ACS data and derives the
public settings from the source state, (2) sets the clipping bound through the core's own
environment variable before the core is imported, and (3) supplies, at runtime, the pieces
of the core that are specific to the mobility workload:

  core (mobility)                        ACS replacement
  -------------------------------------  ----------------------------------------------------
  sf_cells / rome_cells (GPS grid cells)  occupation groups of the source / target state
  grid geometry, empty-cell padding       every public OCCP code is a record (empty included)
  GRID*GRID (public cells, sets k)        number of public groups (k keeps its 5% share)
  grid_cells_in(partition)               groups in the partition (equal on a full grid)
  spatial blocks                          major groups or single occupations (dependence test)
  regime cutoffs                          the core's rule (Dalenius-Hodges) on the ACS source
  published fleets                        total PUMS person records per state (see below)
  private histogram baseline              excluded (defined for integer contributions)

Every substitution and its basis is listed in PREREG_ACS.md.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import acs_data as AD
from . import prereg_acs as RA
from . import public_reference as PR

REPO = Path(__file__).resolve().parents[2]
_CORE = ("dp_metadata_pipeline", "prereg", "decision_experiments", "analysis_experiments")


# ---------------------------------------------------------------------------------------
# 1. Data and public settings (no core import)
# ---------------------------------------------------------------------------------------
def prepare(root: Optional[str], download: bool, synthetic: bool = False,
            clip_quantile: float = RA.ACS_CLIP_QUANTILE_PRIMARY) -> dict:
    if synthetic:
        defs = AD.synthetic_definitions()
        src_raw = AD.synthetic_persons(defs, 24000, 45000.0, seed=1)
        tgt_raw = AD.synthetic_persons(defs, 18000, 38000.0, seed=2)
    else:
        defs = AD.load_definitions(root, download)
        src_raw = AD.load_persons(RA.ACS_SOURCE_STATE, root, download)
        tgt_raw = AD.load_persons(RA.ACS_TARGET_STATE, root, download)
    groups = AD.public_groups(defs)
    src, tgt = AD.apply_population_filter(src_raw), AD.apply_population_filter(tgt_raw)
    # Population size F: a published, externally fixed value (Census table B00001), never a
    # count of the records themselves (see public_reference.py). Synthetic test data have no
    # published value, so their own record counts stand in (tests only).
    if synthetic:
        F_src, F_tgt, F_basis = float(len(src_raw)), float(len(tgt_raw)), "synthetic record counts (tests only)"
    else:
        pub = PR.load()
        F_src, F_tgt = float(pub[RA.ACS_SOURCE_STATE]), float(pub[RA.ACS_TARGET_STATE])
        F_basis = f"published {RA.ACS_POPULATION_SIZE['year']} ACS 1-year table {RA.ACS_POPULATION_SIZE['table']}"
    return {"groups": groups, "src": src, "tgt": tgt, "root": root,
            "F_src": F_src, "F_tgt": F_tgt, "F_basis": F_basis,
            "C": AD.clipping_bound(src, clip_quantile), "clip_quantile": clip_quantile,
            "synthetic": synthetic}


# ---------------------------------------------------------------------------------------
# 2. Install into the core (runtime substitution only)
# ---------------------------------------------------------------------------------------
def _records(persons: pd.DataFrame, groups: pd.DataFrame, F: float, C: float,
             block_of: Dict[int, int]) -> List[dict]:
    contrib = AD.contributions_by_group(persons, groups)
    out = []
    for i, row in groups.reset_index(drop=True).iterrows():
        p = contrib[int(row.code)].astype(float)
        out.append({"idx": int(i), "cd": pd.DataFrame({"pings": p}), "F": F,
                    "T": float(np.clip(p, 0.0, C).sum()), "T_raw": float(p.sum()), "N": float(len(p)),
                    "stratum": "Occupied" if len(p) else "Empty", "x": -1, "y": -1,
                    "block": int(block_of[int(row.code)]), "occp": int(row.code),
                    "major_group": row.major_group})
    return out


ACS_PARSER_VERSION = "acs-1"


def acs_source_id(prep: dict) -> str:
    """Identity of the ACS input, by the same rule as the mobility caches: a parser-version
    tag plus each input file's resolved path, size and modification time (the Folktables
    PUMS files of both states and the data dictionary). Synthetic data: its generator."""
    h = hashlib.sha256(f"{ACS_PARSER_VERSION}|{RA.ACS_SURVEY_YEAR}|{RA.ACS_HORIZON}".encode())
    if prep["synthetic"]:
        h.update(b"|synthetic|defs:120:0|src:24000:45000:1|tgt:18000:38000:2")
        return h.hexdigest()
    root = Path(prep["root"]).resolve()
    files = sorted(root.rglob("*.csv")) + sorted(root.rglob("public_reference_*.json"))
    if not files:
        raise FileNotFoundError(f"no ACS files under {root}; the artifact must fingerprint its input")
    for f in files:
        st = f.stat()
        h.update(f"|{f.relative_to(root)}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()


def block_assignment(groups: pd.DataFrame, use_clusters: bool) -> Dict[int, int]:
    """Blocks = major groups (dependence present) or single occupations (absent)."""
    if use_clusters:
        ids = {m: k for k, m in enumerate(sorted(groups["major_group"].unique()))}
        return {int(c): ids[m] for c, m in zip(groups["code"], groups["major_group"])}
    return {int(c): k for k, c in enumerate(groups["code"])}


def install(prep: dict, results_dir: str, use_clusters: bool = True):
    """Configure the core for ACS and return the decision_experiments module."""
    if any(m in sys.modules for m in _CORE):
        raise RuntimeError("core modules were imported before the ACS configuration; the "
                           "clipping bound would not take effect. Run the ACS entry point fresh.")
    os.environ["DP_CLIP"] = repr(prep["C"])
    os.environ["DP_RESULTS_DIR"] = results_dir
    sys.path.insert(0, str(REPO))
    import dp_metadata_pipeline as P
    import prereg as R
    import decision_experiments as DE
    assert math.isclose(P.C, prep["C"]), "clipping bound not applied"

    groups = prep["groups"]
    blocks = block_assignment(groups, use_clusters)
    src = _records(prep["src"], groups, prep["F_src"], P.C, blocks)
    tgt = _records(prep["tgt"], groups, prep["F_tgt"], P.C, blocks)

    # Regime cutoffs: the core's rule (Dalenius-Hodges on the source's released Y), applied to
    # the ACS source exactly as the core applies it to San Francisco.
    cut = P.set_regime_cutoffs([r["cd"] for r in src])
    q1, q2 = cut["rural_max"], cut["suburban_max"]

    # Fleets -> state population sizes (support threshold n = ceil(s * F)).
    R.SF_FLEET, R.ROME_FLEET_PUBLISHED = prep["F_src"], prep["F_tgt"]

    # Loaders, the public-unit count that sets k, and the per-partition unit count.
    DE.sf_cells = lambda path=None: src
    DE.rome_cells = lambda path=None: tgt
    DE.GRID = math.sqrt(len(groups))                  # GRID*GRID = number of public groups
    DE.grid_cells_in = lambda cells: len(cells)

    # Histogram baseline: excluded until decided (prereg_acs.ACS_INCLUDE_HISTOGRAM_BASELINE).
    _orig = DE._policies
    DE._policies = lambda mq, mB: {k: v for k, v in _orig(mq, mB).items()
                                   if RA.ACS_INCLUDE_HISTOGRAM_BASELINE or "histogram" not in k}

    # Frozen-artifact provenance: the core's artifact records the preprocessing settings and
    # the input identity through mobility_data; in this process they describe the ACS input.
    import mobility_data as Mo
    acs_settings = {"workload": "acs_income", "survey_year": RA.ACS_SURVEY_YEAR, "horizon": RA.ACS_HORIZON,
                    "source": RA.ACS_SOURCE_STATE, "target": RA.ACS_TARGET_STATE, "filter": dict(RA.ACS_FILTER),
                    "contribution": RA.ACS_CONTRIBUTION_VAR, "group": RA.ACS_GROUP_VAR,
                    "weights": RA.ACS_USE_WEIGHTS, "clip_quantile": prep["clip_quantile"], "C": P.C,
                    "regime_cutoffs": [q1, q2], "regime_rule": P.REGIME_RULE,
                    "F_source": prep["F_src"], "F_target": prep["F_tgt"],
                    "F_basis": prep["F_basis"],
                    "blocks": "major groups" if use_clusters else "single occupations",
                    "parser_version": ACS_PARSER_VERSION}
    Mo.settings = lambda: dict(acs_settings)
    Mo._source_id = lambda _path=None: acs_source_id(prep)

    n_occ_src = sum(r["N"] > 0 for r in src)
    manifest = {"workload": "acs_income", "synthetic": prep["synthetic"],
                "survey_year": RA.ACS_SURVEY_YEAR, "source": RA.ACS_SOURCE_STATE, "target": RA.ACS_TARGET_STATE,
                "public_groups": len(groups), "major_groups": int(groups["major_group"].nunique()),
                "occupied_groups_source": int(n_occ_src), "occupied_groups_target": int(sum(r["N"] > 0 for r in tgt)),
                "persons_source": int(len(prep["src"])), "persons_target": int(len(prep["tgt"])),
                "F_source": prep["F_src"], "F_target": prep["F_tgt"], "F_basis": prep["F_basis"],
                "clip_quantile": prep["clip_quantile"], "C": P.C,
                "regime_rule": P.REGIME_RULE, "regime_cutoffs": [q1, q2],
                "hotspot_k": DE.k_for(DE.GRID * DE.GRID), "blocks": "major groups" if use_clusters else "single occupations",
                "n_blocks": len(set(blocks.values())), "histogram_baseline": RA.ACS_INCLUDE_HISTOGRAM_BASELINE}
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    (Path(results_dir) / "acs_manifest.json").write_text(json.dumps(manifest, indent=2))
    return DE


# ---------------------------------------------------------------------------------------
# 3. Dependence test (analogue of the mobility Moran's I rule)
# ---------------------------------------------------------------------------------------
def icc_oneway(z: np.ndarray, cluster: np.ndarray) -> float:
    """One-way random-effects ICC(1) by ANOVA (Shrout & Fleiss 1979), with the n0 adjustment
    for unequal cluster sizes (Snedecor & Cochran's average group size)."""
    labels, inv = np.unique(cluster, return_inverse=True)
    g, N = len(labels), len(z)
    n_i = np.bincount(inv)
    means = np.bincount(inv, weights=z) / n_i
    grand = z.mean()
    msb = np.sum(n_i * (means - grand) ** 2) / (g - 1)
    msw = np.sum((z - means[inv]) ** 2) / (N - g)
    n0 = (N - np.sum(n_i ** 2) / N) / (g - 1)
    den = msb + (n0 - 1) * msw
    return float((msb - msw) / den) if den > 0 else 0.0


def dependence_test(DE, results_dir: str, seed_offset: int = 13) -> dict:
    """Per task, the same residual as the mobility rule (paired metadata-vs-query loss
    difference per unit, regime means removed); test its within-major-group ICC by
    permutation. Clusters are the blocks if any task is significant."""
    A, P, R = DE.A, DE.P, DE.R
    rng = np.random.default_rng(DE.SEED + seed_offset)
    sf = DE.sf_cells(None)
    DE.set_support_thresholds(sf)
    nt = DE._trials()
    mq = A.build_models(sf, DE.MECH, R.QUERY_BUDGET, P.RANDOM_SEED)
    mB = A.build_models(sf, DE.MECH, R.TOTAL_BUDGET, P.RANDOM_SEED)
    cont = A.allocations_from(mq, DE.MECH, R.METADATA_BUDGET, R.QUERY_BUDGET, "full_covariance")
    sq = DE.simulate(sf, mB, R.TOTAL_BUDGET, None, nt)
    sm = DE.simulate(sf, mq, R.QUERY_BUDGET, cont, nt)
    z_by_task = {"estimation": (np.abs(sm["mT"] - sm["T"]) - np.abs(sq["mT"] - sq["T"])).mean(axis=0),
                 "support": (DE._cell_decision_errors(sm, "support") - DE._cell_decision_errors(sq, "support")).mean(axis=0),
                 "clipping": (DE._cell_decision_errors(sm, "clipping") - DE._cell_decision_errors(sq, "clipping")).mean(axis=0)}
    regime = np.array([P.assign_tier_from_Y(c["T"]) for c in sf])
    cluster = np.array([c["major_group"] for c in sf])
    n_perm = 199 if DE.SMOKE else RA.ACS_DEPENDENCE_PERMUTATIONS
    per_task = {}
    for task, z in z_by_task.items():
        resid = z.astype(float).copy()
        for t in np.unique(regime):
            resid[regime == t] -= z[regime == t].mean()
        if np.allclose(resid, 0):
            per_task[task] = {"icc": 0.0, "p_value": 1.0, "note": "no variation"}
            continue
        obs = icc_oneway(resid, cluster)
        perm = np.array([icc_oneway(rng.permutation(resid), cluster) for _ in range(n_perm)])
        p = float((1 + np.sum(perm >= obs)) / (n_perm + 1))           # one-sided: positive ICC
        per_task[task] = {"icc": obs, "p_value": p}
    significant = any(v["p_value"] < RA.ACS_DEPENDENCE_ALPHA for v in per_task.values())
    rec = {"per_task": per_task, "alpha": RA.ACS_DEPENDENCE_ALPHA, "permutations": n_perm,
           "use_clusters": bool(significant),
           "rule": "blocks = major groups if the within-major-group ICC of any task's regime-demeaned "
                   "paired loss difference is significantly positive (permutation test); otherwise "
                   "single occupations", "trials": nt}
    (Path(results_dir) / "acs_dependence.json").write_text(json.dumps(rec, indent=2, default=float))
    return rec
