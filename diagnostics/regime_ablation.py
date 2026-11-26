"""Ablation of the regime cutoffs (diagnostic only; the core is unchanged).

What: the analyst model and the metadata allocation are fitted separately in three public
regimes of the released answer Y, split by two cutoffs. Since correction #12 (CORRECTIONS.md)
the primary cutoffs come from the Dalenius-Hodges rule on the public source's released Y
(dp_metadata_pipeline.set_regime_cutoffs); earlier versions used Y <= 30 and Y <= 200 from
the original design. This module reruns a core step with the cutoffs replaced by an
alternative rule, to show whether any conclusion depends on the rule.

Why: the regime rule is a modeling choice, so an ablation shows whether the results hinge on
it. Every variant is computed on the public source only, so none costs privacy.

Variants (each applied to the same sample of the source's released Y: 20 simulated query
releases per occupied group, as in the analyst's calibration, Section 5.2, with the core's
query mechanism, query budget, and public seed):
  current           the cutoffs of the primary run (Dalenius-Hodges), unchanged
  pooled            one regime (both cutoffs at +inf, so every row falls in the first
                    regime): a single model fitted on all rows, which tests whether
                    stratifying by Y matters at all
  tertiles          equal-frequency strata: cutoffs at the 1/3 and 2/3 quantiles
  original          the cutoffs used before correction #12: Y <= 30 * C / 5 and Y <= 200 * C / 5 in
                    mobility (from the original design), and in ACS the same percentiles of
                    the source's released Y (the 933 / 6,880 and 1,868 / 6,880 San Francisco
                    calibration rows below those cutoffs)
  dalenius-hodges   minimum-variance strata by the cumulative square-root-of-frequency rule
                    (Dalenius & Hodges, JASA 1959; Cochran, Sampling Techniques, 1977,
                    Sec. 5A.7): cutoffs where cum sqrt(f) reaches 1/3 and 2/3 of its total,
                    on a histogram whose bin width is the Freedman-Diaconis rule
                    2 IQR n^(-1/3) (Freedman & Diaconis 1981)

Mobility:
  python diagnostics/regime_ablation.py --variant tertiles --step tasks \
      --out evaluation_results/regime_ablation/mobility/tertiles
ACS: the extension's runner takes --regimes VARIANT (see extensions/acs_income/run.py).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, Sequence

import numpy as np

VARIANTS = ("current", "pooled", "tertiles", "dalenius-hodges", "original")
RELEASES_PER_GROUP = 20        # as in the analyst's calibration (Section 5.2: 20 per cell)


def released_Y(cells: Sequence[dict], P, R) -> np.ndarray:
    """The source's released Y: RELEASES_PER_GROUP query releases per occupied group, with
    the core's query mechanism at the query budget and the core's public seed."""
    rng = np.random.default_rng(P.RANDOM_SEED)
    return np.array([P.run_base_mechanism(c["cd"], P.MECHANISM, R.QUERY_BUDGET, rng)[1]
                     for c in cells if c["N"] > 0 for _ in range(RELEASES_PER_GROUP)], float)


def dalenius_hodges(y: np.ndarray, strata: int = 3) -> list:
    """Cutoffs by the cum-sqrt(f) rule on a Freedman-Diaconis histogram of y."""
    q25, q75 = np.quantile(y, [0.25, 0.75])
    h = 2.0 * (q75 - q25) * len(y) ** (-1.0 / 3.0)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Freedman-Diaconis bin width is not positive")
    edges = np.arange(y.min(), y.max() + h, h)
    f, edges = np.histogram(y, bins=edges)
    c = np.cumsum(np.sqrt(f))
    targets = c[-1] * np.arange(1, strata) / strata
    # boundary = upper edge of the first bin whose cumulative sqrt(f) reaches each target
    return [float(edges[int(np.searchsorted(c, t)) + 1]) for t in targets]


ORIGINAL_QUANTILES = (933 / 6880, (933 + 935) / 6880)


def cutoffs_for(variant: str, y: np.ndarray, current: Dict[str, float], workload: str = "mobility",
                C: float = 5.0) -> Dict[str, float]:
    if variant == "original":
        if workload == "mobility":
            q1, q2 = 30.0 * C / 5.0, 200.0 * C / 5.0
        else:
            q1, q2 = (float(v) for v in np.quantile(y, ORIGINAL_QUANTILES))
    elif variant == "current":
        q1, q2 = current["rural_max"], current["suburban_max"]
    elif variant == "pooled":
        # "no boundary": the largest finite float, so every released Y falls in the first
        # regime; finite, because the core treats non-finite cutoffs as not set
        q1 = q2 = float(np.finfo(float).max)
    elif variant == "tertiles":
        q1, q2 = (float(v) for v in np.quantile(y, [1 / 3, 2 / 3]))
    elif variant == "dalenius-hodges":
        q1, q2 = dalenius_hodges(y)
    else:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    return {"rural_max": q1, "suburban_max": q2}


def apply(variant: str, source_cells: Sequence[dict], P, R, out: Path, workload: str = "mobility") -> dict:
    """Replace P.TIER_CUTOFFS by the variant's cutoffs, pin them for the rest of the process,
    and record them in out/.

    Since correction #12 the core derives the cutoffs whenever the public source is loaded
    (P.load_sf_cells calls P.set_regime_cutoffs), which would silently overwrite a
    substitution. The core's derivation is therefore replaced, in this process only, by one
    that reinstalls the variant's cutoffs; verify_pinned() confirms they held."""
    y = released_Y(source_cells, P, R)
    current = dict(P.TIER_CUTOFFS)
    new = cutoffs_for(variant, y, current, workload, P.C)
    P.TIER_CUTOFFS.update(new)
    pinned = dict(new)

    def _pinned_set_regime_cutoffs(*_a, **_k):
        P.TIER_CUTOFFS.update(pinned)
        return dict(P.TIER_CUTOFFS)
    P.set_regime_cutoffs = _pinned_set_regime_cutoffs
    P._ABLATION_PINNED_CUTOFFS = pinned
    share = {t: float(np.mean(m)) for t, m in (("Rural", y <= new["rural_max"]),
             ("Suburban", (y > new["rural_max"]) & (y <= new["suburban_max"])),
             ("Urban", y > new["suburban_max"]))}
    rec = {"variant": variant, "workload": workload,
           "cutoffs": {k: (None if v >= np.finfo(float).max else v) for k, v in new.items()},
           "primary_cutoffs": current, "released_Y_rows": int(len(y)), "regime_shares": share}
    out.mkdir(parents=True, exist_ok=True)
    (out / "regime_variant.json").write_text(json.dumps(rec, indent=2))
    return rec


def verify_pinned(P) -> None:
    """Stop unless the cutoffs in force are still the pinned variant's."""
    pinned = getattr(P, "_ABLATION_PINNED_CUTOFFS", None)
    if pinned is not None and dict(P.TIER_CUTOFFS) != pinned:
        raise SystemExit(f"regime ablation: the cutoffs in force {dict(P.TIER_CUTOFFS)} differ from the "
                         f"variant's {pinned}; the step did not run under the variant")
    if pinned is not None:
        print(f"verified: the step ran under the variant's cutoffs {pinned}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--step", choices=["tasks", "gate", "gate-indomain", "situations"], required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sf", default=None)
    ap.add_argument("--rome", default=None)
    a = ap.parse_args()
    os.environ["DP_RESULTS_DIR"] = str(a.out)        # before the core is imported
    if "DP_BLOCK" not in os.environ:
        raise SystemExit("set DP_BLOCK to the primary run's block side (run_regime_ablation.sh reads it "
                         "from evaluation_results/decision/exp_block_size_gaussian.json)")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import decision_experiments as DE
    P, R = DE.P, DE.R
    sf_path, rome_path = a.sf or P.SF_PATH, a.rome or P.ROME_PATH
    rec = apply(a.variant, DE.sf_cells(sf_path), P, R, a.out)
    print(json.dumps(rec, indent=2))
    step = {"tasks": DE.cmd_tasks, "gate": DE.cmd_gate, "gate-indomain": DE.cmd_gate_indomain,
            "situations": DE.cmd_situations}[a.step]
    step(argparse.Namespace(rome=rome_path, sf=sf_path))
    verify_pinned(P)


if __name__ == "__main__":
    main()
