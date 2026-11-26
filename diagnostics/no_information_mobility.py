"""No-information baseline for the mobility workload (diagnostic only; the core is unchanged).

  DP_RESULTS_DIR=evaluation_results/decision python diagnostics/no_information_mobility.py

Loads San Francisco (source) and Rome (target) exactly as the decision experiments do, with
the same support thresholds, clipping thresholds, and cost ratios, and scores the
no-information decision of diagnostics/no_information.py. Writes
exp_no_information_<mechanism>.csv next to the decision results.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

import decision_experiments as DE  # noqa: E402
from diagnostics.no_information import no_information_rows  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sf", default=DE.P.SF_PATH)
    ap.add_argument("--rome", default=DE.P.ROME_PATH)
    a = ap.parse_args()
    P, R = DE.P, DE.R
    sf, rome = DE.sf_cells(a.sf), DE.rome_cells(a.rome)
    DE.set_support_thresholds(sf)
    share = R.SUPPORT_SHARE_PRIMARY
    n_sf = float(DE._nreq(R.SF_FLEET, share))
    n_rome = float(DE._nreq(R.ROME_FLEET_PUBLISHED, share))
    rows = no_information_rows(sf, {"Rome (transferred from SF)": rome}, P.C, n_sf,
                               {"Rome (transferred from SF)": n_rome}, R.ABLATION_TAU, R.CLIPPING_TAU,
                               R.ABLATION_COST_RATIOS)
    df = pd.DataFrame(rows).replace({"source (in-domain)": "SF (in-domain)"})
    df.insert(0, "support_n", [n_sf if e.startswith("SF") else n_rome for e in df.evaluated_on])
    path = DE.OUT / f"exp_no_information_{P.MECHANISM}.csv"
    df.to_csv(path, index=False)
    print(f"support thresholds: n_SF = {n_sf:.0f}, n_Rome = {n_rome:.0f}")
    print(f"[exp_no_information] -> {path}")
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
