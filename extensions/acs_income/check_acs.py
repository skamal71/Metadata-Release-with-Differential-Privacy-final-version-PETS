"""Fast checks of the ACS extension on synthetic data (no download, no gate runs).

  python extensions/acs_income/check_acs.py

Each derived setting is recomputed independently from its rule and compared.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from extensions.acs_income import acs_data as AD, acs_workload as W, prereg_acs as RA  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))


# 1. Population filter
defs = AD.synthetic_definitions()
raw = AD.synthetic_persons(defs, 5000, 40000.0, seed=3)
kept = AD.apply_population_filter(raw)
expect = int(((raw.AGEP > 16) & (raw.PINCP > 100) & (raw.WKHP > 0) & (raw.PWGTP >= 1)).sum())
check("ACSIncome filter keeps exactly the qualifying records", len(kept) == expect, f"{len(kept)} of {len(raw)}")

# 2. Public groups
g = AD.public_groups(defs)
check("public groups: every non-missing dictionary code, N/A excluded",
      len(g) == 121 and 9920 in set(g.code) and g.code.is_unique)
check("major group = label prefix", g.loc[g.code == 10, "major_group"].item() == "MGR"
      and g.loc[g.code == 9920, "major_group"].item().startswith("Unemployed"))

# 3. Install in a fresh process and verify the derived settings there
probe = r'''
import json, math, sys, numpy as np
sys.path.insert(0, %r)
from extensions.acs_income import acs_workload as W, prereg_acs as RA, acs_data as AD
prep = W.prepare(None, False, synthetic=True)
DE = W.install(prep, %r, use_clusters=True)
P, R = DE.P, DE.R
src, tgt, groups = DE.sf_cells(None), DE.rome_cells(None), prep["groups"]
# Regime cutoffs, recomputed independently: the source's released Y, generated here directly,
# and the Dalenius-Hodges rule from the separate implementation in diagnostics/regime_ablation.
sys.path.insert(0, %r)
from diagnostics.regime_ablation import dalenius_hodges as DH
rng = np.random.default_rng(P.RANDOM_SEED)
ys = np.array([P.run_base_mechanism(r["cd"], P.MECHANISM, R.QUERY_BUDGET, rng)[1]
               for r in src if r["N"] > 0 for _ in range(P.CALIBRATION_DRAWS_PER_CELL)])
q = DH(ys)
import mobility_data as Mo
out = {"C_ok": math.isclose(P.C, float(np.quantile(prep["src"]["PINCP"], 0.5))),
       "sens_ok": P.SENSITIVITY["tau_sens"] == P.C and P.SENSITIVITY["tau_row_contrib"] == P.C,
       "all_groups": len(src) == len(groups) == len(tgt),
       "empty_present": any(r["N"] == 0 for r in src),
       "T_ok": all(math.isclose(r["T"], float(np.clip(r["cd"]["pings"], 0, P.C).sum())) for r in tgt),
       "cutoffs_ok": math.isclose(P.TIER_CUTOFFS["rural_max"], q[0]) and math.isclose(P.TIER_CUTOFFS["suburban_max"], q[1]),
       "shares": [sum(y <= q[0] for y in ys) / len(ys), sum(y <= q[1] for y in ys) / len(ys)], "n_ys": len(ys),
       "k_ok": DE.k_for(DE.GRID * DE.GRID) == int(round(0.05 * len(groups))),
       "fleet_ok": R.SF_FLEET == prep["F_src"] and R.ROME_FLEET_PUBLISHED == prep["F_tgt"],
       "provenance": Mo.settings()["workload"], "src_id": Mo._source_id(None),
       "src_id_again": W.acs_source_id(prep)}
print("JSON" + json.dumps(out))
'''
with tempfile.TemporaryDirectory() as tmp:
    res = subprocess.run([sys.executable, "-c", probe % (str(REPO), tmp, str(REPO))], capture_output=True, text=True,
                         env={**os.environ, "DP_MECHANISM": "gaussian"})
    line = next((l for l in res.stdout.splitlines() if l.startswith("JSON")), None)
    if line is None:
        check("install in a fresh process", False, res.stderr[-400:])
    else:
        import json
        o = json.loads(line[4:])
        check("C = source median, and the range/maximum sensitivities follow C", o["C_ok"] and o["sens_ok"])
        check("every public group is released in both states, empty ones included",
              o["all_groups"] and o["empty_present"])
        check("T is the clipped sum of each group's contributions", o["T_ok"])
        check("regime cutoffs = the core's Dalenius-Hodges rule on the source, recomputed independently",
              o["cutoffs_ok"],
              "shares below the cutoffs " + ", ".join(f"{x:.4f}" for x in o["shares"]) + f" (n = {o['n_ys']} released Y)")
        check("hotspot k = 5% of the public groups", o["k_ok"])
        check("population sizes replace the fleets in the support rule", o["fleet_ok"])
        check("the frozen artifact records the ACS settings and input identity",
              o["provenance"] == "acs_income" and o["src_id"] == o["src_id_again"])

# 4. Histogram exclusion and the import guard (fresh processes)
guard = subprocess.run([sys.executable, "-c",
                        f"import sys; sys.path.insert(0, {str(REPO)!r}); import dp_metadata_pipeline; "
                        "from extensions.acs_income import acs_workload as W; "
                        "W.install(W.prepare(None, False, synthetic=True), '/tmp/x')"],
                       capture_output=True, text=True)
check("install refuses to run after the core was imported with another clipping bound",
      guard.returncode != 0 and "imported before the ACS configuration" in guard.stderr)
check("histogram baseline excluded until decided", RA.ACS_INCLUDE_HISTOGRAM_BASELINE is False)

# 5. ICC estimator: exact on constructed data
z = np.repeat([0.0, 1.0, 2.0, 3.0], 5)
check("ICC = 1 when units are identical within clusters", math.isclose(W.icc_oneway(z, np.repeat(range(4), 5)), 1.0))
rng = np.random.default_rng(0)
zz = rng.normal(size=4000)
check("ICC is near 0 without cluster structure", abs(W.icc_oneway(zz, rng.integers(0, 40, 4000))) < 0.02)
# balanced closed form: ICC(1) = (MSB - MSW) / (MSB + (n - 1) MSW)
zb = rng.normal(size=60) + np.repeat(rng.normal(size=6), 10)
cl = np.repeat(range(6), 10)
m = np.array([zb[cl == i].mean() for i in range(6)])
msb = 10 * np.sum((m - zb.mean()) ** 2) / 5
msw = sum(np.sum((zb[cl == i] - m[i]) ** 2) for i in range(6)) / 54
check("ICC matches the balanced closed form", math.isclose(W.icc_oneway(zb, cl), (msb - msw) / (msb + 9 * msw)))

# 6. Published population sizes: refuse a missing or malformed reference
import json as _json
from extensions.acs_income import public_reference as PR
with tempfile.TemporaryDirectory() as tmp:
    pth = Path(tmp) / "ref.json"
    try:
        PR.load(pth); missing_ok = False
    except FileNotFoundError:
        missing_ok = True
    pth.write_text(_json.dumps({"table": "B99999", "year": 2018, "values": {"CA": 1, "TX": 1}}))
    try:
        PR.load(pth); wrong_ok = False
    except ValueError:
        wrong_ok = True
    pth.write_text(_json.dumps({"table": "B00001", "year": 2018, "values": {"CA": 400000, "TX": 280000}}))
    good = PR.load(pth)
check("published population sizes: a missing or malformed reference is refused, a valid one is read",
      missing_ok and wrong_ok and good == {"CA": 400000, "TX": 280000})

# 7. No-information baseline: exact on constructed groups
sys.path.insert(0, str(REPO))
import pandas as _pd
from diagnostics.no_information import no_information_rows
def _cell(contribs):
    return {"N": float(len(contribs)), "cd": _pd.DataFrame({"pings": np.asarray(contribs, float)})}
# source: 3 of 4 groups meet n = 2 (prevalence 0.75 >= cutoff 0.5 -> certify all)
src = [_cell([1, 1]), _cell([1, 1, 1]), _cell([9, 9]), _cell([1])]
tgt = [_cell([1]), _cell([1]), _cell([1, 1]), _cell([1])]           # target prevalence 0.25
rows = no_information_rows(src, {"t": tgt}, C=5.0, n_source=2, n_targets={"t": 2}, tau_values=[0.5],
                           primary_tau=0.5, cost_ratios=[1.0, 4.0])
r1 = [r for r in rows if r["task"] == "support" and r["cost_ratio_FP_to_FN"] == 1.0 and r["evaluated_on"] == "t"][0]
r4 = [r for r in rows if r["task"] == "support" and r["cost_ratio_FP_to_FN"] == 4.0 and r["evaluated_on"] == "t"][0]
rc = [r for r in rows if r["task"] == "clipping" and r["cost_ratio_FP_to_FN"] == 1.0 and r["evaluated_on"] == "source (in-domain)"][0]
check("no-information baseline: Bayes constant decision and its loss, exactly",
      r1["decision"] == "certify all" and math.isclose(r1["loss"], 0.75)          # cert all, 1 * (1 - 0.25)
      and r4["decision"] == "certify none" and math.isclose(r4["loss"], 0.25)     # cutoff 0.8 > 0.75
      and rc["decision"] == "certify none" and math.isclose(rc["prevalence"], 0.25) and math.isclose(rc["loss"], 0.25),
      f"loss {r1['loss']:.2f} / {r4['loss']:.2f}; clipping prevalence {rc['prevalence']:.2f}")

print(f"\n{sum(results)} of {len(results)} checks passed")
sys.exit(0 if all(results) else 1)
