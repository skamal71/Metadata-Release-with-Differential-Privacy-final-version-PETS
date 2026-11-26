"""Run one step of the ACS occupation-income experiment on the unchanged core pipeline.

  python -m extensions.acs_income.run STEP [--root DIR] [--download] [--synthetic]
                                           [--out DIR] [--blocks auto|clusters|single]

Each step runs in a fresh process (the core reads the clipping bound at import). The order,
mirroring run_decision_experiments.sh, is in run_acs.sh:
  dependence          within-major-group dependence test; decides the blocks
  heldout-calibration tasks  gate  gate-indomain  situations   (core commands, unchanged)
Blocks default to the dependence test's decision ('auto'); the blocking sensitivity reruns
the gate steps with the other blocking, as the mobility suite reruns them at the alternative
block side.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import acs_workload as W

CORE_STEPS = {"heldout-calibration": "cmd_heldout_calibration", "tasks": "cmd_tasks",
              "gate": "cmd_gate", "gate-indomain": "cmd_gate_indomain", "situations": "cmd_situations"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["dependence", *CORE_STEPS, "no-information", "relabel"])
    ap.add_argument("--root", default="data/acs", help="Folktables data directory")
    ap.add_argument("--download", action="store_true", help="let Folktables download the PUMS files")
    ap.add_argument("--synthetic", action="store_true", help="synthetic data in the PUMS schema (tests only)")
    ap.add_argument("--out", default="evaluation_results/acs_income")
    ap.add_argument("--blocks", choices=["auto", "clusters", "single"], default="auto")
    ap.add_argument("--regimes", choices=["current", "pooled", "tertiles", "dalenius-hodges", "original"], default="current",
                    help="regime-cutoff ablation (diagnostics/regime_ablation.py); 'current' is the primary run")
    a = ap.parse_args()

    out = Path(a.out)
    if a.step == "relabel":
        relabel(out)
        return
    if a.step == "dependence":
        use_clusters = True                       # irrelevant to the test (it works per unit)
    elif a.blocks == "auto":
        dep = out / "acs_dependence.json"
        if not dep.exists():
            raise SystemExit("run the 'dependence' step first: the blocks follow its decision")
        use_clusters = bool(json.loads(dep.read_text())["use_clusters"])
    else:
        use_clusters = a.blocks == "clusters"

    prep = W.prepare(a.root, a.download, synthetic=a.synthetic)
    DE = W.install(prep, str(out), use_clusters=use_clusters)
    if a.regimes != "current":
        apply_regime_variant(DE, a.regimes, out)
    if a.step == "no-information":
        no_information(DE, prep, out)
    elif a.step == "dependence":
        rec = W.dependence_test(DE, str(out))
        print(json.dumps({k: v for k, v in rec.items()}, indent=2, default=float))
    else:
        getattr(DE, CORE_STEPS[a.step])(argparse.Namespace(rome=None, sf=None))
        if a.regimes != "current":
            from diagnostics import regime_ablation as RAB
            RAB.verify_pinned(DE.P)


def apply_regime_variant(DE, variant: str, out: Path) -> None:
    """Replace the regime cutoffs by an ablation variant, and make the provenance and the
    manifest report the substituted cutoffs rather than the primary ones."""
    import sys as _sys
    _sys.path.insert(0, str(W.REPO))
    from diagnostics import regime_ablation as RAB
    rec = RAB.apply(variant, DE.sf_cells(None), DE.P, DE.R, out, workload="acs")
    import mobility_data as Mo
    base = Mo.settings
    Mo.settings = lambda: {**base(), "regime_cutoffs": list(rec["cutoffs"].values()), "regime_variant": variant}
    mpath = out / "acs_manifest.json"
    m = json.loads(mpath.read_text())
    m.update({"regime_cutoffs": list(rec["cutoffs"].values()), "regime_variant": variant})
    m.pop("regime_quantiles", None)
    mpath.write_text(json.dumps(m, indent=2))
    print(json.dumps(rec, indent=2))


def no_information(DE, prep: dict, out: Path) -> None:
    """The no-information baseline (diagnostics/no_information.py) for both decisions, with
    the core's own support thresholds, clipping thresholds, and cost ratios."""
    import pandas as pd
    import sys as _sys
    _sys.path.insert(0, str(W.REPO))
    from diagnostics.no_information import no_information_rows
    P, R = DE.P, DE.R
    src, tgt = DE.sf_cells(None), DE.rome_cells(None)
    DE.set_support_thresholds(src)
    share = R.SUPPORT_SHARE_PRIMARY
    n_src, n_tgt = float(DE._nreq(prep["F_src"], share)), float(DE._nreq(prep["F_tgt"], share))
    rows = no_information_rows(src, {"TX (transferred from CA)": tgt}, P.C, n_src,
                               {"TX (transferred from CA)": n_tgt}, R.ABLATION_TAU, R.CLIPPING_TAU,
                               R.ABLATION_COST_RATIOS)
    df = pd.DataFrame(rows).replace({"source (in-domain)": "CA (in-domain)"})
    df.insert(0, "support_n", [n_src if e.startswith("CA") else n_tgt for e in df.evaluated_on])
    path = out / f"exp_no_information_{P.MECHANISM}.csv"
    df.to_csv(path, index=False)
    print(f"[exp_no_information] -> {path}")
    print(df.round(4).to_string(index=False))


LABELS = {"SF": "CA", "Rome": "TX"}     # core setting names -> ACS states (source, target)


def relabel(out: Path) -> None:
    """Rewrite the core's fixed setting names in the ACS outputs (string cells only; column
    names and numbers unchanged) and record the mapping in the manifest."""
    import re
    import pandas as pd
    pat = re.compile(r"\b(" + "|".join(LABELS) + r")\b")
    n = 0
    for f in sorted(out.rglob("*.csv")):
        df = pd.read_csv(f)
        obj = [c for c in df.columns if df[c].map(lambda v: isinstance(v, str)).any()]
        if len(obj):
            df[obj] = df[obj].apply(lambda col: col.map(lambda v: pat.sub(lambda m: LABELS[m.group(1)], v)
                                                          if isinstance(v, str) else v))
            df.to_csv(f, index=False)
            n += 1
    for man in out.rglob("acs_manifest.json"):
        rec = json.loads(man.read_text())
        rec["output_labels"] = {"source (core label SF)": "CA", "target (core label Rome)": "TX"}
        man.write_text(json.dumps(rec, indent=2))
    print(f"relabelled {n} CSV files under {out}")


if __name__ == "__main__":
    main()
