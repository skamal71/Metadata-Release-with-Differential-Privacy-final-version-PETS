#!/usr/bin/env bash
# Regime-cutoff ablation: the `tasks` comparison under four cutoff rules.
# Run from the repository root.
#
#   bash diagnostics/run_regime_ablation.sh            # both workloads
#   bash diagnostics/run_regime_ablation.sh mobility   # mobility only
#   bash diagnostics/run_regime_ablation.sh acs        # ACS only
#
# Mobility needs the SF and Rome traces in their usual place, and the corrected run's
# block-size result (evaluation_results/decision/exp_block_size_gaussian.json): the spatial
# blocks of the Rome cross-fit follow the measured dependence range, exactly as in
# run_decision_experiments.sh. ACS needs data/acs and the published reference file.
#
# Outputs: evaluation_results/regime_ablation/{mobility,acs}/<variant>/ and a summary CSV.
# "current" reruns the primary cutoffs in the same harness, so every variant is compared
# with a reference produced the same way; the run stops unless "current" reproduces the
# primary run's results exactly (diagnostics/check_reproduction.py).
set -euo pipefail
ROOT=evaluation_results/regime_ablation
WHICH="${1:-both}"
BLOCK_JSON=evaluation_results/decision/exp_block_size_gaussian.json
if [[ "$WHICH" != "acs" ]]; then
  [[ -f "$BLOCK_JSON" ]] || { echo "missing $BLOCK_JSON (from the corrected run's block-size step)"; exit 1; }
  export DP_BLOCK=$(python3 -c "import json; print(json.load(open('$BLOCK_JSON'))['recommended_block'])")
  echo "mobility block side from the corrected run's dependence range: $DP_BLOCK"
fi
# current = the primary rule (Dalenius-Hodges since correction #12); alternatives: a single
# pooled regime, equal-frequency tertiles, and the original fixed cutoffs (30 / 200)
if [[ "$WHICH" != "mobility" ]]; then
  DEP_JSON=evaluation_results/acs_income/acs_dependence.json
  [[ -f "$DEP_JSON" ]] || { echo "missing $DEP_JSON (from the primary ACS run's dependence test)"; exit 1; }
  ACS_BLOCKS=$(python3 -c "import json; print('clusters' if json.load(open('$DEP_JSON'))['use_clusters'] else 'single')")
  echo "ACS blocks from the primary run's dependence test: $ACS_BLOCKS"
fi
for v in current pooled tertiles original; do
  if [[ "$WHICH" != "acs" ]]; then
    echo "=== mobility: $v"
    rm -rf "$ROOT/mobility/$v"
    python diagnostics/regime_ablation.py --variant "$v" --step tasks --out "$ROOT/mobility/$v"
    if [[ "$v" == "current" ]]; then
      # stop unless the harness reproduces the primary run exactly
      python diagnostics/check_reproduction.py "$ROOT/mobility/current" evaluation_results/decision
    fi
  fi
  if [[ "$WHICH" != "mobility" ]]; then
    echo "=== acs: $v"
    # blocks as decided by the primary run's dependence test (major groups or single occupations)
    python -m extensions.acs_income.run tasks --out "$ROOT/acs/$v" --blocks "$ACS_BLOCKS" --regimes "$v"
    if [[ "$v" == "current" ]]; then
      python diagnostics/check_reproduction.py "$ROOT/acs/current" evaluation_results/acs_income
    fi
  fi
done
python diagnostics/regime_ablation_summary.py "$ROOT"
