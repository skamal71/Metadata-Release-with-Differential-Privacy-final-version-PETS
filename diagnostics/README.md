# Diagnostics (outside the core pipeline)

Analyses of saved results or of the loaded data. Nothing here changes the core.

| File | What it computes, and why |
|---|---|
| `no_information.py` | The no-information baseline for the support and clipping decisions: the Bayes action with no release (certify all groups iff the source prevalence is at least c_FP / (c_FP + c_FN); Elkan 2001). It measures how much information the query itself carries about each decision |
| `no_information_mobility.py` | That baseline for San Francisco and Rome (the ACS runner has it as a step) |
| `paired_intervals.py` | Paired 95% intervals for every situation: each release's mean loss, the gated-minus-query difference, and the relative reductions, by the core's percentile bootstrap over repetitions |
| `regime_ablation.py`, `run_regime_ablation.sh`, `regime_ablation_summary.py` | The regime-rule ablation: reruns the `tasks` comparison with the primary Dalenius-Hodges cutoffs replaced by a single pooled regime, equal-frequency tertiles, or the original fixed cutoffs (30, 200), in both workloads, and reports whether any task's verdict changes |
| `check_reproduction.py` | Stops the regime ablation unless its `current` variant reproduces the primary run's `tasks` results exactly, so a misconfigured harness (e.g., a different block size) cannot produce comparable-looking results |
| `regime_transfer_diagnostic.py` | Where Rome's released answers fall under the San Francisco regime cutoffs, and what would change with cutoffs derived from Rome's released answers by the same rule |
| `plot_clipping_transfer.py` | Figure: share of each cell's contributions that are clipped against its activity, San Francisco and Rome |
| `gate_block_losses.py`, `gate_block_recheck.py` | Recompute every gate decision with the core's `gate_decide` and record the per-block validation losses behind it (with a check that the recomputed decisions equal the primary run's) |
| `gate_reliability_sim.py` | Pre-registered simulation (`PREREG_GATE_RELIABILITY.md`) of how often the gate accepts when the true gain is set exactly |
| `plot_gate_reliability.py` | Figure: the gate's acceptance curve, from the simulation's output |

Run from the repository root, after `run_decision_experiments.sh` and `extensions/acs_income/run_acs.sh`:

```bash
# no-information baseline and paired intervals
DP_RESULTS_DIR=evaluation_results/decision python diagnostics/no_information_mobility.py
python diagnostics/paired_intervals.py evaluation_results/decision
python diagnostics/paired_intervals.py evaluation_results/acs_income

# regime-rule ablation (both workloads) and regime transfer
bash diagnostics/run_regime_ablation.sh
DP_RESULTS_DIR=evaluation_results/regime_transfer python diagnostics/regime_transfer_diagnostic.py
python diagnostics/plot_clipping_transfer.py --out fig/clipping_transfer.pdf

# reliability of the gate's confidence bound (block sides from the primary run: 4, and 2 for the sensitivity run)
DP_BLOCK=4 python diagnostics/gate_block_losses.py mobility --check evaluation_results/decision
DP_BLOCK=2 python diagnostics/gate_block_losses.py mobility --check evaluation_results/decision/block_sensitivity_2x2
python diagnostics/gate_block_losses.py acs --check evaluation_results/acs_income
python diagnostics/gate_reliability_sim.py --dir evaluation_results/gate_reliability
python diagnostics/plot_gate_reliability.py --dir evaluation_results/gate_reliability --out fig/gate_reliability.pdf
```
