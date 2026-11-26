# Pre-registration: gate reliability (Level A)

Status: **final, approved by the authors before any real result was seen. Scripts written and tested on synthetic data; not yet run on real data.**

## Why
The gate releases metadata for task *t* only if the one-sided percentile-bootstrap lower bound of
the relative gain, computed by resampling whole validation blocks, exceeds η = 0.05 at per-task
level α = 0.05/4 = 0.0125 (Bonferroni over four tasks; B = 2,000). With 4×4 blocks the bound rests
on **7** validation blocks (transferred gate) or **5** (in-domain gate), where percentile and cluster
bootstraps can under-cover (Cameron, Gelbach & Miller 2008). "No harmful release in 400 decisions"
comes from repeated, dependent splits of the same data and cannot establish the gate's error rate.
This study measures it directly.

## Estimand
For a frozen candidate, the true relative gain g = (E[L_query] − E[L_meta]) / max(E[L_query], floor)
over validation blocks drawn from the same distribution (same-distribution only; distribution shift
is documented separately by the Rome results). The gate claims P(accept | g ≤ η) ≤ α; for this kind
of test the acceptance rate is largest at the boundary, so **g = η is the critical point**.

## Data basis
Per-block validation losses of every real gate decision, recorded by
`diagnostics/gate_block_losses.py`, which reruns each decision through the core's own
`gate_decide` on the exact partitions and seeds of the primary runs and records each validation
block's cell count and losses. It **stops unless** every recomputed decision (relative gain, lower
bound, chosen candidate, accept) equals the primary results, and every block decomposition adds up
to the gate's statistic (tested on synthetic data: 0 mismatches; additivity error ≤ 2e-16).

## Design
| Choice | Values | Basis |
|---|---|---|
| Tasks | estimation, support, clipping | additive losses: block totals determine the gate's statistic exactly. **Hotspot excluded** (non-additive; Level B) |
| Configurations and block counts m | 4×4 blocks: m = 7 (transferred), 5 (in-domain); 2×2-block sensitivity: m = 25, 18; ACS (blocks of the primary run): m from its outputs | configurations the paper runs; m read from the recorded decisions |
| Population | all recorded validation blocks of that configuration, setting, and task | the blocks the gate actually validates on |
| True gains | 0 (no benefit); η = 0.05 (the threshold); quartiles (25/50/75%) of the observed validation gains of harmful (< 0) and of beneficial (> η) decisions, per task | the null, the critical point, and the gains the gate actually faces |
| Setting the gain | candidate losses shifted by a constant per cell so that the population gain equals g exactly | preserves within-block dependence and the spread of paired differences |
| Sampling | m blocks with replacement from the population, per replicate | blocks are the units the bootstrap treats as independent (super-population view) |
| Gate rule | exactly `gate_decide`: relative gain with the task's loss floor, B = 2,000, lower bound at the 1.25% quantile, accept if > η | the gate's own settings (`prereg.py`) |
| Replicates | 4,000 per (configuration, setting, task, gain) | Clopper–Pearson half-width ≈ 0.4 points near 1.25% |

## Criterion (fixed in advance; applied to each shift)
At g = η, for every configuration, setting, and task: **supported** if the 95% Clopper–Pearson upper
bound of the acceptance rate is ≤ 2 × 1.25% = 2.5%; **violated** if its lower bound exceeds 1.25%;
otherwise **inconclusive**.

## Setting the true gain: primary and sensitivity (decided before running)
To reach a target gain, the candidate's losses must be moved. Moving a harmful candidate up to the
threshold with a constant shift can push its smallest block losses below zero, which no real loss
can be (up to 7% of block losses in the synthetic test). The authors chose to report two shifts:
1. **Additive (primary, as first approved):** losses shifted by a constant per cell. Preserves the
   spread of the paired differences; the share of negative shifted losses is reported per row.
2. **Multiplicative (pre-registered sensitivity):** losses scaled by a constant. Keeps them
   non-negative but changes their spread. Marked infeasible, not forced, when the candidate's losses
   are all zero or the target would need a negative loss.

Both use the **same** sampled blocks and bootstrap draws (common random numbers; Law & Kelton,
*Simulation Modeling and Analysis*), so differences between them come from the shift alone. The
criterion below is applied to each. The conclusion is **robust** if both give the same verdict;
otherwise both are reported, and the conclusion is stated as conditional on how the gain is set.

## Deviations (reported as such)
1. **Reproduction check refined after the first real recording (before any simulation result).**
   The first check required every recomputed value to equal the primary run's to a relative
   tolerance of 1e-9. On the real 4×4 recording, every chosen candidate and every accept/reject
   decision matched exactly, and support, clipping, and hotspot values matched exactly; only the
   estimation task's gain and bound differed, by about 1e-7 relative. Estimation's loss is continuous,
   so it inherits floating-point differences between runs from the allocation optimizer and
   multithreaded linear algebra, which the binary decision losses absorb. The refined criterion,
   derived from what the check must guarantee: decisions must match **exactly**, and every numerical
   difference must be smaller than that decision's distance from the threshold, |bound − η|, so that
   it could not have changed the decision. NaN matches NaN. The check reports the largest relative
   difference per task. This changes no setting of the reliability study itself.

## Commitments
1. Results are reported **whatever they show**, in an appendix, with one sentence in §5.5.
2. If the criterion is violated, **the method is not changed** (the team ruled out framework
   changes); the paper describes the gate as a nominal source-validation procedure and keeps "no
   harmful releases" strictly an observation about the evaluated runs.
3. No setting here changes after results are seen; any deviation is reported as one.
4. Level B (full pipeline, including hotspots) is pre-registered separately after Level A.

## How to run (on your machine, from the repository root)
    # 1. record the real block losses (each command stops unless every decision reproduces exactly)
    DP_BLOCK=4 python diagnostics/gate_block_losses.py mobility --check evaluation_results/decision
    DP_BLOCK=2 python diagnostics/gate_block_losses.py mobility --check evaluation_results/decision/block_sensitivity_2x2
    python diagnostics/gate_block_losses.py acs --check evaluation_results/acs_income
    # 2. the simulation (about a minute per configuration)
    python diagnostics/gate_reliability_sim.py --dir evaluation_results/gate_reliability
