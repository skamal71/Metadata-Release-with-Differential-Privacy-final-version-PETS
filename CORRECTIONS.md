# Corrections after the first confirmatory run (2026-10-18)

The first confirmatory run (results archived as `results_part1.zip` and `results_part2.zip`)
was followed by an external review of the code and claims. The defects below were found and
fixed, and every experiment is rerun with the corrected code. They are corrections of
defects, not changes made to improve results: each is reported here with its effect.

| # | Defect | Effect on the first run | Correction |
|---|---|---|---|
| 1 | The observation window started at the first observed day, computed from the data | Violated the sensitivity bound (one contributor could shift every other contributor's slots), so the stated DP guarantee did not strictly hold. For Rome the realized window was the intended one (parsing keeps local time); for SF it started at UTC midnight, 17:00 the previous local day. | Fixed public window starts at local Saturday midnight in both cities; end-to-end sensitivity test with a negative control |
| 2 | Block-size rule stopped at the first non-significant lag | The saved correlogram was significant at lags 2–3 after a non-significant lag 1, so 2×2 blocks were smaller than the dependence range and the gate's bootstrap bounds were likely too narrow | Largest significant positive lag, per task; capped at the largest feasible side, with a flag; the other feasible side is run as a sensitivity analysis |
| 3 | Evaluation covered occupied cells only | Missed errors on empty cells, which the release covers | All 400 cells primary; occupied cells secondary; empty source cells enter calibration |
| 4 | Gaussian calibration had no final verification | In a 120-digit check over 117 (ε, δ) pairs, 54 returned scales exceeded the requested δ by tiny relative amounts (rounding and floating-point boundary effects); the paper's query scale was unaffected to 10 digits | Stable evaluation of the condition; every returned scale verified in 50-digit arithmetic and increased if necessary |
| 5 | Clipping decisions in the remapping used the support costs | None at equal costs (all reported results); wrong under asymmetric clipping costs | Each task's own costs |
| 6 | The SF fleet size could fall back to the number of cells | None (the files were found); would have silently mis-set the support threshold | Fails explicitly outside smoke tests |
| 7 | Parse caches were keyed by directory only | None observed; a different input file in the same directory could have reused a stale cache | Caches carry and verify a source identity (path, sizes, modification times, parser version) |
| 8 | The frozen policy file held decisions and allocations only | Its hash did not freeze the whole procedure | The artifact holds models, thresholds, privacy parameters, preprocessing configuration, seeds, versions, and code and input fingerprints |
| 9 | The release interface accepted any allocation table and did not execute the gate's fallback; seeds and a test override were part of its API | None on results; a deployment risk | Budget validation before any data are read; policy execution with fallback; seeded and override releases moved to `release_testing.py` |

## Found in a second review (no effect on reported results)

These concern the operational release interface, which the experiments do not use (they run
through the simulation code); they are deployment-contract defects.

| # | Defect | Effect | Correction |
|---|---|---|---|
| 10 | Loading a frozen artifact did not enforce its δ, C, or sensitivities; releases used the runtime's settings (an artifact declaring ε = 3, δ = 10⁻⁹, C = 10 was released with δ = 10⁻⁵ and C = 5) | None on results; a deployment could release under a configuration other than the frozen one | A policy carries its complete privacy configuration; any mismatch with the runtime is refused at load time and before every release; tested with deliberately mismatched settings |
| 11 | A validated policy's nested allocations stayed mutable (an allocation could be changed to ε = 100 after validation) | None on results; a deployment could release beyond the validated budget | Allocations deep-copied into read-only mappings; budgets must be finite; the policy is re-validated before every release; mutation test |

## Found in a third review (changes every reported result)

| # | Defect | Effect | Correction |
|---|---|---|---|
| 12 | The regime cutoffs on the released Y (Y <= 30 and Y <= 200, scaled with C) came from the original design and had no citation, derivation, or ablation | An ablation (single pooled regime, equal-frequency tertiles, Dalenius-Hodges) showed the main conclusions hold under every rule (metadata hurts estimation and helps contributor support; the clipping count helps clipping under transfer), but the cutoffs strongly affect the query-only analyst: its support loss on Rome ranged from 0.025 to 0.330 across rules, and the fixed cutoffs gave the largest transfer failure | The cutoffs are derived from the public source by the Dalenius-Hodges minimum-variance stratification rule, for every policy, setting, and workload; they are recorded in each frozen artifact and enforced at release like the privacy configuration (a policy decided under other cutoffs, or recording none, is refused); every result was rerun. The fixed cutoffs remain as an ablation alternative |

Development history. Rome was excluded from every fitting, selection, and validation step
of the confirmatory runs, but Rome results from earlier configurations of this study were
inspected during development, and the support threshold was redefined as a fleet share
(using public fleet sizes only) before the first confirmatory run.
