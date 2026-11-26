# Pre-registration: the ACS occupation-income workload

Fixed before any ACS result was computed. The values are in `prereg_acs.py`; this document
gives the basis of each. Every setting not listed is inherited unchanged from `prereg.py`
(budget split, delta, the clipping-incidence threshold, error costs, the gate's minimum gain,
confidence level and bootstrap, split shares, repetitions, cross-fitting folds, trials), so
that the two workloads differ only in their data. The core pipeline is not modified: this
extension supplies its data and the workload-specific pieces at runtime
(`acs_workload.py`). We report the result whatever it shows.

## Data

| Setting | Value | Basis |
|---|---|---|
| Survey | ACS PUMS 2018, 1-year, person records, via Folktables | Folktables' default and the ACSIncome benchmark's primary year (Ding, Hardt, Miller & Schmidt, NeurIPS 2021) |
| Population | ACSIncome filter: age > 16, PINCP > 100, WKHP > 0, PWGTP >= 1 | The benchmark's published definition (`folktables.adult_filter`), unchanged |
| Contribution r_a | PINCP, total personal income (dollars) | The benchmark's income variable |
| Groups | Every non-missing OCCP code in the public PUMS data dictionary | The dictionary is public; codes with no workers are released too, so the released set reveals nothing about occupancy (the full-grid argument of the mobility workload) |
| Source -> target | California -> Texas | Rule: the two largest state samples (most occupations populated, largest samples) |
| Weights | Unweighted person records | Derivation: each person is in exactly one group, so adding or removing one person changes that group's T by at most C and its counts N, K by at most 1. Survey weights are unbounded, so weighted statistics would have unbounded sensitivity. The released statistics describe the sample |
| Privacy unit | One person record | Follows from the line above; each person contributes to one group |

## Derived public settings (computed from the source state only)

| Setting | Rule | Basis |
|---|---|---|
| Clipping bound C | Median of the source state's contributions; 0.25 and 0.75 quantiles as the ablation | Quantile-based contribution bounding (Amin et al., ICML 2019; Andrew et al., NeurIPS 2021, whose default target quantile is the median); the ablation mirrors `prereg.SENS_C_QUANTILES` |
| Regime cutoffs | The core's rule: Dalenius-Hodges minimum-variance stratification of the source's (California's) released Y | No ACS-specific setting: the core derives the cutoffs from the public source for every workload (CORRECTIONS.md #12). The earlier quantile matching to the mobility cutoffs was retired with those cutoffs |
| Hotspot k | round(0.05 x number of public groups); shares 10/400 and 40/400 secondary | The mobility rule (k = 20 = 5% of 400 public cells) |
| Support threshold | share s = median of N / F over occupied source groups; n = ceil(s x F) | The mobility rule, unchanged |
| Population size F | Each state's published 2018 ACS 1-year Unweighted Sample Count of the Population (Census table B00001) | Must be public and fixed independently of the protected records, as Rome's published fleet is: a count of the target's own records changes under add/remove adjacency. Fetched once (`public_reference.py`) and fingerprinted in the frozen artifact |

## Runtime substitutions in the core

| Core piece (mobility) | ACS replacement | Basis |
|---|---|---|
| `sf_cells` / `rome_cells` | Occupation-group records of the source / target state | Same record format; all public codes included |
| `GRID * GRID` (public units, sets k) | Number of public groups | Definition of the k rule |
| `grid_cells_in(partition)` | Number of groups in the partition | On a full grid the two coincide (every block is fully covered) |
| Spatial blocks | Major groups, or single occupations (see below) | Dependence test below |
| Moran's I block rule | Within-major-group ICC of the same residual | See below |
| Frozen-artifact provenance (`mobility_data.settings`, `_source_id`) | ACS settings, and the ACS input identity by the same rule as the mobility caches (parser tag, file paths, sizes, modification times) | The artifact must identify what the decision was made on (correction 7, CORRECTIONS.md) |
| Output labels "SF" / "Rome" | "CA" / "TX" (string cells only; relabel step) | Readability; numbers unchanged |

## Blocks: a dependence test in place of Moran's I

Occupations have no spatial layout; the analogue of spatial proximity is membership of the
same major group, read from the label prefix in the data dictionary (e.g. "MGR-", "FIN-").
For each task we compute exactly the residual the mobility rule tests: the per-group paired
loss difference (metadata vs. full-budget query), with the public regime means removed. We
test its one-way random-effects intraclass correlation within major groups (ICC(1) by ANOVA,
Shrout & Fleiss, Psychological Bulletin 1979, with the n0 adjustment for unequal group
sizes) by a one-sided permutation test (999 permutations, level 0.05, as for Moran's I). If
any task's ICC is significantly positive, whole major groups are the blocks, as in
cluster-robust inference (Cameron & Miller, J. Human Resources 2015); otherwise single
occupations are. The gates are rerun with the other blocking as a sensitivity analysis,
as the mobility suite reruns them at the alternative block side.

## Scope of the preliminary test

Run: the dependence test, `heldout-calibration`, `tasks`, `gate`, `gate-indomain`,
`situations`, and the blocking sensitivity. Not run: `clipping-bias` and `fields` (they
assume integer-valued contributions), and `worked-example`, `transfer-decomposition`,
`remap`, and the sensitivity grid (not needed for a preliminary test of the gate).

## Decisions recorded after review

1. **Population size F.** Revised after review: each state's published 2018 ACS 1-year
   Unweighted Sample Count of the Population (Census table B00001), an external value fixed
   independently of the records we treat as protected. The earlier choice (each state's
   total PUMS record count) was itself computed from the target file, which changes when one
   person is added or removed, so it was not a fixed public reference. This changes the
   support thresholds, so the experiment was rerun.
2. **Histogram baseline.** Resolved: excluded (`ACS_INCLUDE_HISTOGRAM_BASELINE = False`).
   It is defined for integer contribution levels (1..C plus one bin above C), and income is
   continuous. The only binning that could be derived rather than chosen is the minimal one
   for the decision quantities (income <= C and > C, which determine N and K), but it cannot
   estimate T and was judged outside the scope of this preliminary check; it is noted as
   future work (allocating budget over joint vector releases). Confirmed by the authors.
   The histogram is a comparison baseline only, never a gate candidate, so excluding it
   changes no gate decision.
