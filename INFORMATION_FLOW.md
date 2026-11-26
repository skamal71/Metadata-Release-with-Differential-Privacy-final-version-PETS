# Information flow of the release

This document states exactly which quantities come from public data, which touch the
protected target, and what is released. `release_interface.py` implements it, and
`check_information_flow.py` tests it. All experiments use the analytic Gaussian mechanism.

## Privacy unit and scope

The guarantee protects **one taxi's contribution within one grid cell**, under add/remove
adjacency. It is not a trajectory-level guarantee: releases for different cells that
involve the same taxi compose, and the code does not bound a taxi's total influence across
cells. The guarantee is **per task**: serving several tasks requires either one release
whose fields cover every accepted task within one budget, or separate releases whose costs
compose.

## Public configuration

Every quantity that shapes the contributions is a public constant fixed in advance: the
grid (20 × 20), the bounding box, the slot length (5 minutes), the clipping bound C, and
the **observation window**, which starts at a fixed local midnight in each city
(Rome: 2014-02-01 00:00 local time; San Francisco: 2008-05-17 00:00 Pacific daylight time)
and lasts 21 days. The window does not depend on the data: a data-derived start would let
one contributor shift every other contributor's slots.

## Released cells

The mechanism releases **every cell of the public grid**, occupied or not. An unoccupied
cell is released as an empty cell (T = 0, all metadata values 0), so the set of released
cells reveals nothing about occupancy. The primary evaluation also covers all 400 cells;
results on occupied cells only are reported as a secondary analysis.

## Step by step, for one target cell

| Step | Quantity | Source | Visible? |
|---|---|---|---|
| P1 | Grid, box, slot length, fixed window, clipping bound C | Public configuration | Yes |
| P2 | Analyst model; per-regime allocation table | Public SF data only | Yes |
| P3 | The gate's decision for the task, with its thresholds | Public; fixed and hashed before release | Yes |
| A1 | Clipped sum T of the cell's contributions | **Target** | Only as Y = T + noise |
| S1 | Regime | Post-processing of the released Y | Yes |
| S2 | Which fields are released, and each field's budget | Public allocation table, by regime | Yes |
| A2 | Metadata values G_i of the cell | **Target** | Only as K_i = G_i + noise_i |

If the gate rejected metadata for the task, A1 uses the whole budget and S1–A2 do not
occur. Otherwise the query is released first at the query budget (A1); the regime and field
budgets are then determined from the released Y and the public table alone (S1–S2); only
then is metadata released (A2). Nothing in S1–S2 reads T, G, or any unreleased quantity.

## Executing a frozen policy

`release_interface.TaskPolicy` holds one task's frozen decision, its allocation table, and
the **complete privacy configuration** it was decided under (mechanism, total and query ε,
δ, C, sensitivities). It **refuses**, before any target data are read, any table with a
missing regime, an unknown field, a negative or non-finite budget, or a regime whose budgets
exceed the metadata budget. The allocations are deep-copied and frozen on construction, so
neither the caller's dictionaries nor the policy itself can change them afterwards. Because
the noise calibration reads its settings from the runtime configuration, a policy (or an
artifact loaded with `policy_from_artifact`) whose privacy configuration differs from the
runtime's is refused, and every release re-validates the policy first. `release_cell` and `release_grid` execute the policy, including the full-budget
fallback, and draw fresh entropy; they expose no seed and no way to fix the released query.
Seeded releases and the `Y_override` test hook live in `release_testing.py`, for
simulation and tests only; the operational module does not import it. NumPy's generator is
not a cryptographically secure source; a production deployment should also use a secure
sampler and guard against floating-point attacks on the noise (Mironov, CCS 2012).

## Noise calibration

Each Gaussian scale is the smallest that satisfies the exact analytic-Gaussian condition
(Balle & Wang 2018). The condition is evaluated in a numerically stable form, and the
returned scale is then **verified against the requested (ε, δ) in 50-digit arithmetic**
and increased if necessary, so the guarantee relies on neither cache-key rounding nor
floating-point accuracy.

## When the gate runs

The benefit gate is fitted, selected, and validated on three disjoint partitions of **SF**
spatial blocks (block-disjoint, not buffered: cells on either side of a block boundary can
be neighbors). Its decision is written, with everything needed to reproduce a deployment,
to a frozen artifact: the decisions and allocations, the fitted analyst models, every
threshold, the privacy parameters, the preprocessing configuration, seeds, library
versions, and SHA-256 fingerprints of the code and of the public input. The artifact is
hashed before the target is evaluated, and the hash is verified afterwards. Policy
selection uses source data only; target outcomes are used for evaluation.

## The public-source assumption

SF supplies **transferable relationships** (how metadata relates to the target, by
regime). It does not supply Rome's query or metadata values, and publishing SF
measurements cannot replace measuring Rome. The privacy claim protects the target dataset
and assumes the calibration source is public.

## What the implementation check verifies

`check_information_flow.py`, on synthetic data:

1. All 400 grid cells are released, for target datasets with very different occupancy.
2. With the public configuration and the released Y held fixed, 500 random changes to the
   target's unreleased data never change which fields are released or their budgets.
3. An unoccupied cell is released normally.
4. Invalid allocation tables (over budget, negative, unknown field, missing regime) are
   refused before any data are read.
5. A rejected gate releases the query alone, at the full budget.
6. An artifact whose privacy configuration differs from the runtime is refused, and a policy
   refuses to release if the runtime changes after it was built.
7. Validated allocations cannot be changed afterwards, and non-finite budgets are refused.
8. Field selection takes only the released Y and the public table; the gate takes only SF
   partitions.
9. Spatial splits are disjoint, never share a block, and cover every cell exactly once;
   a deliberately overlapping split is rejected.
10. **Sensitivity through the complete preprocessing pipeline**: removing one taxi's
   contribution to one cell changes no other cell and moves the cell by at most each
   statistic's sensitivity; a negative control confirms that a data-dependent window
   start is detected as a violation.
11. Every calibrated Gaussian scale meets its requested δ, checked in 80-digit arithmetic.
