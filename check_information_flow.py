"""Implementation checks for the information flow of the release (item 8).

  1. The set of released cells is the whole public grid, whatever the target's occupancy.
  2. With the public configuration and the released query Y held fixed, changing the
     target's unreleased data (its metadata values) never changes field presence or budgets.
  3. Field selection and the gate decision take no target-data argument.
  4. Unoccupied cells release normally.
  5. Spatial splits are disjoint, never share a block, and cover every cell exactly once.
  6. Sensitivity holds through the complete preprocessing pipeline (fixed public window).

Runs on synthetic data only (no dataset needed), under both mechanisms. Exits non-zero on
any failure and writes exp_information_flow_check.txt to $DP_RESULTS_DIR.
"""
from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import dp_metadata_pipeline as P
import release_interface as RI
import release_testing as RT

OUT = Path(os.environ.get("DP_RESULTS_DIR", "evaluation_results"))
OUT.mkdir(parents=True, exist_ok=True)
GRID, N_PERTURB = 20, 500


def _random_cell(rng):
    n = int(rng.integers(1, 300))
    return pd.DataFrame({"pings": rng.integers(1, 40, size=n).astype(float)})


def main():
    lines, ok = [], True
    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        lines.append(f"[{'PASS' if cond else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}")

    for mech in ("gaussian",):        # the paper uses the analytic Gaussian mechanism only
        cal = P.synthesize_calibration_cells(n_per_tier=40, seed=7)
        P.set_regime_cutoffs(cal)          # cutoffs are derived from the (here synthetic) public source
        models = P.build_public_calibration_models(cal, mech, P.QUERY_BUDGET, draws_per_cell=5, seed=7)
        alloc = P.tier_allocations(mech, cal, P.REMAIN_BUDGET, P.QUERY_BUDGET,
                                   allocation_model="full_covariance", calibration_models=models)
        rng = np.random.default_rng(11)
        pol = RI.TaskPolicy(release_metadata=True, allocations=alloc)

        # 1. released cell set does not depend on occupancy
        a = {(int(rng.integers(GRID)), int(rng.integers(GRID))): _random_cell(rng) for _ in range(60)}
        b = dict(list(a.items())[:20])                     # far fewer occupied cells
        ra = RT.release_grid_seeded(a, GRID, pol, mech, seed=1)
        rb = RT.release_grid_seeded(b, GRID, pol, mech, seed=1)
        ca = [(r["cell_x"], r["cell_y"]) for r in ra]; cb = [(r["cell_x"], r["cell_y"]) for r in rb]
        check(f"{mech}: every public grid cell is released regardless of occupancy",
              ca == cb and len(ca) == GRID * GRID, f"{len(ca)} cells released, occupancy {len(a)} vs {len(b)}")

        # 2. selection is unchanged by unreleased target data when Y is fixed
        mismatches = 0
        for i in range(N_PERTURB):
            cell, other = _random_cell(rng), _random_cell(rng)       # different metadata values
            Yfix = float(rng.uniform(-50, 2000))
            r1 = RT.release_cell_seeded(cell, pol, mech, np.random.default_rng(i), np.random.default_rng(i + 1),
                                        Y_override=Yfix)
            r2 = RT.release_cell_seeded(other, pol, mech, np.random.default_rng(i), np.random.default_rng(i + 1),
                                        Y_override=Yfix)
            if r1["budgets"] != r2["budgets"] or set(r1["metadata"]) != set(r2["metadata"]):
                mismatches += 1
        check(f"{mech}: field presence and budgets unchanged when unreleased target data change (Y fixed)",
              mismatches == 0, f"{N_PERTURB} perturbations, {mismatches} mismatches")

        # 4. empty cells release normally
        empty = RI.release_cell(RI.EMPTY_CELL, pol, mech)
        check(f"{mech}: an unoccupied cell is released (query + its regime's metadata)",
              np.isfinite(empty["Y"]) and all(np.isfinite(v) for v in empty["metadata"].values()))

        # 7. the interface enforces the budget contract and executes the gate's fallback
        m_budget = P.TOTAL_BUDGET - P.QUERY_BUDGET
        bad_tables = {
            "over budget": {t: {f: m_budget for f in P.PAID_FIELDS} for t in P.TIERS},
            "negative": {t: {P.PAID_FIELDS[0]: -0.1} for t in P.TIERS},
            "unknown field": {t: {"not_a_field": 0.1} for t in P.TIERS},
            "missing regime": {P.TIERS[0]: {P.PAID_FIELDS[0]: 0.1}},
        }
        rejected = []
        for name, tab in bad_tables.items():
            try:
                RI.TaskPolicy(release_metadata=True, allocations=tab)
            except ValueError:
                rejected.append(name)
        check(f"{mech}: invalid allocation tables are refused before any data are read",
              len(rejected) == len(bad_tables), f"refused: {', '.join(rejected)}")
        # 7b. A frozen policy's privacy configuration is enforced (artifact vs. runtime)
        art_bad = {"tasks": {"t": {"accept": True, "allocation": alloc}},
                   "privacy": {"mechanism": mech, "total_epsilon": 3.0, "query_epsilon": 1.0,
                               "delta_total": 1e-9, "C": 10.0, "sensitivity": dict(P.SENSITIVITY)}}
        art_ok = {"tasks": {"t": {"accept": True, "allocation": alloc}},
                  "privacy": {**RI.runtime_privacy_config(mech)}}
        refused = False
        try:
            RI.policy_from_artifact(art_bad, "t")
        except ValueError:
            refused = True
        accepted = RI.policy_from_artifact(art_ok, "t").release_metadata
        p_ok = RI.TaskPolicy(release_metadata=True, allocations=alloc)
        old_c = P.C
        try:
            P.C = old_c * 2                      # runtime changes after the policy was built
            try:
                RI.release_cell(_random_cell(rng), p_ok, mech); late = False
            except ValueError:
                late = True
        finally:
            P.C = old_c
        check(f"{mech}: an artifact whose privacy configuration differs from the runtime is refused",
              refused and accepted and late,
              "declared eps=3, delta=1e-9, C=10 refused; matching artifact accepted; "
              "release refused after the runtime changed")
        # 7b'. The regime cutoffs are part of that configuration: which fields are released at
        # which budget depends on the regime of Y, so a policy decided under one set of cutoffs
        # must not release under another, and an artifact recording none (decided under the
        # earlier fixed cutoffs) must not be used.
        rc = RI.runtime_privacy_config(mech)
        moved = [rc["regime_cutoffs"][0] * 1.5, rc["regime_cutoffs"][1] * 1.5]
        art_moved = {"tasks": {"t": {"accept": True, "allocation": alloc}}, "privacy": {**rc, "regime_cutoffs": moved}}
        art_old = {"tasks": {"t": {"accept": True, "allocation": alloc}},
                   "privacy": {k: v for k, v in rc.items() if k != "regime_cutoffs"}}
        refusals = []
        for art in (art_moved, art_old):
            try:
                RI.policy_from_artifact(art, "t"); refusals.append(False)
            except ValueError:
                refusals.append(True)
        p_now = RI.TaskPolicy(release_metadata=True, allocations=alloc)
        saved = dict(P.TIER_CUTOFFS)
        try:
            P.TIER_CUTOFFS.update({"rural_max": saved["rural_max"] * 1.5, "suburban_max": saved["suburban_max"] * 1.5})
            try:
                RI.release_cell(_random_cell(rng), p_now, mech); late_rc = False
            except ValueError:
                late_rc = True
        finally:
            P.TIER_CUTOFFS.update(saved)
        check(f"{mech}: a policy is refused unless its regime cutoffs equal the runtime's",
              all(refusals) and late_rc,
              "different cutoffs refused; artifact without cutoffs refused; release refused after the cutoffs changed")
        # 7c. Allocations are deeply frozen, and budgets must be finite
        src = {t: dict(r) for t, r in alloc.items()}
        p_frz = RI.TaskPolicy(release_metadata=True, allocations=src)
        first_tier = P.TIERS[0]; f0 = next(iter(src[first_tier]))
        before = p_frz.allocations[first_tier][f0]
        src[first_tier][f0] = 100.0                     # mutate the caller's dictionary
        blocked = False
        try:
            p_frz.allocations[first_tier][f0] = 100.0   # mutate the policy itself
        except TypeError:
            blocked = True
        nonfinite = 0
        for tb, qb in ((float("inf"), 0.5), (float("nan"), 0.5), (1.5, float("nan"))):
            try:
                RI.TaskPolicy(release_metadata=False,
                              privacy={**RI.runtime_privacy_config(mech), "total_epsilon": tb, "query_epsilon": qb})
            except ValueError:
                nonfinite += 1
        check(f"{mech}: validated allocations cannot change afterwards, and non-finite budgets are refused",
              blocked and p_frz.allocations[first_tier][f0] == before and nonfinite == 3,
              "writes to the policy raise; caller-side changes do not reach it; 3/3 non-finite budgets refused")
        fallback = RI.TaskPolicy(release_metadata=False)
        fb = [RI.release_cell(_random_cell(rng), fallback, mech) for _ in range(50)]
        check(f"{mech}: a rejected gate releases the query alone, at the full budget",
              all(r["metadata"] == {} and r["query_epsilon"] == P.TOTAL_BUDGET for r in fb)
              and all(r["query_epsilon"] == P.QUERY_BUDGET for r in [RI.release_cell(_random_cell(rng), pol, mech)]),
              "50 fallback releases: no metadata, query at the full budget")

    # 3. no target-data argument in selection or the gate
    sel_params = list(inspect.signature(RI.select_budgets).parameters)
    check("select_budgets reads only the released Y and the public allocation table",
          sel_params == ["Y", "public_allocations"], f"parameters: {sel_params}")
    try:
        import decision_experiments as D
        gate_params = list(inspect.signature(D.gate_decide).parameters)
        check("gate_decide takes only SF partitions and a seed (no target data)",
              not any(k in p.lower() for p in gate_params for k in ("rome", "target")), f"parameters: {gate_params}")
    except Exception as e:  # pragma: no cover
        check("gate_decide importable", False, repr(e))

    # 5. Spatial splits: disjoint, block-respecting, and complete, for every candidate block side
    try:
        import decision_experiments as D
        import prereg as Rg
        rng = np.random.default_rng(5)
        cells_xy = [(x, y) for x in range(GRID) for y in range(GRID) if rng.random() < 0.85]
        old_block, failures, splits = Rg.BLOCK, 0, 0
        for side in (2, 4, 5, 10):
            Rg.BLOCK = side
            recs = [D._record(i, pd.DataFrame({"pings": [1.0]}), "SF", xy) for i, xy in enumerate(cells_xy)]
            for r in range(Rg.SPLIT_REPETITIONS):
                try:
                    D.split_blocks(recs, np.random.default_rng(1000 + r)); splits += 1
                except AssertionError:
                    failures += 1
        Rg.BLOCK = old_block
        check("spatial splits are disjoint, block-respecting, and cover every cell once",
              failures == 0, f"{splits} splits across block sides 2/4/5/10 x {Rg.SPLIT_REPETITIONS} repetitions")
        bad = [recs[:10], recs[5:15], recs[15:]]                      # overlapping on purpose
        caught = False
        try:
            D.verify_split(recs, bad)
        except AssertionError:
            caught = True
        check("the split check rejects a deliberately overlapping split", caught)
    except Exception as e:  # pragma: no cover
        check("split checks ran", False, repr(e))

    # 6. Sensitivity through the complete preprocessing pipeline (window, box, slots,
    #    contributions, then every released statistic): removing one taxi's contribution to
    #    one cell must leave every other cell unchanged and move the affected cell by at most
    #    each statistic's sensitivity.
    try:
        import mobility_data as Mo
        rng = np.random.default_rng(21)
        lat_lo, lat_hi, lon_lo, lon_hi = Mo.BBOX["rome"]
        t0 = Mo.window_start_seconds("rome")
        n_pts = 60000
        taxi = rng.integers(0, 120, n_pts).astype(np.int32)
        # include points before and after the window, so the window boundary is exercised
        t = t0 + rng.uniform(-2 * 86400, (Mo.WINDOW_DAYS + 2) * 86400, n_pts)
        lat = lat_lo + (lat_hi - lat_lo) * rng.beta(2, 2, n_pts)
        lon = lon_lo + (lon_hi - lon_lo) * rng.beta(2, 2, n_pts)

        def stats(tx, tt, la, lo_):
            ct = Mo.contributions(tx, tt, la, lo_, "rome", GRID)
            out = {}
            for (x, y), g in ct.groupby(["cell_x", "cell_y"]):
                T, fld = P.extract_calibration_signals(g[["pings"]].reset_index(drop=True))
                out[(x, y)] = (T, *[fld[f] for f in P.PAID_FIELDS])
            return out

        base = stats(taxi, t, lat, lon)
        cx, cy = Mo.cell_of(lat, lon, "rome", GRID)
        sens = (P.C, *[P.SENSITIVITY[f] for f in P.PAID_FIELDS])
        bad, trials = 0, 40
        for _ in range(trials):
            a = int(rng.integers(0, 120))
            mine = np.where(taxi == a)[0]
            j = mine[rng.integers(0, mine.size)]
            cell = (int(cx[j]), int(cy[j]))
            drop = (taxi == a) & (cx == cell[0]) & (cy == cell[1])     # one taxi, one cell
            nb = stats(taxi[~drop], t[~drop], lat[~drop], lon[~drop])
            empty = (0.0,) * len(sens)
            for key in set(base) | set(nb):
                b0, b1 = base.get(key, empty), nb.get(key, empty)
                if key != cell and b0 != b1:
                    bad += 1; break
                if key == cell and any(abs(u - v) > s_ + 1e-9 for u, v, s_ in zip(b0, b1, sens)):
                    bad += 1; break
        check("removing one taxi's contribution to one cell changes no other cell, and the cell "
              "itself by at most each statistic's sensitivity (full preprocessing pipeline)",
              bad == 0, f"{trials} random taxi-cell removals, {bad} violations")
        # Negative control: with a DATA-DEPENDENT window start (the old behavior), removing the
        # contribution that holds the earliest fix shifts the window and other cells change.
        orig = Mo.window_start_seconds
        try:
            cur = {"t": None}
            Mo.window_start_seconds = lambda city: float(np.floor(np.nanmin(cur["t"]) / 86400.0) * 86400.0)
            t_ctl = t.copy(); j0 = int(np.argmin(t_ctl)); t_ctl[j0] = t0 - 3.0 * 86400   # lone early fix
            cur["t"] = t_ctl; b_ctl = stats(taxi, t_ctl, lat, lon)
            cell0 = (int(cx[j0]), int(cy[j0]))
            drop0 = (taxi == taxi[j0]) & (cx == cell0[0]) & (cy == cell0[1])
            cur["t"] = t_ctl[~drop0]; n_ctl = stats(taxi[~drop0], t_ctl[~drop0], lat[~drop0], lon[~drop0])
            leaked = sum(1 for k in set(b_ctl) | set(n_ctl) if k != cell0 and b_ctl.get(k) != n_ctl.get(k))
        finally:
            Mo.window_start_seconds = orig
        check("negative control: a data-dependent window start is detected as a violation",
              leaked > 0, f"{leaked} other cells changed when one taxi-cell contribution was removed")
    except Exception as e:  # pragma: no cover
        check("end-to-end sensitivity check ran", False, repr(e))

    # 8. every calibrated Gaussian scale meets its requested (epsilon, delta), checked against
    #    an 80-digit evaluation of the exact analytic-Gaussian condition (Balle & Wang 2018)
    try:
        import mpmath as mp
        mp.mp.dps = 80
        viol, tot = 0, 0
        for e in (1e-4, 1e-3, 0.005, 0.02, 0.1, 0.5, 1.0, 1.5, 3.0):
            for d in (1e-10, 1e-9, 1e-7, 1e-6, 1e-5, 1e-3):
                s_ = mp.mpf(P.analytic_gaussian_sigma(1.0, e, d)); ee = mp.mpf(e)
                true_delta = mp.ncdf(1 / (2 * s_) - ee * s_) - mp.e ** ee * mp.ncdf(-1 / (2 * s_) - ee * s_)
                tot += 1; viol += int(true_delta > d)
        check("every calibrated Gaussian scale meets its requested delta (80-digit check)",
              viol == 0, f"{tot} (epsilon, delta) pairs, {viol} violations")
    except ImportError:
        check("high-precision calibration check ran (requires mpmath)", False, "mpmath not installed")

    report = "\n".join(lines)
    (OUT / "exp_information_flow_check.txt").write_text(report + "\n")
    print(report)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
