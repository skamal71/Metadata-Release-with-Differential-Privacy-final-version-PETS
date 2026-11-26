"""Empirical privacy-loss diagnostics for allocated metadata mechanisms."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import dp_metadata_pipeline as P

OUTPUT_DIR = Path(os.environ.get("DP_RESULTS_DIR", "evaluation_results"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MECHANISM = P.MECHANISM
GRID_SIZE = 10
N_SAMPLES_T = 500
N_SIGNAL_PAIRS = 50
SEED = P.RANDOM_SEED


def true_signal(field: str, p: np.ndarray) -> float:
    cl = np.clip(p, 0, P.C)
    if field == "tau_sens":
        return float(cl.max() - cl.min()) if len(cl) > 1 else 0.0
    if field == "tau_count":
        return float((p > P.C).sum())
    if field == "tau_group_count":
        return float(len(p))
    if field == "tau_row_contrib":
        return float(cl.max()) if len(cl) else 0.0
    raise ValueError(f"Unknown metadata field: {field}")


def main(filepath: str = P.ROME_PATH, sf_filepath=None):
    rng = np.random.default_rng(SEED)
    gd, ct = P.preprocess_data(filepath, GRID_SIZE)
    sf = P.public_calibration_cells(sf_filepath)
    cm = P.build_public_calibration_models(sf, MECHANISM, P.QUERY_BUDGET, seed=SEED)
    alloc = P.tier_allocations(
        MECHANISM,
        sf,
        P.REMAIN_BUDGET,
        P.QUERY_BUDGET,
        calibration_models=cm,
        seed=SEED,
    )
    unit = "epsilon"
    rep_field = max(P.PAID_FIELDS, key=lambda f: sum(alloc[t][f] for t in P.TIERS))
    summaries = []
    representative = []

    for _, row in ct.iterrows():
        cd = gd[(gd.cell_x == row.cell_x) & (gd.cell_y == row.cell_y)]
        p = cd.pings.to_numpy(float)
        if len(p) < 2:
            continue
        _, Y, _ = P.run_base_mechanism(cd, MECHANISM, P.QUERY_BUDGET, rng)
        tier = P.assign_tier_from_Y(Y)
        bmap = alloc[tier]

        for f in P.PAID_FIELDS:
            b = float(bmap[f])
            if b <= 1e-10:
                continue
            g = true_signal(f, p)
            d = P.SENSITIVITY[f]

            # Vectorized sensitivity-attaining neighboring-signal diagnostics
            signs = rng.choice([-1.0, 1.0], size=N_SIGNAL_PAIRS)
            gp = g + signs * d

            if MECHANISM == "laplace":
                scale = P.noise_param(d, b, "laplace")
                tt = rng.laplace(g, scale, size=(N_SIGNAL_PAIRS, N_SAMPLES_T))
                L = (np.abs(tt - gp[:, None]) - np.abs(tt - g)) / scale
                theory_mean = float(b + np.exp(-b) - 1.0)
                theory_std = np.nan
                delta_allocated = 0.0
            else:
                sigma = P.noise_param(d, b, "gaussian")
                tt = rng.normal(g, sigma, size=(N_SIGNAL_PAIRS, N_SAMPLES_T))
                L = ((tt - gp[:, None]) ** 2 - (tt - g) ** 2) / (2.0 * sigma**2)
                theory_mean = float(d * d / (2.0 * sigma * sigma))
                theory_std = float(abs(d) / sigma)
                delta_allocated = P.component_delta(b)

            L = np.asarray(L, dtype=float).ravel()
            A = np.abs(L)
            summaries.append({
                "field": f,
                "evaluation_stratum": row.evaluation_stratum,
                "tier": tier,
                "mechanism": MECHANISM,
                "budget_unit": unit,
                "budget_allocated": b,
                "delta_allocated": delta_allocated,
                "mean_signed_PL": float(L.mean()),
                "std_signed_PL": float(L.std()),
                "mean_abs_PL": float(A.mean()),
                "median_abs_PL": float(np.median(A)),
                "p95_abs_PL": float(np.percentile(A, 95)),
                "max_abs_PL": float(A.max()),
                "theory_mean_signed_PL": theory_mean,
                "theory_std_signed_PL": theory_std,
                "pure_dp_bound": b if MECHANISM == "laplace" else np.nan,
                "bound_excess": max(0.0, float(A.max() - b)) if MECHANISM == "laplace" else np.nan,
            })
            if f == rep_field:
                representative.append((A, b))

    df = pd.DataFrame(summaries)
    df.to_csv(OUTPUT_DIR / f"privacy_loss_distribution_summary_{MECHANISM}.csv", index=False)

    if representative:
        A = np.concatenate([x[0] for x in representative])
        mb = float(np.mean([x[1] for x in representative]))
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(A, bins=40, edgecolor="black", alpha=0.7)
        ax.axvline(
            mb,
            linewidth=2,
            color="darkblue",
            linestyle="--",
            label=rf"Mean allocated $\varepsilon = {mb:.2f}$",
        )
        ax.set_xlabel(r"Absolute privacy loss $|\log(p(t \mid x) / p(t \mid x'))|$")
        ax.set_ylabel("Count")
        if MECHANISM == "laplace":
            ax.set_title(
                rf"{rep_field} — Laplace/$\varepsilon$-DP: allocated $\varepsilon$ is the pointwise bound"
            )
        else:
            ax.set_title(
                rf"{rep_field} — Gaussian/$(\varepsilon,\delta)$-DP: allocated $\varepsilon$ is not pointwise"
            )
        ax.legend()
        fig.tight_layout()

        # Save under both naming conventions to guarantee pipeline and manuscript compatibility
        out_primary = OUTPUT_DIR / f"plot_PL_distribution_representative_{MECHANISM}.pdf"
        out_secondary = OUTPUT_DIR / f"plot_PL_distribution_count_{MECHANISM}.pdf"
        fig.savefig(out_primary, dpi=300)
        fig.savefig(out_secondary, dpi=300)
        plt.close(fig)

        with open(OUTPUT_DIR / f"privacy_loss_representative_{MECHANISM}.txt", "w") as fh:
            fh.write(f"{rep_field}\n")

    print("\nPrivacy Loss Diagnostics Summary:")
    print(
        df.groupby("field")
        .agg(
            mean_budget=("budget_allocated", "mean"),
            mean_signed=("mean_signed_PL", "mean"),
            max_abs=("max_abs_PL", "max"),
        )
        .to_string()
    )


if __name__ == "__main__":
    main()