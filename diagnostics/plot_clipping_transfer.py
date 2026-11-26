"""Why clipping incidence fails to transfer (appendix figure).

  python diagnostics/plot_clipping_transfer.py --out fig/clipping_transfer.pdf

For every occupied grid cell of San Francisco (public source) and Rome (protected target), as the
paper's evaluation loads them: x = the cell's activity T (sum of clipped contributions, the quantity
the query releases), y = the share of its contributions that exceed the clipping bound, G_clip / G_count. The
clipping-incidence event is G_clip > tau G_count (horizontal line at tau). Lines: the median share within bins of
log10 T, binned by the Freedman-Diaconis rule (the bin rule the paper already uses for the regime
boundaries), drawn only for bins with at least 5 cells. Vertical lines: the regime boundaries
derived on San Francisco (they are defined on the released Y, which T approximates).

Rome's true values are plotted for evaluation only, as in every target evaluation of the paper.
Writes the figure (PDF + PNG), the plotted points (CSV), and a short summary (JSON).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SF_COLOR, ROME_COLOR = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3de"


def fd_edges(x):
    """Freedman-Diaconis bin edges: width 2 IQR n^(-1/3)."""
    q1, q3 = np.quantile(x, [0.25, 0.75])
    w = 2 * (q3 - q1) * len(x) ** (-1 / 3)
    if not np.isfinite(w) or w <= 0:
        return np.array([x.min(), x.max()])
    return np.arange(x.min(), x.max() + w, w)


def binned_median(logT, share, edges, min_n=5):
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (logT >= lo) & (logT < hi)
        if m.sum() >= min_n:
            xs.append(10 ** np.median(logT[m])); ys.append(np.median(share[m]))
    return np.array(xs), np.array(ys)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="fig/clipping_transfer.pdf")
    ap.add_argument("--sf", default=None)
    ap.add_argument("--rome", default=None)
    a = ap.parse_args()
    sys.path.insert(0, str(REPO))
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import decision_experiments as DE
    P, R = DE.P, DE.R

    sf = DE.sf_cells(a.sf or P.SF_PATH)              # also derives the regime boundaries (public source)
    rome = DE.rome_cells(a.rome or P.ROME_PATH)
    cut = dict(P.TIER_CUTOFFS)
    tau = R.CLIPPING_TAU
    rows = []
    for city, cells in (("San Francisco", sf), ("Rome", rome)):
        for c in cells:
            if c["N"] <= 0:
                continue
            p = c["cd"]["pings"].to_numpy(float)
            K = float((p > P.C).sum())                   # the clipping count, as released
            rows.append({"city": city, "T": c["T"], "N": c["N"], "K": K, "share_clipped": K / c["N"],
                         "regime_sf_boundaries": P.assign_tier_from_Y(c["T"])})
    df = pd.DataFrame(rows)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False)

    plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.labelcolor": INK})
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for city, color, marker in (("San Francisco", SF_COLOR, "o"), ("Rome", ROME_COLOR, "s")):
        d = df[(df.city == city) & (df["T"] > 0)]
        ax.scatter(d["T"], d.share_clipped, s=7, marker=marker, color=color, alpha=0.35, lw=0, zorder=2)
        lt = np.log10(d["T"].to_numpy())
        xs, ys = binned_median(lt, d.share_clipped.to_numpy(), fd_edges(lt))
        ax.plot(xs, ys, color=color, lw=1.6, zorder=3, label=f"{city} (median)")
    ax.axhline(tau, color=MUTED, lw=0.8, ls=":", zorder=1)
    ax.text(df["T"][df["T"] > 0].min(), tau + 0.02,
            rf"clipping incidence: $G_{{\mathrm{{clip}}}}>{tau:g}\,G_{{\mathrm{{count}}}}$", fontsize=6, color=MUTED, va="bottom")
    for v in (cut["rural_max"], cut["suburban_max"]):
        ax.axvline(v, color=MUTED, lw=0.8, ls="--", zorder=1)
    ax.text(cut["suburban_max"] * 1.08, 0.04, "regime boundaries\n(San Francisco)", fontsize=6,
            color=MUTED, va="bottom", ha="left")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Cell activity $T$ (log scale)")
    ax.set_ylabel(r"Share clipped, $G_{\mathrm{clip}}/G_{\mathrm{count}}$")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left", title="dots: cells; lines: median", title_fontsize=6)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")

    # summary: the clipping event by city and by San Francisco regime
    summ = {"regime_boundaries_sf": cut, "tau": tau, "by_city_and_regime": {}}
    for (city, reg), g in df.groupby(["city", "regime_sf_boundaries"]):
        summ["by_city_and_regime"][f"{city} / {reg}"] = {
            "cells": int(len(g)), "share_with_clipping_incidence": float((g.K > tau * g.N).mean()),
            "median_share_clipped": float(g.share_clipped.median()), "median_N": float(g.N.median())}
    out.with_suffix(".json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
