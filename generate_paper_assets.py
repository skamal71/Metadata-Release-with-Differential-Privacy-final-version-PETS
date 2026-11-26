"""Generate manuscript figures, tables, and macros from experiment outputs.

Expected layout:
  results/<mechanism>/*  (any mechanism whose results exist)
  results/gaussian/*

This script intentionally fails loudly if required rerun outputs are missing.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def need(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Required rerun output missing: {path}")
    return path


def mech_file(root: Path, mech: str, generic_name: str, specific_name: str | None = None) -> Path:
    """Resolve either nested-results or flat manual-run output layouts.

    Preferred manual layout stores mechanism-suffixed outputs in one directory.
    The nested layout remains supported for automated/batch runs.
    """
    specific_name = specific_name or generic_name
    candidates = [
        root / mech / specific_name,
        root / mech / generic_name,
        root / specific_name,
        root / generic_name,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Required rerun output missing. Checked: " + ", ".join(str(x) for x in candidates)
    )


def read(root: Path, mech: str, generic_name: str, specific_name: str | None = None) -> pd.DataFrame:
    return pd.read_csv(mech_file(root, mech, generic_name, specific_name))


def fmt_pct(x): return f"{100*float(x):.1f}"
def fmt(x,n=1): return f"{float(x):.{n}f}"


def global_row(df):
    return df[df['Evaluation_Stratum'].eq('Global')].iloc[0]


def macro(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--results-root',default='evaluation_results')
    ap.add_argument('--out',default='paper_assets')
    args=ap.parse_args()
    root=Path(args.results_root); out=Path(args.out); fig=out/'fig'
    fig.mkdir(parents=True,exist_ok=True)

    # ---------- load: every mechanism whose results exist (the paper uses Gaussian) ----------
    MECHS=[]
    for m in ['gaussian','laplace']:
        try:
            read(root,m,'framework_summary.csv',f'framework_summary_{m}.csv'); MECHS.append(m)
        except Exception:
            pass
    if not MECHS:
        raise SystemExit(f'no framework_summary_<mechanism>.csv under {root}')
    def _offsets(w, pairs):
        pairs=[pq for pq in pairs if pq[0] in MECHS]
        n=len(pairs); return [((i-(n-1)/2)*w, m, lab) for i,(m,lab) in enumerate(pairs)]

    fw={m:read(root,m,'framework_summary.csv',f'framework_summary_{m}.csv') for m in MECHS}
    diag={m:read(root,m,f'allocation_diagnostics_{m}.csv',f'allocation_diagnostics_{m}.csv') for m in MECHS}
    mis={m:read(root,m,'misleading_sweep_results.csv',f'misleading_sweep_results_{m}.csv') for m in MECHS}
    frag={m:read(root,m,'fragility_bins.csv',f'fragility_bins_{m}.csv') for m in MECHS}
    realloc={m:read(root,m,f'reallocation_summary_{m}.csv',f'reallocation_summary_{m}.csv') for m in MECHS}
    transfer={m:read(root,m,f'cross_city_calibration_summary_{m}.csv',f'cross_city_calibration_summary_{m}.csv') for m in MECHS}
    scale={m:read(root,m,'scalability_results.csv',f'scalability_results_{m}.csv') for m in MECHS}

    # ---------- macros ----------
    def misval(m, field):
        d=mis[m]
        q=d[(d.grid_size==20)&np.isclose(d.query_budget,0.5)&(d.k==5)&(d.field==field)]
        return float(q.iloc[0].misleading_event_rate_pct)
    def covbase(m):
        d=mis[m]; q=d[(d.grid_size==20)&np.isclose(d.query_budget,0.5)&(d.k==5)&(d.field=='tau_count')]
        return float(q.iloc[0].coverage_base_pct)
    def verdict(m):
        d=realloc[m]; r=d[d.evaluation_stratum=='Global'].iloc[0]
        return str(r.lower_variance)
    def tratio(m):
        d=transfer[m]; r=d[d.setting=='Transfer/Rome-fitted %'].iloc[0]
        return float(r.mean_utility)
    def joint_ms(m):
        d=scale[m].sort_values('Total_Cells'); return 1000*float(d.iloc[-1].Joint_Release_sec)

    macros=''
    for m in MECHS:
        t={'gaussian':'G','laplace':'L'}[m]
        macros+=macro(f'MainCeil{t}',fmt_pct(global_row(fw[m]).Ceiling_Fraction))
        macros+=macro(f'MisCount{t}',fmt(misval(m,'tau_count')))
        macros+=macro(f'MisGroup{t}',fmt(misval(m,'tau_group_count')))
        macros+=macro(f'CovBase{t}',fmt(covbase(m)))
        macros+=macro(f'ReallocVerdict{t}',verdict(m))
        macros+=macro(f'TransferRatio{t}',fmt(tratio(m)))
        macros+=macro(f'ReleaseMs{t}',fmt(joint_ms(m)))
    (out/'numbers.tex').write_text(macros)

    # ---------- main utility table ----------
    rows=[]
    for m,label in [pq for pq in [('gaussian','Gaussian / $(\\varepsilon,\\delta)$-DP'),('laplace','Laplace / $\\varepsilon$-DP')] if pq[0] in MECHS]:
        for _,r in fw[m].iterrows():
            rows.append((m,label,r))
    tex=[r'\begin{table*}[t]',r'\centering',
         r'\caption{Posterior-variance reduction under the public full-covariance allocation. Confidence intervals resample spatial cells.}',
         r'\label{tab:utility_comparison}',
         r'\resizebox{0.94\textwidth}{!}{%',
         r'\begin{tabular}{lrrrrrr}',r'\toprule',
         r'\textbf{Mechanism / stratum} & \textbf{Cells} & \textbf{Avg. $T$} & \textbf{Var base} & \textbf{Utility} & \textbf{Ceiling \%} & \textbf{95\% CI}\\',r'\midrule']
    for m,label in [pq for pq in [('gaussian','Gaussian / $(\\varepsilon,\\delta)$-DP'),('laplace','Laplace / $\\varepsilon$-DP')] if pq[0] in MECHS]:
        tex.append(rf'\multicolumn{{7}}{{l}}{{\emph{{{label}}}}}\\')
        for _,r in fw[m].iterrows():
            nm=r.Evaluation_Stratum
            tex.append(f"{nm} & {int(r.Cells)} & {r.Avg_True_Sum:.1f} & {r.Var_Base:.2f} & {r.Utility:.2f} & {100*r.Ceiling_Fraction:.1f}\\% & [{100*r.Ceiling_Fraction_CI_Low:.1f}, {100*r.Ceiling_Fraction_CI_High:.1f}]\\\\")
        tex.append(r'\addlinespace')
    tex += [r'\bottomrule',r'\end{tabular}}',r'\end{table*}']
    (out/'table_framework.tex').write_text('\n'.join(tex)+'\n')

    # ---------- transfer table ----------
    def transfer_stats(m,setting):
        r=transfer[m][transfer[m].setting==setting].iloc[0]
        return r
    tt=[r'\begin{table}[H]',r'\centering',
        r'\caption{Repeated-split public calibration transfer. Rome-native and SF-transfer allocations are evaluated on identical held-out Rome cells for each split.}',
        r'\label{tab:cross_city_transfer}',
        r'\resizebox{\columnwidth}{!}{%',r'\begin{tabular}{lccc}',r'\toprule',
        r'\textbf{Mechanism} & \textbf{Rome$\to$Rome} & \textbf{SF$\to$Rome} & \textbf{Transfer/Rome-fitted}\\',r'\midrule']
    for m,label in [pq for pq in [('gaussian','Gaussian'),('laplace','Laplace')] if pq[0] in MECHS]:
        rn=transfer_stats(m,'Rome->Rome'); sx=transfer_stats(m,'SF->Rome'); rr=transfer_stats(m,'Transfer/Rome-fitted %')
        tt.append(f"{label} & {rn.mean_utility:.3f} & {sx.mean_utility:.3f} & {rr.mean_utility:.1f}\\% [{rr.q025_utility:.1f},{rr.q975_utility:.1f}]\\\\")
    tt += [r'\bottomrule',r'\end{tabular}}',r'\end{table}']
    (out/'table_transfer.tex').write_text('\n'.join(tt)+'\n')

    # ---------- figures ----------
    # f1 utility ceiling: bars with 95% cell-bootstrap error bars
    fig1,ax=plt.subplots(figsize=(6.6,4.2))
    cats=['Low-density','Mid-density','High-density','Global']; x=np.arange(len(cats)); w=.36
    for off,m,label in _offsets(w,[('laplace','Laplace'),('gaussian','Gaussian')]):
        d=fw[m].set_index('Evaluation_Stratum').loc[cats]
        y=100*d.Ceiling_Fraction.to_numpy(float)
        lo=100*d.Ceiling_Fraction_CI_Low.to_numpy(float); hi=100*d.Ceiling_Fraction_CI_High.to_numpy(float)
        ax.bar(x+off,y,w,label=label,yerr=[np.maximum(y-lo,0),np.maximum(hi-y,0)],capsize=4,error_kw={'elinewidth':1})
    ax.set_xticks(x,cats,rotation=18); ax.set_ylabel('Ceiling captured (%)'); ax.set_ylim(bottom=0)
    ax.legend(); fig1.tight_layout(); fig1.savefig(fig/'f1_utility_vs_ceiling.pdf'); plt.close(fig1)

    # f2 full covariance vs CI
    f2,ax=plt.subplots(figsize=(6.6,4.2)); x=np.arange(3); w=.18
    for j,(m,label) in enumerate([pq for pq in [('laplace','Laplace'),('gaussian','Gaussian')] if pq[0] in MECHS]):
        d=diag[m].set_index('tier').loc[['Rural','Suburban','Urban']]
        ax.bar(x+(j*2-1.5)*w,d.U_fullcov_at_fullalloc,width=w,label=f'{label}: full')
        ax.bar(x+(j*2-.5)*w,d.U_fullcov_at_CIalloc,width=w,label=f'{label}: CI alloc')
    ax.set_xticks(x,['Rural','Suburban','Urban']); ax.set_ylabel('Full-covariance utility'); ax.legend(fontsize=8); f2.tight_layout(); f2.savefig(fig/'f2_full_covariance_vs_ci.pdf'); plt.close(f2)

    # f3 misleading grid at qb=.5, k=5; count/group only, with 95% cell-bootstrap intervals
    f3,ax=plt.subplots(figsize=(6.6,4.2))
    for m in MECHS:
        for fld in ['tau_count','tau_group_count']:
            d=mis[m]; d=d[(d.k==5)&np.isclose(d.query_budget,.5)&(d.field==fld)].sort_values('grid_size')
            y=d.misleading_event_rate_pct.to_numpy(float)
            ax.errorbar(d.grid_size,y,yerr=[y-d.misleading_event_rate_ci_low_pct.to_numpy(float),d.misleading_event_rate_ci_high_pct.to_numpy(float)-y],
                        marker='o',capsize=3,label=f'{m} {fld.replace("tau_","")}')
    ax.set_xlabel('Grid resolution'); ax.set_ylabel('Misleading-event rate (%)'); ax.legend(fontsize=8); f3.tight_layout(); f3.savefig(fig/'f3_misleading_grid.pdf'); plt.close(f3)

    # f4 misleading budget, count field, with 95% cell-bootstrap intervals
    f4,ax=plt.subplots(figsize=(6.6,4.2))
    for m in MECHS:
        d=mis[m]; d=d[(d.k==5)&(d.grid_size==20)&(d.field=='tau_count')].sort_values('query_budget')
        y=d.misleading_event_rate_pct.to_numpy(float)
        ax.errorbar(d.query_budget,y,yerr=[y-d.misleading_event_rate_ci_low_pct.to_numpy(float),d.misleading_event_rate_ci_high_pct.to_numpy(float)-y],
                    marker='o',capsize=3,label=m)
    ax.set_xlabel('Base-query budget'); ax.set_ylabel('Clipping-count misleading-event rate (%)'); ax.legend(); f4.tight_layout(); f4.savefig(fig/'f4_misleading_budget.pdf'); plt.close(f4)

    # f5 coverage: bars with 95% cell-bootstrap error bars
    f5,ax=plt.subplots(figsize=(7,4.2)); fields=['base','tau_sens','tau_count','tau_group_count','tau_row_contrib']; x=np.arange(len(fields)); w=.36
    for off,m,label in _offsets(w,[('laplace','Laplace'),('gaussian','Gaussian')]):
        d=mis[m]; sel=lambda fld: d[(d.k==5)&(d.grid_size==20)&np.isclose(d.query_budget,.5)&(d.field==fld)].iloc[0]
        b=sel('tau_count')
        y=[b.coverage_base_pct]; lo=[b.coverage_base_ci_low_pct]; hi=[b.coverage_base_ci_high_pct]
        for fld in fields[1:]:
            q=sel(fld); y.append(q.coverage_with_pct); lo.append(q.coverage_with_ci_low_pct); hi.append(q.coverage_with_ci_high_pct)
        y,lo,hi=map(lambda a: np.asarray(a,float),(y,lo,hi))
        ax.bar(x+off,y,w,label=label,yerr=[y-lo,hi-y],capsize=4,error_kw={'elinewidth':1})
    ax.axhline(90,linestyle='--',linewidth=1,color='gray',label='Nominal 90%')
    ax.set_xticks(x,[f.replace('tau_','') for f in fields],rotation=15); ax.set_ylabel('Empirical coverage (%)'); ax.set_ylim(0,100)
    ax.legend(loc='lower left'); f5.tight_layout(); f5.savefig(fig/'f5_coverage.pdf'); plt.close(f5)

    # f6 fragility count/group
    f6,ax=plt.subplots(figsize=(6.6,4.2))
    for m in MECHS:
        for fld in ['tau_count','tau_group_count']:
            d=frag[m]; d=d[d.field==fld].sort_values('bin')
            ax.plot(d.bin,d.harm_rate_pct,marker='o',label=f'{m} {fld.replace("tau_","")}')
    ax.set_xlabel('True-boundary fragility bin'); ax.set_ylabel('Decision-harm rate (%)'); ax.legend(fontsize=8); f6.tight_layout(); f6.savefig(fig/'f6_fragility.pdf'); plt.close(f6)

    # f7 scalability joint release
    f7,ax=plt.subplots(figsize=(6.6,4.2))
    for m in MECHS:
        d=scale[m].sort_values('Total_Cells'); ax.plot(d.Total_Cells,1000*d.Joint_Release_sec,marker='o',label=m)
    ax.set_xlabel('Occupied cells'); ax.set_ylabel('Joint release time (ms)'); ax.legend(); f7.tight_layout(); f7.savefig(fig/'f7_scalability.pdf'); plt.close(f7)

    # f8 reallocation global posterior variance
    f8,ax=plt.subplots(figsize=(6.4,4.2)); x=np.arange(2); w=.35
    for off,m,_lab in _offsets(w,[('laplace',''),('gaussian','')]):
        r=realloc[m][realloc[m].evaluation_stratum=='Global'].iloc[0]
        ax.bar(x+off,[r.split_post_var,r.base_only_post_var],width=w,label=m)
    ax.set_xticks(x,['Metadata split','Base query only']); ax.set_ylabel('Mean posterior variance'); ax.legend(); f8.tight_layout(); f8.savefig(fig/'f8_reallocation.pdf'); plt.close(f8)

    # copy privacy-loss plots into paper fig directory
    for m in MECHS:
        src=mech_file(
            root,m,
            'plot_PL_distribution_representative.pdf',
            f'plot_PL_distribution_representative_{m}.pdf'
        )
        shutil.copy2(src,fig/f'plot_PL_distribution_representative_{m}.pdf')

    print(f'Wrote assets to {out}')

if __name__=='__main__':
    main()
