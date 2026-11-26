"""Characterize when isolated metadata fields create confident-but-wrong inference.

Each paid field is tested in a separate privacy-feasible counterfactual release
using the entire metadata remainder. Results are event rates over cell x trial,
with cluster-bootstrap confidence intervals over cells. They are not percentages
of unique cells and are not the deployed joint-release behavior.
"""

from __future__ import annotations
from pathlib import Path
import os
import numpy as np
import pandas as pd

import dp_metadata_pipeline as P

K_VALUES = [3, 5, 10]
SMOKE = os.environ.get("DP_METADATA_SMOKE", "0") == "1"
N_TRIALS = 3 if SMOKE else 100
OUTPUT_DIR = Path(os.environ.get("DP_RESULTS_DIR", "evaluation_results"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GRID_SIZES = [10] if SMOKE else [10, 15, 20, 25]
QUERY_BUDGETS = [0.5] if SMOKE else [0.5, 0.3, 0.2, 0.1]
COVERAGE_LEVEL = 0.90
EFFECT_TOL = 1e-9
SEED = P.RANDOM_SEED
MECHANISM = P.MECHANISM
FIELDS = P.PAID_FIELDS + ['tau_agg_comp']


def topk_indices(values, k):
    k = min(k, len(values))
    return set(np.argsort(-np.asarray(values), kind='stable')[:k].tolist())


def topk_accuracy(true_set, est_set, k):
    return len(true_set & est_set) / max(k, 1)


def cluster_bootstrap_rate(df, event_col, cluster='cell_idx', n_boot=2000, seed=SEED):
    cells = np.asarray(sorted(df[cluster].unique()))
    if len(cells) == 0:
        return np.nan, np.nan, np.nan
    per = df.groupby(cluster)[event_col].mean().reindex(cells).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), size=(n_boot, len(per)))
    vals = per[idx].mean(axis=1)
    return float(per.mean()), float(np.quantile(vals, .025)), float(np.quantile(vals, .975))


def isolated_summary(cd, T, Y, nu, field, query_budget, cal_models, rng):
    base = P.posterior_summary(Y, {}, {}, cal_models, MECHANISM)
    if field == 'tau_agg_comp':
        return base, base
    b = {field: P.TOTAL_BUDGET - query_budget}
    tr = P.generate_metadata(cd, T, Y, nu, MECHANISM, b, rng)
    post = P.posterior_summary(Y, tr, b, cal_models, MECHANISM)
    return base, post


def run_config(grid_data, cell_totals, query_budget, cal_models, n_trials=N_TRIALS, seed=SEED):
    rng = np.random.default_rng(seed)
    cells = []
    for i, row in cell_totals.reset_index(drop=True).iterrows():
        cd = grid_data[(grid_data.cell_x == row.cell_x) & (grid_data.cell_y == row.cell_y)]
        T = float(np.clip(cd.pings.to_numpy(dtype=float), 0, P.C).sum())
        cells.append({'cell_idx': i, 'cell_data': cd, 'T': T,
                      'evaluation_stratum': row.evaluation_stratum})
    n = len(cells)
    true = np.array([c['T'] for c in cells])
    true_sets = {k: topk_indices(true, k) for k in K_VALUES}

    event_rows = []
    trial_rows = []
    for trial in range(n_trials):
        base_mean = np.zeros(n); base_var = np.zeros(n)
        field_mean = {f: np.zeros(n) for f in FIELDS}
        field_var = {f: np.zeros(n) for f in FIELDS}

        for i,c in enumerate(cells):
            T,Y,nu = P.run_base_mechanism(c['cell_data'], MECHANISM, query_budget, rng)
            b0 = P.posterior_summary(Y, {}, {}, cal_models, MECHANISM)
            base_mean[i], base_var[i] = b0['mean_post'], b0['var_post']
            lo0,hi0 = P.credible_interval(base_mean[i], base_var[i], COVERAGE_LEVEL)
            covered0 = lo0 <= c['T'] <= hi0

            for f in FIELDS:
                if f == 'tau_agg_comp':
                    s = b0
                else:
                    b = {f: P.TOTAL_BUDGET - query_budget}
                    tr = P.generate_metadata(c['cell_data'], T, Y, nu, MECHANISM, b, rng)
                    s = P.posterior_summary(Y, tr, b, cal_models, MECHANISM)
                field_mean[f][i], field_var[f][i] = s['mean_post'], s['var_post']
                lof,hif = P.credible_interval(s['mean_post'], s['var_post'], COVERAGE_LEVEL)
                var_red = base_var[i] - s['var_post']
                err0 = abs(base_mean[i] - c['T'])
                err1 = abs(s['mean_post'] - c['T'])
                event_rows.append({
                    'trial': trial, 'cell_idx': i, 'field': f,
                    'evaluation_stratum': c['evaluation_stratum'], 'T': c['T'],
                    'var_reduction': var_red,
                    'error_base': err0, 'error_with': err1,
                    'error_change': err1 - err0,
                    'misleading_event': float((var_red > EFFECT_TOL) and (err1 - err0 > EFFECT_TOL)),
                    'helpful_event': float((var_red > EFFECT_TOL) and (err0 - err1 > EFFECT_TOL)),
                    'covered_base': float(covered0),
                    'covered_with': float(lof <= c['T'] <= hif),
                })

        for f in FIELDS:
            for k in K_VALUES:
                a0 = topk_accuracy(true_sets[k], topk_indices(base_mean,k), k)
                a1 = topk_accuracy(true_sets[k], topk_indices(field_mean[f],k), k)
                trial_rows.append({
                    'trial': trial, 'field': f, 'k': k,
                    'acc_base': a0, 'acc_with': a1, 'delta_accuracy': a1-a0,
                    'mean_var_reduction': float(np.mean(base_var-field_var[f])),
                })
    return pd.DataFrame(event_rows), pd.DataFrame(trial_rows), true


def main(filepath=P.ROME_PATH, sf_filepath=None):
    sf = P.public_calibration_cells(sf_filepath)
    summary_rows = []
    all_events = []
    for g in GRID_SIZES:
        gd, ct = P.preprocess_data(filepath, grid_size=g)
        for qb in QUERY_BUDGETS:
            cal_models = P.build_public_calibration_models(
                sf, MECHANISM, qb, seed=SEED + int(1000*qb) + g
            )
            events,trials,true = run_config(gd,ct,qb,cal_models,seed=SEED+g+int(1000*qb))
            events['grid_size']=g; events['query_budget']=qb; events['mechanism']=MECHANISM
            all_events.append(events)
            for f in FIELDS:
                ef = events[events.field==f]
                m,lo,hi = cluster_bootstrap_rate(ef,'misleading_event',seed=SEED+g)
                cb,cblo,cbhi = cluster_bootstrap_rate(ef,'covered_base',seed=SEED+g+1)
                cw,cwlo,cwhi = cluster_bootstrap_rate(ef,'covered_with',seed=SEED+g+2)
                for k in K_VALUES:
                    tk = trials[(trials.field==f)&(trials.k==k)]
                    summary_rows.append({
                        'field':f,'mechanism':MECHANISM,'grid_size':g,'query_budget':qb,
                        'metadata_budget':0.0 if f=='tau_agg_comp' else P.TOTAL_BUDGET-qb,
                        'k':k,'n_cells':len(ct),'n_trials':N_TRIALS,
                        'misleading_event_rate_pct':100*m,
                        'misleading_event_rate_ci_low_pct':100*lo,
                        'misleading_event_rate_ci_high_pct':100*hi,
                        'coverage_base_pct':100*cb,'coverage_base_ci_low_pct':100*cblo,
                        'coverage_base_ci_high_pct':100*cbhi,
                        'coverage_with_pct':100*cw,'coverage_with_ci_low_pct':100*cwlo,
                        'coverage_with_ci_high_pct':100*cwhi,
                        'mean_acc_base':tk.acc_base.mean(),'mean_acc_with':tk.acc_with.mean(),
                        'mean_delta_accuracy':tk.delta_accuracy.mean(),
                        'mean_var_reduction':tk.mean_var_reduction.mean(),
                    })
    pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / f'misleading_sweep_results_{MECHANISM}.csv',index=False)
    pd.concat(all_events,ignore_index=True).to_csv(OUTPUT_DIR / f'misleading_event_level_{MECHANISM}.csv',index=False)


def fragility(filepath=P.ROME_PATH, sf_filepath=None, grid_size=20, query_budget=0.5,
              k=5, n_trials=(3 if SMOKE else 100), n_bins=10):
    """True-boundary characterization using isolated fields; not a deployable gate."""
    sf = P.public_calibration_cells(sf_filepath)
    cal = P.build_public_calibration_models(sf,MECHANISM,query_budget,seed=SEED+777)
    gd,ct=P.preprocess_data(filepath,grid_size)
    cells=[]
    for i,row in ct.reset_index(drop=True).iterrows():
        cd=gd[(gd.cell_x==row.cell_x)&(gd.cell_y==row.cell_y)]
        T=float(np.clip(cd.pings.to_numpy(float),0,P.C).sum())
        cells.append((i,cd,T))
    true=np.array([c[2] for c in cells]); ts=topk_indices(true,k)
    srt=np.sort(true)[::-1]; kk=min(k,len(true))
    boundary=.5*(srt[kk-1]+srt[kk]) if kk<len(true) else srt[kk-1]
    scale=P.noise_param(P.C,query_budget,MECHANISM)
    frag=np.abs(true-boundary)/scale
    # Fixed deciles based on cells, not on repeated trials.
    try:
        bins=pd.qcut(frag,q=n_bins,labels=False,duplicates='drop')
    except ValueError:
        bins=np.zeros(len(frag),dtype=int)
    rng=np.random.default_rng(SEED+888)
    rows=[]
    for trial in range(n_trials):
        base_est=np.zeros(len(cells)); est={f:np.zeros(len(cells)) for f in FIELDS}
        for j,(idx,cd,Ttruth) in enumerate(cells):
            T,Y,nu=P.run_base_mechanism(cd,MECHANISM,query_budget,rng)
            b0=P.posterior_summary(Y,{}, {},cal,MECHANISM); base_est[j]=b0['mean_post']
            for f in FIELDS:
                if f=='tau_agg_comp': s=b0
                else:
                    b={f:P.TOTAL_BUDGET-query_budget}
                    tr=P.generate_metadata(cd,T,Y,nu,MECHANISM,b,rng)
                    s=P.posterior_summary(Y,tr,b,cal,MECHANISM)
                est[f][j]=s['mean_post']
        base_set=topk_indices(base_est,k)
        for f in FIELDS:
            with_set=topk_indices(est[f],k)
            for j in range(len(cells)):
                truth=j in ts; bcorrect=(j in base_set)==truth; wcorrect=(j in with_set)==truth
                rows.append({'trial':trial,'cell_idx':j,'field':f,'bin':int(bins[j]),
                             'fragility':frag[j],'harm':float(bcorrect and not wcorrect),
                             'help':float((not bcorrect) and wcorrect),
                             'mechanism':MECHANISM,'grid_size':grid_size,
                             'query_budget':query_budget,'k':k})
    ev=pd.DataFrame(rows)
    out=ev.groupby(['field','bin'],as_index=False).agg(
        n_events=('harm','size'), harm_rate=('harm','mean'), help_rate=('help','mean'),
        mean_fragility=('fragility','mean'))
    out['harm_rate_pct']=100*out.harm_rate; out['help_rate_pct']=100*out.help_rate
    out.to_csv(OUTPUT_DIR / f'fragility_bins_{MECHANISM}.csv',index=False)
    ev.to_csv(OUTPUT_DIR / f'fragility_event_level_{MECHANISM}.csv',index=False)


if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='fragility': fragility()
    else: main()
