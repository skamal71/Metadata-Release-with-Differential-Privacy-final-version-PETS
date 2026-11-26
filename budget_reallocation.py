"""Compare spending privacy budget on metadata versus the primary query.

The primary comparison uses a total epsilon budget of 1.5:
  split:      query epsilon 0.5 + metadata epsilon 1.0
  base-only:  query epsilon 1.5 + no metadata

Laplace uses pure epsilon-DP. Gaussian uses approximate (epsilon, delta)-DP
with the global delta configured by DP_DELTA_TOTAL.
"""
from __future__ import annotations
from pathlib import Path
import os
import numpy as np
import pandas as pd
import dp_metadata_pipeline as P

OUTPUT_DIR = Path(os.environ.get("DP_RESULTS_DIR", "evaluation_results"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SEED=P.RANDOM_SEED
N_TRIALS=3 if os.environ.get("DP_METADATA_SMOKE", "0") == "1" else 100
GRID_SIZE=20


def _covered90(T, mean, var):
    lo, hi = P.credible_interval(mean, var, 0.90)
    return float(lo <= T <= hi)


def _nlpd(T, mean, var):
    v=max(float(var),1e-12)
    return float(0.5*(np.log(2*np.pi*v)+(float(T)-float(mean))**2/v))


def evaluate(filepath=P.ROME_PATH, sf_filepath=None, mechanism=P.MECHANISM,
             total_budget=P.TOTAL_BUDGET, query_split=P.QUERY_BUDGET,
             label='split_vs_query_only'):
    rng=np.random.default_rng(SEED)
    gd,ct=P.preprocess_data(filepath,GRID_SIZE)
    sf=P.public_calibration_cells(sf_filepath)
    remain=total_budget-query_split

    split_models=P.build_public_calibration_models(sf,mechanism,query_split,seed=SEED+11)
    split_alloc=P.tier_allocations(mechanism,sf,remain,query_split,
                                   calibration_models=split_models,seed=SEED+11)
    full_models=P.build_public_calibration_models(sf,mechanism,total_budget,seed=SEED+12)

    rows=[]
    for ci,row in ct.reset_index(drop=True).iterrows():
        cd=gd[(gd.cell_x==row.cell_x)&(gd.cell_y==row.cell_y)]
        T=float(np.clip(cd.pings.to_numpy(float),0,P.C).sum())
        for trial in range(N_TRIALS):
            # Independent mechanism draws, but deterministic RNG stream.
            _,Ys,ns=P.run_base_mechanism(cd,mechanism,query_split,rng)
            tier=P.assign_tier_from_Y(Ys); b=split_alloc[tier]
            tr=P.generate_metadata(cd,T,Ys,ns,mechanism,b,rng)
            ss=P.posterior_summary(Ys,tr,b,split_models,mechanism)

            _,Yf,_=P.run_base_mechanism(cd,mechanism,total_budget,rng)
            sf0=P.posterior_summary(Yf,{}, {},full_models,mechanism)
            rows.append({
                'comparison':label,'mechanism':mechanism,'cell_idx':ci,'trial':trial,
                'evaluation_stratum':row.evaluation_stratum,'T':T,
                'split_query_budget':query_split,'split_metadata_budget':remain,
                'base_only_query_budget':total_budget,
                'split_post_var':ss['var_post'],'base_only_post_var':sf0['var_post'],
                'split_abs_error':abs(ss['mean_post']-T),
                'base_only_abs_error':abs(sf0['mean_post']-T),
                'split_coverage90':_covered90(T,ss['mean_post'],ss['var_post']),
                'base_only_coverage90':_covered90(T,sf0['mean_post'],sf0['var_post']),
                'split_nlpd':_nlpd(T,ss['mean_post'],ss['var_post']),
                'base_only_nlpd':_nlpd(T,sf0['mean_post'],sf0['var_post']),
            })
    df=pd.DataFrame(rows)
    
    suffix = ''
    df.to_csv(OUTPUT_DIR / f'reallocation_results_{mechanism}{suffix}.csv',index=False)
    summ=df.groupby('evaluation_stratum',as_index=False).agg(
        split_post_var=('split_post_var','mean'),base_only_post_var=('base_only_post_var','mean'),
        split_abs_error=('split_abs_error','mean'),base_only_abs_error=('base_only_abs_error','mean'),
        split_coverage90=('split_coverage90','mean'),base_only_coverage90=('base_only_coverage90','mean'),
        split_nlpd=('split_nlpd','mean'),base_only_nlpd=('base_only_nlpd','mean'))
    glob=pd.DataFrame([{
        'evaluation_stratum':'Global',
        'split_post_var':df.split_post_var.mean(),'base_only_post_var':df.base_only_post_var.mean(),
        'split_abs_error':df.split_abs_error.mean(),'base_only_abs_error':df.base_only_abs_error.mean(),
        'split_coverage90':df.split_coverage90.mean(),'base_only_coverage90':df.base_only_coverage90.mean(),
        'split_nlpd':df.split_nlpd.mean(),'base_only_nlpd':df.base_only_nlpd.mean()}])
    out=pd.concat([summ,glob],ignore_index=True)
    out['lower_variance']=np.where(out.split_post_var<out.base_only_post_var,'metadata split','base query')
    out['lower_abs_error']=np.where(out.split_abs_error<out.base_only_abs_error,'metadata split','base query')
    out.to_csv(OUTPUT_DIR / f'reallocation_summary_{mechanism}{suffix}.csv',index=False)
    print(out.to_string(index=False))
    return df,out


if __name__=='__main__':
    evaluate()
