"""Repeated-split public calibration and cross-city transfer evaluation.

For each Rome split, Rome-fitted and SF-transfer allocations are evaluated on
the identical held-out Rome cells under a held-out target covariance model.
This is an evaluation-only use of target data; deployment calibration remains SF-only.
"""
from __future__ import annotations
from pathlib import Path
import os
import numpy as np
import pandas as pd
import dp_metadata_pipeline as P

OUTPUT_DIR = Path(os.environ.get("DP_RESULTS_DIR", "evaluation_results"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MECHANISM=P.MECHANISM
GRID_SIZE=20
N_SPLITS=2 if os.environ.get("DP_METADATA_SMOKE", "0") == "1" else 20
BASE_SEED=P.RANDOM_SEED
TRAIN_FRAC=.70


def load_rome_cells(filepath=P.ROME_PATH,grid_size=GRID_SIZE):
    gd,ct=P.preprocess_data(filepath,grid_size)
    out=[]
    for _,row in ct.iterrows():
        cd=gd[(gd.cell_x==row.cell_x)&(gd.cell_y==row.cell_y)]
        out.append(cd[['pings']].reset_index(drop=True))
    return out


def split_cells(cells,seed):
    rng=np.random.default_rng(seed); idx=rng.permutation(len(cells)); k=int(TRAIN_FRAC*len(cells))
    return [cells[i] for i in idx[:k]],[cells[i] for i in idx[k:]]


def eval_allocation_on_target(allocation, target_models, mechanism, budget):
    rows=target_models['rows']
    props=rows['tier'].value_counts(normalize=True).to_dict()
    deltas=np.array([P.SENSITIVITY[f] for f in P.PAID_FIELDS],float)
    total=0.0
    by_tier={}
    for tier in P.TIERS:
        mdl=target_models['tiers'][tier]; S=mdl.covariance
        V=float(S[0,0]); c=S[1:,0]; W=S[1:,1:]
        b=np.array([allocation[tier][f] for f in P.PAID_FIELDS],float)
        u=P.full_covariance_utility(b,c,W,deltas,mechanism,V)
        by_tier[tier]=u; total += props.get(tier,0.0)*u
    return float(total),by_tier


def allocation_from_cells(cells,mechanism,budget,query_budget,seed):
    models=P.build_public_calibration_models(cells,mechanism,query_budget,seed=seed)
    alloc=P.tier_allocations(mechanism,cells,budget,query_budget,
                             calibration_models=models,seed=seed)
    return alloc,models


def main(sf_filepath=None,rome_filepath=P.ROME_PATH):
    sf=P.load_sf_cells(sf_filepath,GRID_SIZE); rome=load_rome_cells(rome_filepath,GRID_SIZE)
    rows=[]

    # Within-SF repeated splits.
    for r in range(N_SPLITS):
        seed=BASE_SEED+r
        sftr,sfte=split_cells(sf,seed)
        a,_=allocation_from_cells(sftr,MECHANISM,P.REMAIN_BUDGET,P.QUERY_BUDGET,seed+100)
        tm=P.build_public_calibration_models(sfte,MECHANISM,P.QUERY_BUDGET,seed=seed+200)
        u,_=eval_allocation_on_target(a,tm,MECHANISM,P.REMAIN_BUDGET)
        rows.append({'split':r,'setting':'SF->SF','utility':u})

    # Cross-city and Rome-fitted use exactly the same held-out Rome cells per split.
    sf_alloc,_=allocation_from_cells(sf,MECHANISM,P.REMAIN_BUDGET,P.QUERY_BUDGET,BASE_SEED+5000)
    for r in range(N_SPLITS):
        seed=BASE_SEED+10000+r
        rtr,rte=split_cells(rome,seed)
        rome_fit,_=allocation_from_cells(rtr,MECHANISM,P.REMAIN_BUDGET,P.QUERY_BUDGET,seed+100)
        target=P.build_public_calibration_models(rte,MECHANISM,P.QUERY_BUDGET,seed=seed+200)
        un,_=eval_allocation_on_target(rome_fit,target,MECHANISM,P.REMAIN_BUDGET)
        ux,_=eval_allocation_on_target(sf_alloc,target,MECHANISM,P.REMAIN_BUDGET)
        rows += [
            {'split':r,'setting':'Rome->Rome','utility':un},
            {'split':r,'setting':'SF->Rome','utility':ux},
        ]

    df=pd.DataFrame(rows); df.to_csv(OUTPUT_DIR / f'cross_city_calibration_results_{MECHANISM}.csv',index=False)
    summary=[]
    for setting,g in df.groupby('setting'):
        m=g.utility.mean(); lo,hi=np.quantile(g.utility,[.025,.975])
        summary.append({'setting':setting,'n_splits':len(g),'mean_utility':m,
                        'q025_utility':lo,'q975_utility':hi})
    s=pd.DataFrame(summary)
    # Paired transfer/Rome-fitted ratios on the same Rome split.
    piv=df[df.setting.isin(['Rome->Rome','SF->Rome'])].pivot(index='split',columns='setting',values='utility')
    ratio=100*piv['SF->Rome']/piv['Rome->Rome']
    s=pd.concat([s,pd.DataFrame([{'setting':'Transfer/Rome-fitted %','n_splits':len(ratio),
                                 'mean_utility':ratio.mean(),'q025_utility':ratio.quantile(.025),
                                 'q975_utility':ratio.quantile(.975)}])],ignore_index=True)
    s.to_csv(OUTPUT_DIR / f'cross_city_calibration_summary_{MECHANISM}.csv',index=False)
    print(s.to_string(index=False))

if __name__=='__main__': main()
