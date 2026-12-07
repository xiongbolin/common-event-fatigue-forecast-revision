"""Paired, stock-weighted policy gains and matched physical comparisons of simplified heads."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from factorial import I,O,save
from visual_bounds import parent,possible,combine
def interval(values):
    v=np.asarray(values,float)
    ix=np.random.default_rng(20261206).integers(0,len(v),(8000,len(v)))
    return np.quantile(v[ix].mean(axis=1),[.025,.975])
def run():
    d=pd.read_csv(O/'unit_mae.csv.gz').query("family=='NASA 7079' and head=='full' and fraction==1").set_index('unit')
    g=d[['S','V','J']].groupby(d.index.map(parent)).mean()
    out=[]
    for a in ['S','V']:
        delta=g[a]-g.J; ci=interval(delta);wins=int((delta>1.e-6).sum());loss=int((delta< -1.e-6).sum())
        out.append(dict(comparator=a,group_MAE=g[a].mean(),J_MAE=g.J.mean(),gain=delta.mean(),ci_low=ci[0],ci_high=ci[1],improved=wins,worsened=loss,tied=len(g)-wins-loss,sign_p=binomtest(wins,wins+loss).pvalue))
    save(pd.DataFrame(out),'primary_stock_inference.csv')
    paths=pd.read_csv(O/'policy_paths.csv.gz').query("fraction==1 and policy=='J' and family in ['NASA 7079','A572']")
    keys=['family','unit','series','k']; baseline=pd.read_csv(I/'frozen_equal.csv.gz')
    d=paths.pivot(index=keys,columns='head',values='date').reset_index().merge(baseline[keys+['release','T','lo','hi','origin','eligible','late']],on=keys,validate='one_to_one')
    pairs=[];rows=[]
    for fam,z in d.groupby('family'):
        for head in ['residual','blend']:
            for window in ['all','last fifth']:
                for u,h in z.groupby('unit'):
                    assert h.series.nunique()==1
                    h=h.sort_values('k');meta=h.iloc[0]
                    if not np.isfinite(meta['T']+meta.lo+meta.hi):continue
                    use=h.eligible.astype(bool)&(True if window=='all' else h.late.astype(bool))
                    a=abs(h.loc[use,'full']-meta['T']).mean();b=abs(h.loc[use,head]-meta['T']).mean()
                    limits=possible(meta.lo,meta.hi,meta.origin,h.release.to_numpy(),h.full.to_numpy(),h[head].to_numpy(),window)
                    pairs.append(dict(family=fam,head=head,window=window,unit=u,stock=parent(u) if fam=='NASA 7079' else u,full=a,alternative=b,diff=a-b,reports=int(use.sum()),**limits))
    p=pd.DataFrame(pairs);save(p,'head_paired_units.csv')
    for (fam,head,win),h in p.groupby(['family','head','window']):
        for level in (['specimen','stock'] if fam=='NASA 7079' else ['specimen']):
            key='unit' if level=='specimen' else 'stock'
            m=h.groupby(key)[['full','alternative','diff']].mean().dropna()
            fixed=[combine(list(b[['lower','upper','optional']].itertuples(index=False,name=None))) for _,b in h.groupby(key)]
            low,hi,_=combine(fixed);lo_ci,hi_ci=interval(m['diff'])
            rows.append(dict(family=fam,head=head,window=win,weight=level,n=len(m),reports=h.reports.sum(),mae_full=m.full.mean(),mae_alternative=m.alternative.mean(),gain=m['diff'].mean(),ci_low=lo_ci,ci_high=hi_ci,timing_low=low,timing_high=hi))
    save(pd.DataFrame(rows),'head_paired_summary.csv')
if __name__=='__main__':run()

