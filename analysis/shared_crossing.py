"""One crossing per coupon across policies and budgets, with two treatments of exact-length hits."""
import numpy as np
import pandas as pd
from factorial import I,O,save
from visual_bounds import parent,combine
from paired import interval as boot
from scipy.stats import binomtest

def acquisitions():
    rows=[]
    for line in (I/'7079_acquisitions.txt').read_text('utf8').splitlines():
        if not line or line.startswith('#'):continue
        page,part,unit,values=line.split('|')
        dat=np.array([[float(n) for n in v.split(':')] for v in values.split()])
        t=dat[:,0]*1000;a=dat[:,1];target=a[0]+.250
        reached=np.flatnonzero(a>=target-1e-9)
        if len(reached):
            i=reached[0];exact=abs(a[i]-target)<1e-9
            lo=t[i-1];hi=t[i]
            interp=hi if exact else lo+(hi-lo)*(target-a[i-1])/(a[i]-a[i-1])
            nominal=hi if exact else lo
        else:exact=False;lo=hi=interp=nominal=np.nan
        rows.append(dict(unit=unit,stock=parent(unit),source_page=int(page),table_part=part,start=a[0],target=target,exact=exact,previous_strict=lo,first_reached=hi,original_lower=nominal,interpolated=interp))
    return pd.DataFrame(rows)

def extrema(lo,hi,release,dates,coefs,left_open=True):
    """Range of a mean contrast of signed absolute errors; (lo,hi] and conditional presence."""
    cuts=np.unique(np.clip(np.r_[lo,hi,release,dates.ravel()],lo,hi))
    vals=[];optional=False
    def read(t,mask):
        return (np.abs(dates[:,mask]-t)*coefs[:,None]).sum(axis=0).mean()
    for left,right in zip(cuts[:-1],cuts[1:]):
        keep=release<(left+right)/2
        if keep.any():vals.extend([read(left,keep),read(right,keep)])
        else:optional=True
    for t in cuts:
        if left_open and hi>lo and t==lo:continue
        keep=release<t
        if keep.any():vals.append(read(t,keep))
        else:optional=True
    return (min(vals),max(vals),optional) if vals else (np.nan,np.nan,True)

def run():
    raw=acquisitions();assert len(raw)==71 and raw.interpolated.notna().sum()==70
    save(raw,'threshold_interval_origins.csv')
    inputs=pd.read_csv(I/'frozen_equal.csv.gz').query("family=='NASA 7079' and k>1")
    anchors=raw.set_index('unit')
    info=inputs.drop_duplicates('unit').set_index('unit')
    np.testing.assert_allclose(anchors.loc[info.index,'interpolated'],info['T'],atol=.0001,equal_nan=True)
    np.testing.assert_allclose(anchors.loc[info.index,'original_lower'],info.lo,atol=.0001,equal_nan=True)
    np.testing.assert_allclose(anchors.loc[info.index,'first_reached'],info.hi,atol=.0001,equal_nan=True)
    paths=pd.read_csv(O/'policy_paths.csv.gz').query("family=='NASA 7079'")
    paths=paths.pivot(index=['unit','head','k'],columns=['fraction','policy'],values='date')
    purposes={f'{a}-J@{b:g}':[(1.,b,a),(-1.,b,'J')] for a in ['V','S'] for b in [.25,.5,1.,2.]}
    purposes['VJ@1 - VJ@0.25']=[(1.,1.,'V'),(-1.,1.,'J'),(-1.,.25,'V'),(1.,.25,'J')]
    unit_rows=[]
    for (u,head),h in paths.groupby(level=['unit','head']):
        h=h.droplevel(['unit','head']).sort_index()
        a=anchors.loc[u]
        if not np.isfinite(a.interpolated):continue
        rel=inputs[inputs.unit==u].set_index('k').loc[h.index,'release'].to_numpy()
        for name,terms in purposes.items():
            vals=np.vstack([h[b,p].to_numpy() for _,b,p in terms]);c=np.array([sign for sign,_,_ in terms]);keep=rel<a.interpolated
            score=(np.abs(vals[:,keep]-a.interpolated)*c[:,None]).sum(axis=0).mean() if keep.any() else np.nan
            for convention,L in [('exact-hit',a.original_lower),('last-negative',a.previous_strict)]:
                lo,hi,opt=extrema(L,a.first_reached,rel,vals,c)
                unit_rows.append(dict(unit=u,stock=a.stock,head=head,contrast=name,convention=convention,raw_exact=bool(a.exact),reports=int(keep.sum()),point=score,lower=lo,upper=hi,optional=opt))
    units=pd.DataFrame(unit_rows);save(units,'same_date_units.csv.gz')
    stats=[];stocks=[]
    for key,g in units.groupby(['head','contrast','convention']):
        ids=dict(zip(['head','contrast','convention'],key));gs=[]
        for stock,q in g.groupby('stock'):
            lo,hi,opt=combine(list(q[['lower','upper','optional']].itertuples(index=False,name=None)))
            gs.append(dict(stock=stock,point=q.point.mean(),lower=lo,upper=hi,optional=opt));stocks.append(dict(**ids,**gs[-1]))
        gg=pd.DataFrame(gs);v=gg.point.dropna().to_numpy();l,u,_=combine(list(gg[['lower','upper','optional']].itertuples(index=False,name=None)))
        wins=int((v>1.e-6).sum());loss=int((v< -1.e-6).sum());ci=boot(v);leave=(v.sum()-v)/(len(v)-1)
        stats.append(dict(**ids,n_groups=len(v),units_scored=g.point.notna().sum(),reports=g.reports.sum(),point=v.mean(),ci_low=ci[0],ci_high=ci[1],lower=l,upper=u,improved=wins,worsened=loss,tied=len(v)-wins-loss,sign_p=binomtest(wins,wins+loss).pvalue if wins+loss else 1.,min_drop_one=leave.min(),max_drop_one=leave.max()))
    save(pd.DataFrame(stocks),'same_date_stocks.csv')
    t=pd.DataFrame(stats);save(t,'same_date_summary.csv')
    # Reconstruct all original reported compatible intervals for S-J and V-J in the primary material.
    original=pd.read_csv(O/'factorial.csv').query("family=='NASA 7079'").set_index(['head','fraction'])
    for row in t[t.convention.eq('exact-hit') & ~t.contrast.str.contains(' ')].itertuples():
        pair,frac=row.contrast.split('@');ab=pair.replace('-','')
        old=original.loc[row.head,float(frac)]
        np.testing.assert_allclose([row.point,row.lower,row.upper],[old[ab],old[ab+'_low'],old[ab+'_high']],rtol=0,atol=.0001)
    grids=[]
    for head in ['full','residual','blend']:
        cases=[]
        for (unit,_),group in paths.xs(head,level='head',drop_level=False).groupby(level=['unit','head']):
            a=anchors.loc[unit]
            if not np.isfinite(a.interpolated):continue
            h=group.droplevel(['unit','head']).sort_index()
            rel=inputs[inputs.unit==unit].set_index('k').loc[h.index,'release'].to_numpy()
            dates=np.vstack([h[b,p].to_numpy() for _,b,p in purposes['VJ@1 - VJ@0.25']])
            cases.append((a.stock,a.original_lower,a.interpolated,a.first_reached,rel,dates))
        for left in np.linspace(0,1,9):
            for right in np.linspace(0,1,9):
                grouped={}
                for stock,L,T,U,rel,dates in cases:
                    lo=T-left*(T-L);hi=T+right*(U-T)
                    bounds=extrema(lo,hi,rel,dates,np.array([1,-1,-1,1]),left_open=abs(lo-L)<1e-8)
                    grouped.setdefault(stock,[]).append(bounds)
                lo,hi,_=combine([combine(v) for v in grouped.values()])
                grids.append(dict(head=head,early=left,late=right,lower=lo,upper=hi))
    grid=pd.DataFrame(grids);save(grid,'interaction_grid.csv')
    last=grid[(grid.early==1)&(grid.late==1)].set_index('head')
    ref=t[(t.convention=='exact-hit')&(t.contrast=='VJ@1 - VJ@0.25')].set_index('head')
    np.testing.assert_allclose(last[['lower','upper']],ref.loc[last.index,['lower','upper']],atol=.0001)
    print(t[(t['head']=='full') & (t.contrast.isin(['V-J@1','S-J@1','V-J@0.25','VJ@1 - VJ@0.25']))][['contrast','convention','point','lower','upper']].round(2).to_string(index=False))
if __name__=='__main__':run()

