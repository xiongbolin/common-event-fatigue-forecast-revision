"""Verify timing, initialization, and all four shared-date terms from issued dates."""
from itertools import combinations
import json
import numpy as np
import pandas as pd
from factorial import I, O, KEY, save
from ledger5 import WEIGHTS
from release_mechanism import interval
from visual_bounds import parent

def visits():
    d = pd.read_csv(I / 'inspection_ledger.csv.gz')
    for ids, g in d.groupby(KEY + ['penalty']):
        args = WEIGHTS[ids[-1]]
        records = list(g.sort_values('k').itertuples())
        now = [records[0].current]
        late = [records[0].delayed]
        for prev, rec in zip(records, records[1:]):
            assert rec.previous_s == prev.s
            def issue(history, verification):
                bounds, _ = interval(history, verification, rec.B, *args)
                return float(np.clip(rec.proposal, *bounds))
            issued = issue(now, rec.s)
            withheld = issue(late, prev.s)
            once = issue(now, prev.s)
            np.testing.assert_allclose([issued, withheld, once], [rec.current, rec.delayed, rec.stale_once], atol=5e-6, rtol=0)
            now.append(issued)
            late.append(withheld)
    src = d[d.penalty.eq('equal')].copy()
    src['delivery_lag'] = src.release - src.s
    src['at_acquisition'] = (src.k > 1) & (src.s < src['T'])
    src['at_delivery'] = (src.k > 1) & (src.release < src['T'])
    assert (src.at_delivery == src.eligible).all()
    src['revisit'] = src.k > 1
    tab = src.groupby(['family','delivery_lag'], as_index=False).agg(all_records=('k','size'),revisits=('revisit','sum'),eligible_at_acquisition=('at_acquisition','sum'),eligible_at_delivery=('at_delivery','sum'))
    assert len(tab) == 19 and int(tab.revisits.sum()) == 1106 and int(tab.eligible_at_delivery.sum()) == 1037
    assert tab.groupby('delivery_lag').all_records.sum().to_dict() == {0:1461,500:42}
    save(tab,'visit_conventions.csv')
    discard = src.loc[src.at_acquisition & ~src.at_delivery, KEY+['k','s','release','T']]
    assert len(discard) == 3 and set(discard.family) == {'Delft CA'}
    save(discard,'delivery_crossing_cases.csv')
    starts = pd.read_csv(O/'reconstructed_proposals.csv.gz').query('k == 1').set_index(KEY).full
    chk = pd.read_csv(O/'matched_V_prefix.csv.gz')
    for rec in chk.itertuples():
        assert abs(json.loads(rec.history_V)[0]-starts.loc[rec.family,rec.unit,rec.series]) < 2e-5

def clocks():
    d = pd.read_csv(O/'clock_schedule_paths.csv.gz').query('eligible').copy()
    rows=[]
    ref=pd.read_csv(O/'clock_schedule_summary.csv').set_index('family')
    for name,g in d.groupby('family'):
        e = g[['unit']].copy()
        for rule in ['S','V','J']:
            e[rule]=abs(g[rule]-g['T'])
        unit = e.groupby('unit')[['S','V','J']].mean()
        weight = unit.groupby([parent(s) for s in unit.index]).mean() if name=='NASA 7079' else unit
        mean = weight.mean()
        np.testing.assert_allclose(mean, ref.loc[name,['S_error','V_error','J_error']].astype(float),rtol=0,atol=2e-7)
        rows.append(dict(family=name,specimens=len(unit),reports=len(g),weight_units=len(weight),S=mean.S,V=mean.V,J=mean.J,gain=mean.V-mean.J,rounded_gain=int(np.rint(mean.V-mean.J)),difference_of_rounded=int(np.rint(mean.V)-np.rint(mean.J))))
    save(pd.DataFrame(rows),'clock_scores_unrounded.csv')

def aggregate(items):
    """Enumerate optional members instead of sorting and trimming their extrema."""
    fixed=[v for v in items if np.isfinite(v[0]) and not v[2]]
    optional=[v for v in items if np.isfinite(v[0]) and v[2]]
    if not fixed and not optional:
        return np.nan,np.nan,True
    lower=[];upper=[]
    for size in range(len(optional)+1):
        for subset in combinations(optional,size):
            kept=fixed+list(subset)
            if kept:
                lower.append(sum(x[0] for x in kept)/len(kept))
                upper.append(sum(x[1] for x in kept)/len(kept))
    return min(lower),max(upper),not fixed

def time_ranges():
    paths=pd.read_csv(O/'policy_paths.csv.gz').query("family == 'NASA 7079'")
    anchors=pd.read_csv(O/'threshold_interval_origins.csv').set_index('unit')
    visits=pd.read_csv(I/'frozen_equal.csv.gz').query("family == 'NASA 7079' and k > 1").set_index(['unit','k'])
    signed=np.array([[1.,-1,0,0],[0,0,1,-1],[1,-1,-1,1]])
    labels=['V-J@1','V-J@0.25','VJ@1 - VJ@0.25']
    rows=[]
    for head,rr in paths.groupby('head'):
        bins={key:{} for key in labels}
        for name,part in rr.groupby('unit'):
            a=anchors.loc[name]
            if not np.isfinite(a.interpolated):
                continue
            wide=part.pivot(index='k',columns=['fraction','policy'],values='date').sort_index()
            dates=np.array([wide[1,'V'],wide[1,'J'],wide[.25,'V'],wide[.25,'J']])
            rel=visits.loc[name].loc[wide.index,'release'].to_numpy()
            lower,upper=a.original_lower,a.first_reached
            knots=sorted(set([lower,upper]+[float(x) for x in np.r_[dates.ravel(),rel] if lower < x < upper]))
            probes=[(x,x) for x in knots if x>lower or lower==upper]
            probes += [(x,(l+r)/2) for l,r in zip(knots,knots[1:]) for x in [l,r]]
            def value(t,eligibility_at):
                mask=rel<eligibility_at
                return signed @ abs(dates[:,mask]-t).mean(axis=1) if any(mask) else np.full(3,np.nan)
            results=np.array([value(t,v) for t,v in probes])
            point=value(a.interpolated,a.interpolated)
            for j,label in enumerate(labels):
                vec=results[:,j];finite=vec[np.isfinite(vec)]
                item=(min(finite),max(finite),len(finite)<len(vec)) if len(finite) else (np.nan,np.nan,True)
                bins[label].setdefault(a.stock,[]).append((point[j],item))
        for lab,groups in bins.items():
            stock=[];means=[]
            for parts in groups.values():
                pts=[q for q,_ in parts if np.isfinite(q)]
                if pts:means.append(np.mean(pts))
                stock.append(aggregate([item for _,item in parts]))
            low,hi,_=aggregate(stock)
            rows.append(dict(head=head,contrast=lab,stocks=len(means),point=np.mean(means),lower=low,upper=hi))
    new=pd.DataFrame(rows).sort_values(['head','contrast'])
    ref=pd.read_csv(O/'same_date_summary.csv').query("convention=='exact-hit'").set_index(['head','contrast'])
    for r in new.itertuples():
        np.testing.assert_allclose([r.point,r.lower,r.upper],ref.loc[(r.head,r.contrast),['point','lower','upper']].astype(float),atol=3e-6,rtol=0)
    save(new,'independent_shared_date_check.csv')

if __name__=='__main__':
    visits()
    clocks()
    time_ranges()
    print('Verified three verification histories, common initial dates, clock MAEs and nine shared-date contrasts.')

