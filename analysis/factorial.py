"""Rebuild the three frozen candidate streams, certify all paths and score the full allowance grid."""
from pathlib import Path
from collections import defaultdict
import json
import numpy as np
import pandas as pd
from ledger5 import issue,cost_parts,raw_project,charges
from visual_bounds import possible,combine,parent

ROOT=Path(__file__).resolve().parents[1]
I,O=ROOT/'inputs',ROOT/'results'
KEY=['family','unit','series']; W=(1.,1.); EPS=1e-6
RULE={'S':'separate','V':'refreshed','J':'common'}
def save(frame,name):
    frame.to_csv(O/name,index=False,float_format='%.16g',compression={'method':'gzip','mtime':0} if name.endswith('.gz') else None)

def streams():
    ft=pd.concat([pd.read_csv(I/f'features_{s}.csv') for s in ['base','7079','weld','langley']],ignore_index=True).sort_values(KEY+['k'])
    for i,head in [(0,'residual'),(2,'full')]:
        middle=.5*(ft[f'pseudo{i}']+ft.pseudo_fleet)
        bias=(ft.known_log_dt-middle).groupby([ft[k] for k in KEY],sort=False).transform(lambda g:g.ewm(alpha=.5,adjust=False).mean()).fillna(0)
        ft[head]=ft.s+np.exp(.5*(ft[f'local{i}']+ft.fleet)+.5*bias.clip(-np.log(4),np.log(4)))
    ft['blend']=ft.s+np.exp(.5*(ft.local0+ft.fleet))
    orig=pd.read_csv(I/'frozen_equal.csv.gz');m=orig.merge(ft[KEY+['k','full','residual','blend']],on=KEY+['k'],validate='one_to_one')
    assert len(m)==len(orig)==len(ft)
    np.testing.assert_allclose(m.full,m.proposal,rtol=3e-12,atol=1e-6)
    m['full']=m.proposal
    return m

def single(prefix,vis,target,B):
    """Prices and dates for V and J on the V history certified at earlier visits."""
    path=np.asarray(prefix)
    jj,vv=cost_parts([*path,target],vis,W)[:2];s=vis[-1]
    used=charges(path[:-1],path[1:],s,W).sum()
    from ledger5 import unary
    v=unary(path[-1],target,s,max(B-used,0),W)
    j=raw_project(path,target,s,B,W)
    return vv,jj,v,j

def direction(v,j,lo,hi,s):
    if abs(v-j)<=EPS:return 'equal',0.,0.,'equal'
    def adv(t):return abs(v-t)-abs(j-t)
    lo_gain,hi_gain=sorted([adv(lo),adv(hi)]) if np.isfinite(lo+hi) else (np.nan,np.nan)
    sign='unknown' if not np.isfinite(lo_gain) else ('nonworse' if lo_gain>=-EPS else ('nonbetter' if hi_gain<=EPS else 'unresolved'))
    aa,bb=sorted([adv(s),j-v])
    online='nonworse' if aa>=-EPS else ('nonbetter' if bb<=EPS else 'unresolved')
    return sign,lo_gain,hi_gain,online

def run():
    O.mkdir(exist_ok=True)
    frame=streams();save(frame[KEY+['k','s','full','residual','blend']],'reconstructed_proposals.csv.gz')
    event_rows=[];bound_rows=[];issued=[]
    family_multi=frame.groupby(KEY[:2]).series.nunique().groupby(level=0).max()
    for ids,g in frame.groupby(KEY):
        g=g.sort_values('k');fam,unit,series=ids;s=g.s.to_numpy(float);release=g.release.to_numpy(float)
        T,lo,hi,origin,B0=g.iloc[0][['T','lo','hi','origin','B']].to_numpy(float)
        assert all(g['B']==B0) and B0>0
        for head in ['full','residual','blend']:
            m=g[head].to_numpy(float,copy=True);m[0]=g.full.iloc[0]
            for fraction in [.25,.5,1.,2.]:
                B=B0*fraction
                paths={a:issue(m,s,B,W,a_name)[0] for a,a_name in RULE.items()}
                if head=='full' and fraction==1:
                    for a,z in paths.items():np.testing.assert_allclose(z,g[RULE[a]],rtol=0,atol=EPS)
                harm={a:0. for a in RULE}
                for j in range(1,len(g)):
                    cert={a:cost_parts(z[:j+1],s[:j+1],W)[0] for a,z in paths.items()}
                    assert max(cert.values())<=B+2e-6
                    if np.isfinite(T) and release[j]<T:
                        for a,z in paths.items():harm[a]+=max(0.,abs(z[j]-T)-abs(z[j-1]-T))
                        assert max(harm.values())<=B+2e-6
                    vv,jj,v,z=single(paths['V'][:j],s[:j+1],m[j],B)
                    assert jj<=vv+EPS and abs(v-paths['V'][j])<EPS
                    sign,low,high,online=direction(v,z,lo,hi,s[j]);k=int(g.k.iloc[j])
                    rec=dict(family=fam,unit=unit,series=series,stock=parent(unit) if fam=='NASA 7079' else g.group.iloc[0],head=head,fraction=fraction,k=k,s=s[j],release=release[j],origin=origin,B=B,m=m[j],T=T,lo=lo,hi=hi,eligible=bool(g.eligible.iloc[j]),late=bool(g.late.iloc[j]))
                    rec.update(history_V=json.dumps(paths['V'][:j].tolist()),price_V=vv,price_J=jj,zV=v,zJ_on_V=z,strict=vv>jj+EPS,only_J_full=vv>B+EPS and jj<=B+EPS,move=abs(z-v),changed=abs(z-v)>EPS,direction=sign,online=online,lower=low,upper=high,single_gain=(abs(v-T)-abs(z-T)),autonomous_gain=abs(paths['V'][j]-T)-abs(paths['J'][j]-T))
                    event_rows.append(rec)
                    for a,path in paths.items():
                        issued.append(dict(family=fam,unit=unit,series=series,head=head,fraction=fraction,k=k,policy=a,date=path[j],eligible=bool(g.eligible.iloc[j]),MAE=abs(T-path[j]),certificate_over_B=cert[a]/B,real_harm_over_B=harm[a]/B if np.isfinite(T) and release[j]<T else np.nan))
                if len(g)<2 or not np.isfinite(lo+hi) or family_multi[fam]!=1:continue
                for a in ['S','V']:
                    ans=possible(lo,hi,origin,release[1:],paths[a][1:],paths['J'][1:],'all')
                    bound_rows.append(dict(family=fam,unit=unit,head=head,fraction=fraction,comparison=a+'-J',**ans))
    logs=pd.DataFrame(event_rows);z=pd.DataFrame(issued);bounds=pd.DataFrame(bound_rows)
    save(logs,'matched_V_prefix.csv.gz');save(z,'policy_paths.csv.gz');save(bounds,'unit_timing_ranges.csv.gz')
    units=z[z.eligible].groupby(['family','head','fraction','unit','policy']).MAE.mean().unstack().reset_index()
    save(units,'unit_mae.csv.gz');stats=[]
    for keys,h in logs.groupby(['family','head','fraction']):
        fam,head,fraction=keys;h=h[h.eligible]
        if h.empty:continue
        u=units[(units.family==fam)&(units['head']==head)&(units.fraction==fraction)].set_index('unit')
        scores=u[['S','V','J']]
        if fam=='NASA 7079':scores=scores.groupby(scores.index.map(parent)).mean()
        mae=scores.mean();c=h[h.changed];d=c.direction.value_counts();on=c.online.value_counts()
        q=z[(z.family==fam)&(z['head']==head)&(z.fraction==fraction)]
        row=dict(family=fam,head=head,fraction=fraction,n=len(u),groups=len(scores),reports=len(h),price_strict=int(h.strict.sum()),only_J_full=int(h.only_J_full.sum()),changed=len(c),
            nonworse=d.get('nonworse',0),nonbetter=d.get('nonbetter',0),unresolved=d.get('unresolved',0),online_nonworse=on.get('nonworse',0),online_nonbetter=on.get('nonbetter',0),
            median_abs_move=c.move.median(),median_gain_when_changed=c.single_gain.median(),maximum_gain=c.single_gain.max(),maximum_loss=c.single_gain.min(),**mae.to_dict(),VJ=mae.V-mae.J,SJ=mae.S-mae.J)
        row.update({f'max_{a}_real':q[q.policy==a].real_harm_over_B.max() for a in RULE})
        row['max_cert']=q.certificate_over_B.max()
        for a in ['S','V']:
            b=bounds[(bounds.family==fam)&(bounds['head']==head)&(bounds.fraction==fraction)&(bounds.comparison==a+'-J')]
            vals=list(b[['lower','upper','optional']].itertuples(index=False,name=None))
            if fam=='NASA 7079':vals=[combine(list(v[['lower','upper','optional']].itertuples(index=False,name=None))) for _,v in b.groupby(b.unit.map(parent))]
            l,r,_=combine(vals);row[a+'J_low']=l;row[a+'J_high']=r
        stats.append(row)
    out=pd.DataFrame(stats);save(out,'factorial.csv')
    assert len(out)==19*3*4 and max(out.max_cert)<=1.0000001
    print('crossed',len(out),'settings at 3 policies,',len(z),'emitted revisit rows,',len(logs),'matched prefix comparisons.')
if __name__=='__main__':run()

