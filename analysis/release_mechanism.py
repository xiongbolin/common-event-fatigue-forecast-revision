"""Independent admissible intervals and exact attribution of the full V--J comparison."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from factorial import I,O,save,KEY,EPS
from visual_bounds import parent

def loss(dates, events, early=1.,late=1.):
    return early*np.maximum(events-dates,0.)+late*np.maximum(dates-events,0.)

def interval(history, verified, budget, e=1., l=1.):
    """Direct finite-knot evaluation; charge at every candidate knot is recomputed from losses."""
    h=np.asarray(history,float); x=h[-1]; u=h[:-1];v=h[1:]
    meet=(e*np.minimum(u,v)+l*np.maximum(u,v))/(e+l)
    ys=np.unique(np.maximum(np.r_[verified,h,meet],verified))
    losses=loss(h[None,:],ys[:,None],e,l)
    increments=np.maximum(np.diff(losses,axis=1),0.)
    accrued=increments.sum(axis=1)
    assert accrued.max()<=budget+3.e-6
    remaining=budget-accrued
    radius=loss(x,ys,e,l)+remaining
    joint=np.array([max(ys-radius/e),min(ys+radius/l)])
    current=increments.max(axis=0,initial=0).sum()
    # Only V-certified histories need a V interval. A later J suffix may already exceed V.
    separate=None
    if current<=budget+3.e-6:
        credit=max(budget-current,0.)
        separate=np.array([x-credit/e,verified+(loss(x,verified,e,l)+credit)/l])
    return joint,separate

def shared_price(path,s,e=1.,l=1.):
    h=np.asarray(path,float);u=h[:-1];v=h[1:]
    y=np.unique(np.maximum(np.r_[s,h,(e*np.minimum(u,v)+l*np.maximum(u,v))/(e+l)],s))
    a=np.maximum(np.diff(loss(h[None,:],y[:,None],e,l),axis=1),0.)
    return a.sum(axis=1).max(),a.max(axis=0,initial=0).sum()

def weighted(frame, columns, fam):
    per=frame.groupby('unit')[columns].mean()
    if fam=='NASA 7079':per=per.groupby(per.index.map(parent)).mean()
    return per.mean()

def run():
    matched=pd.read_csv(O/'matched_V_prefix.csv.gz')
    keys=KEY+['head','fraction'];details=[];branches=[]
    # Work on each fixed-budget, fixed-candidate history. No outcome is used to price or release.
    for ids,h in matched.groupby(keys,sort=False):
        h=h.sort_values('k');rows=list(h.itertuples(index=False));later=np.zeros(len(rows))
        for j,rec in enumerate(rows):
            hist=json.loads(rec.history_V);x=hist[-1];m=rec.m;s=rec.s;B=rec.B
            J,V=interval(hist,s,B)
            assert V is not None and J[0]<=V[0]+EPS and V[1]<=J[1]+EPS
            jcost,vcost=shared_price(hist+[m],s)
            np.testing.assert_allclose([jcost,vcost],[rec.price_J,rec.price_V],rtol=0,atol=3.e-6)
            z=float(np.clip(m,*J));v=float(np.clip(m,*V))
            np.testing.assert_allclose([z,v],[rec.zJ_on_V,rec.zV],rtol=0,atol=3.e-6)
            sign=np.sign(m-x);off=int(sign>0);rv=abs(V[off]-x);rj=abs(J[off]-x)
            delta=(min(abs(m-x),rj)-min(abs(m-x),rv)) if sign else 0.
            moved=abs(z-v)>EPS
            assert abs(delta-abs(z-v))<3.e-6
            binding=abs(m-v)>EPS
            extends=(rj-rv)>EPS if sign else False
            assert moved==(binding and extends)
            if np.isfinite(rec.T):
                median=(z+v)/2
                local=np.sign(z-v)*np.clip(2*(rec.T-median),-abs(z-v),abs(z-v))
                assert abs(local-rec.single_gain)<3.e-6
            else:local=np.nan;median=(z+v)/2
            branches_a=[*hist,v];branches_b=[*hist,z]
            for kk in range(j+1,len(rows)) if moved else ():
                fut=rows[kk]
                for hh in [branches_a,branches_b]:
                    fitted,_=interval(hh,fut.s,B)
                    hh.append(float(np.clip(fut.m,*fitted)))
                extra=abs(branches_a[-1]-fut.T)-abs(branches_b[-1]-fut.T)
                later[kk]+=extra
                branches.append(dict(**dict(zip(keys,ids)),switch_k=rec.k,outcome_k=fut.k,eligible=bool(fut.eligible),date_V_then_J=branches_a[-1],date_J_then_J=branches_b[-1],gain=extra))
            details.append(dict(**dict(zip(keys,ids)),k=rec.k,eligible=bool(rec.eligible),s=s,B=B,m=m,x=x,zV=v,zJ=z,midpoint=median,T=rec.T,lo=rec.lo,hi=rec.hi,V_low=V[0],V_high=V[1],J_low=J[0],J_high=J[1],request=abs(m-x),V_radius=rv,J_radius=rj,strict_price=bool(vcost-jcost>EPS),V_blocks=binding,direction_expands=extends,changed=moved,J_only_full=binding and abs(m-z)<=EPS,move=abs(z-v),bracket=rec.direction,online=rec.online,local=local,local_benefit=max(0.,local) if np.isfinite(local) else np.nan,local_harm=min(0.,local) if np.isfinite(local) else np.nan,carried=later[j],full=rec.autonomous_gain))
            if np.isfinite(rec.T):assert abs(local+later[j]-rec.autonomous_gain)<4.e-6,(ids,j,local,later[j],rec.autonomous_gain)
    d=pd.DataFrame(details);save(d,'release_interval_checks.csv.gz');save(pd.DataFrame(branches),'release_suffix_pairs.csv.gz')
    fx=pd.read_csv(O/'factorial.csv').set_index(['family','head','fraction'])
    out=[]
    for ids,g in d[d.eligible].groupby(['family','head','fraction']):
        fam,head,b=ids;k=g[g.changed];v=weighted(g,['local_benefit','local_harm','local','carried','full'],fam)
        np.testing.assert_allclose(v.full,fx.loc[ids,'VJ'],atol=2.e-6)
        out.append(dict(family=fam,head=head,fraction=b,reports=len(g),strict=int(g.strict_price.sum()),V_blocks=int(g.V_blocks.sum()),expands=int(g.direction_expands.sum()),strict_no_move=int((g.strict_price & ~g.changed).sum()),changed_without_strict=int((~g.strict_price & g.changed).sum()),moved=len(k),full_only=int(k.J_only_full.sum()),partial=int((~k.J_only_full).sum()),nonworse=int((k.bracket=='nonworse').sum()),nonbetter=int((k.bracket=='nonbetter').sum()),unresolved=int((k.bracket=='unresolved').sum()),**v.to_dict()))
    t=pd.DataFrame(out);save(t,'release_channels.csv')
    prev=pd.read_csv(O/'two_estimands.csv').set_index('family')
    now=t.query("head=='full' and fraction==1").set_index('family').loc[prev.index]
    np.testing.assert_allclose(now[['local','carried']],prev[['VJ_immediate','VJ_downstream']],atol=2e-6)
    print('Independent intervals',len(d),'eligible',int(d.eligible.sum()),'settings',len(t),'strict-price exceptions with changed release',int((d.eligible & d.changed & ~d.strict_price).sum()))
if __name__=='__main__':run()

