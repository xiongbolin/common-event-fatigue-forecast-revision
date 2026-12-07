"""Independent checks of the three penalties, inverse threshold and the sharp pricing criterion."""
import json
import numpy as np
import pandas as pd
from factorial import I,O,KEY,save
from ledger5 import WEIGHTS
from release_mechanism import interval,shared_price,loss

def inverse(path,s,B,e,l):
    p=np.asarray(path);u=p[:-1];v=p[1:]
    y=np.unique(np.maximum(np.r_[s,p,(e*np.minimum(u,v)+l*np.maximum(u,v))/(e+l)],s))
    h=np.maximum(np.diff(loss(p[None,:],y[:,None],e,l),axis=1),0.).sum(axis=1)
    if h[-1]>B+1.e-7:return np.inf
    bad=np.flatnonzero(h>B+1.e-7)
    if not len(bad):return float(s)
    k=bad[-1];return y[k]+(B-h[k])*(y[k+1]-y[k])/(h[k+1]-h[k])
def run():
    d=pd.read_csv(I/'inspection_ledger.csv.gz');rows=[];inverse_rows=[]
    for ids,g in d.groupby(KEY+['penalty']):
        g=g.sort_values('k');recs=list(g.itertuples(index=False));path=[recs[0].current];e,l=WEIGHTS[ids[-1]]
        for rec in recs[1:]:
            s,B,m=rec.s,rec.B,rec.proposal
            arr=path+[m];sc,sv=shared_price(arr,s,e,l);J,_=interval(path,s,B,e,l)
            z=float(np.clip(m,*J))
            assert abs(z-rec.current)<3.e-6
            p=np.array(arr);u=p[:-1];v=p[1:]
            c_at_s=np.maximum(loss(v,s,e,l)-loss(u,s,e,l),0)
            delays=np.maximum(s,u[(v>u+1e-7)&(c_at_s>1e-7)])
            advances=np.maximum(s,u[v<u-1e-7])
            incompatible=bool(len(advances) and len(delays) and max(advances)>min(delays)+1.e-7)
            assert incompatible==(sv>sc+1e-6)
            before=inverse(arr,float(rec.previous_s),B,e,l)
            assert (np.isinf(before) and np.isinf(rec.earliest_before)) or abs(before-rec.earliest_before)<5e-5,(ids,rec.k,before,rec.earliest_before)
            deferred=inverse(arr,s,B,e,l)
            needed=inverse(path+[z,m],s,B,e,l)
            clips=abs(z-m)>1.e-6
            if clips:
                assert (np.isinf(needed) and np.isinf(rec.held_earliest)) or abs(needed-rec.held_earliest)<3e-5,(ids,rec.k,needed,rec.held_earliest)
                assert np.isfinite(deferred)==np.isfinite(needed)
                assert needed+3e-5>=deferred
                inverse_rows.append(dict(**dict(zip(KEY+['penalty'],ids)),k=rec.k,s=s,B=B,proposal=m,provisional=z,defer_until=deferred,after_issue=needed,delay=needed-deferred if np.isfinite(needed) else np.nan,next_s=rec.next_s,earlier_next=bool(np.isfinite(rec.next_s) and deferred<=rec.next_s+1e-6 and needed>rec.next_s+1e-6)))
            rows.append(dict(penalty=ids[-1],clipped=clips,finite_inverse=clips and np.isfinite(needed),strict_discount=incompatible,release_residual=abs(z-rec.current)))
            path.append(z)
    save(pd.DataFrame(inverse_rows),'inverse_prefix_comparison.csv.gz')
    q=pd.DataFrame(rows);t=q.groupby('penalty').agg(prefixes=('clipped','size'),clipped=('clipped','sum'),finite_inverse=('finite_inverse','sum'),strict_discount=('strict_discount','sum'),max_release_difference=('release_residual','max')).reset_index()
    save(t,'penalty_oracle.csv');assert len(q)==3318;print(t.to_string(index=False))
if __name__=='__main__':run()

