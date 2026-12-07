"""Replay the primary and steel/Langley candidate streams from acquisitions, donors and a frozen checkpoint."""
from pathlib import Path
import hashlib,json,math
import numpy as np
import pandas as pd
import torch
from factorial import I,O,save
from provenance import source_series
from transit_clock import coordinates,extrapolations
from fleet_checkpoint import ContextNet,encode,distribution,TREF

def visits(t,a,A):
    target=A-a[0];state=a-a[0];running=np.maximum.accumulate(state)
    picked=[]
    for f in [0,1/6,2/6,3/6,4/6,5/6,11/12]:
        j=int(np.searchsorted(running,target*f-1.e-10))
        if j==len(t) or running[j]>=target-1.e-9:continue
        if not picked or (j>picked[-1] and state[j]>state[picked[-1]]+1.e-7):
            picked.append(j)
    return picked

def library():
    d=pd.read_csv(I/'checkpoint/Virkler_development.csv.gz')
    ids=sorted(d.unit.unique(),key=lambda u:hashlib.sha256(('R3:'+u).encode()).hexdigest())[:24]
    curves=[]
    for u in ids:
        g=d[d.unit==u].sort_values('cycle')
        curves.append((u,g.a.to_numpy(),g.cycle.to_numpy()))
    return curves

def at(a,n,lengths):
    i=np.searchsorted(np.maximum.accumulate(a),lengths-1.e-10)
    if np.any(i==len(a)):return None
    left=np.maximum(i-1,0)
    exact=(i==0)|(np.abs(a[i]-lengths)<1.e-8)
    out=n[i].astype(float).copy()
    q=~exact
    out[q]=n[left[q]]+(lengths[q]-a[left[q]])*(n[i[q]]-n[left[q]])/(a[i[q]]-a[left[q]])
    return out

def token(a,n,A,remaining=None):
    elapsed=n[-1]-n[0];frac=(a-a[0])/(A-a[0]);three=len(a)==3
    return [math.log1p(max(0,a[0])/(A-a[0])),frac[1] if three else -1,frac[-1],(n[1]-n[0])/elapsed if three else -1,math.log(elapsed/TREF),math.log(remaining/TREF) if remaining is not None else 0.,1.,float(remaining is None)]

def context(a,n,A,donors):
    ix=[0,len(n)-1] if len(n)==2 else [0,len(n)-2,len(n)-1]
    a=a[ix];n=n[ix];scores=[];aligned=[]
    lengths=9+26*(a/A)
    for u,crack,cycles in donors:
        times=at(crack,cycles,np.r_[lengths,35.])
        if times is None or np.any(np.diff(times)<=1.e-7):continue
        z=token(lengths,times[:-1],35.,times[-1]-times[-2])
        aligned.append(z);scores.append(z[5]-z[4])
    order=np.argsort(scores,kind='stable');num=min(4,len(order))
    # The fitting pool is one archive and one curve per physical donor.
    if len(order)>4:
        cum=np.cumsum(np.full(len(order),1/len(order)))
        order=order[np.searchsorted(cum,(np.arange(4)+.5)/4)]
    result=np.zeros((5,8),np.float32);result[0]=token(a,n,A)
    if num:result[1:num+1]=np.asarray(aligned)[order]
    assert result[0,5]==0
    return result,num

def run():
    torch.set_num_threads(2)
    curves=source_series()
    for (fam,u),(t,a,A) in list(curves.items()):
        if fam=='Langley +6 mm':curves['Langley +12 mm',u]=(t,a,a[0]+12.)
    donors=library();d=[];tokens=[];counts=[];keys=[]
    for (family,unit),(t,a,A) in curves.items():
        ids=visits(t,a,A);aa=(a[ids]-a[0])/(A-a[0]);tt=t[ids]
        for j in range(1,len(ids)):
            assert visits(t[:ids[j]+1],a[:ids[j]+1],A)==ids[:j+1]
            views=[(aa[:j+1],tt[:j+1],1.)]
            if j>=2:views.append((aa[:j],tt[:j],aa[j]))
            raw=[]
            for ak,tk,ak_end in views:
                z,count=context(ak,tk,ak_end,donors);tokens.append(z);counts.append(count)
                raw.append((len(tokens)-1,extrapolations(coordinates(ak,tk,ak_end))))
            d.append(dict(family=family,unit=unit,k=j,s=tt[j],advance=aa[j],known_log_dt=math.log(tt[j]-tt[j-1]) if j>=2 else np.nan))
            keys.append(raw)
    ck=torch.load(I/'checkpoint/quot_tail_61.pt',map_location='cpu',weights_only=True)
    net=ContextNet();net.load_state_dict(ck['state']);net.eval()
    x,v,_,scale=encode(np.stack(tokens),np.array(counts),'quot_tail')
    preds=[]
    with torch.inference_mode():
        for i in range(0,len(x),256):
            pars=net(torch.from_numpy(x[i:i+256]),torch.from_numpy(v[i:i+256]))
            preds.append(distribution(pars).numpy())
    q=TREF*np.exp(np.clip(np.concatenate(preds)+scale[:,None],-22,22))
    for row,views in zip(d,keys):
        i,local=views[0];row.update(fleet=math.log(q[i,9]),local0=local[0],local2=local[2],pseudo0=np.nan,pseudo2=np.nan,pseudo_fleet=np.nan)
        if len(views)==2:
            k,earlier=views[1];row.update(pseudo_fleet=math.log(q[k,9]),pseudo0=earlier[0],pseudo2=earlier[2])
    df=pd.DataFrame(d).sort_values(['family','unit','k']);gb=['family','unit']
    for col,new in [(0,'residual'),(2,'full')]:
        transit=df.known_log_dt-.5*(df['pseudo'+str(col)]+df.pseudo_fleet)
        bias=transit.groupby([df[n] for n in gb]).transform(lambda g:g.ewm(alpha=.5,adjust=False).mean()).fillna(0)
        df[new]=df.s+np.exp(.5*(df['local'+str(col)]+df.fleet)+.5*np.clip(bias,-np.log(4),np.log(4)))
    df['blend']=df.s+np.exp(.5*(df.local0+df.fleet))
    archive=pd.read_csv(O/'reconstructed_proposals.csv.gz')
    truth=archive[archive.family.isin(df.family.unique())]
    hist=truth.merge(df,on=['family','unit','k'],suffixes=('_archive',''),validate='one_to_one',how='outer',indicator=True)
    assert hist._merge.eq('both').all(),hist._merge.value_counts()
    out=[]
    for fam,g in hist.groupby('family'):
        row=dict(family=fam,series=g.unit.nunique(),feature_rows=len(g),checkpoint_step=ck['step'],selected_donors=len(donors))
        for col in ['full','residual','blend']:
            err=np.abs(g[col]-g[col+'_archive']);row['max_abs_'+col]=err.max();row['max_relative_'+col]=(err/g[col+'_archive']).max()
        np.testing.assert_allclose(g.s,g.s_archive,rtol=0,atol=1e-7)
        out.append(row)
    check=pd.DataFrame(out);save(check,'checkpoint_replay.csv')
    assert check.filter(like='max_relative_').to_numpy().max()<2e-5,check.to_string(index=False)
    print(check.round(6).to_string(index=False));print('Target prefixes reproduced:',len(hist))
if __name__=='__main__':run()

