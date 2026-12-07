"""Independently compute adjacent-policy and ordered switch estimands, with traceable prefixes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from factorial import I,O,EPS,KEY,W,RULE,save
from ledger5 import issue,raw_project,unary,charges,cost_parts
from visual_bounds import parent

def decision_paths(m,s,B):
    policies={k:issue(m,s,B,W,v)[0] for k,v in RULE.items()}
    switches=[]
    for base in ['S','V']:
        old=policies[base]
        for j in range(1,len(m)):
            hist=old[:j].tolist()
            js=raw_project(hist,m[j],s[j],B,W)
            vbudget=B-charges(np.asarray(hist[:-1]),np.asarray(hist[1:]),s[j],W).sum()
            vs=unary(hist[-1],m[j],s[j],max(0,vbudget),W)
            choices={'start':old[j],'V':vs,'J':js}
            for label,date in choices.items():
                traj=[*hist,date]
                for r in range(j+1,len(m)):
                    traj.append(raw_project(traj,m[r],s[r],B,W))
                choices[label]=np.array(traj)
            switches.append((base,j,hist,choices))
    return policies,switches

def evaluate(m,s,B,T):
    p,sw=decision_paths(m,s,B)
    err={a:np.abs(v-T) for a,v in p.items()}
    rows=[]
    for base,j,h,q in sw:
        prices=cost_parts(h+[m[j]],s[:j+1],W)[:3]
        for k in range(j,len(m)):
            z=[q[x][k] for x in ['start','V','J']]
            e_f,e_v,e_j=np.abs(np.array(z)-T)
            rows.append(dict(base=base,decision=j+1,k=k+1,history=json.dumps(h),m=m[j],s=s[j],B=B,price_S=prices[2],price_V=prices[1],price_J=prices[0],
                             using_base=z[0],using_V=z[1],using_J=z[2],refresh=e_f-e_v,joint=e_v-e_j,direct=(k==j)))
    tab=pd.DataFrame(rows)
    if len(tab) and np.isfinite(T):
        for a in ['S','V']:
            g=tab[tab.base==a].groupby('k')[['refresh','joint']].sum().sum(axis=1)
            np.testing.assert_allclose(g,err[a][1:]-err['J'][1:],atol=2e-6,rtol=0)
    return p,tab

def weighted(s,fam):
    unit=s.groupby('unit').mean(numeric_only=True)
    return (unit.groupby(unit.index.map(parent)).mean() if fam=='NASA 7079' else unit).mean()
def run():
    m=np.array([24.,9.,39.,26.,35.]);s=np.array([0.,4.,11.,13.,17.]);p,tab=evaluate(m,s,18,45)
    simple=[abs(x[1:]-45).mean() for x in p.values()]
    branch=tab[tab.base=='S'][['refresh','joint']].sum().values/4
    np.testing.assert_allclose([*simple,*branch],[30.25,28.75,20.25,.75,9.25])
    save(pd.DataFrame({'visit':range(5),'verification':s,'proposal':m,**p}),'constructed_case.csv')
    save(tab,'constructed_switches.csv')
    frozen=pd.read_csv(I/'frozen_equal.csv.gz');traces=[]
    for ids,h in frozen.groupby(KEY):
        if len(h)<2:continue
        h=h.sort_values('k');p,tab=evaluate(h.proposal.to_numpy(),h.s.to_numpy(),h.B.iloc[0],h['T'].iloc[0])
        for a,z in p.items():np.testing.assert_allclose(z,h[RULE[a]],rtol=0,atol=EPS)
        for v,k in zip(ids,KEY):tab[k]=v
        for k in ['eligible','T','lo','hi','release','group']:tab[k]=tab.k.map(h.set_index('k')[k])
        traces.append(tab)
    paths=pd.concat(traces,ignore_index=True)
    save(paths,'ordered_switch_log.csv.gz')
    reference=pd.read_csv(I/'switched_paths.csv.gz')
    ours=paths[paths.base=='S'].merge(reference,on=KEY+['decision','k'],validate='one_to_one',suffixes=('','_frozen'))
    for col in ['joint','refresh']:
        np.testing.assert_allclose(ours[col],ours[col+'_frozen'],atol=2e-6)
    outputs=[];physical=[]
    for (fam,base),h in paths[paths.eligible].groupby(['family','base']):
        summed=h.assign(joint_now=h.joint*h.direct,joint_later=h.joint*(~h.direct),refresh_now=h.refresh*h.direct,refresh_later=h.refresh*(~h.direct))
        cols=['refresh','joint','joint_now','joint_later','refresh_now','refresh_later']
        a=summed.groupby(['unit','series','k'])[cols].sum().reset_index()
        physical.append(a.groupby('unit')[cols].mean().reset_index().assign(family=fam,base=base))
        v=weighted(a.drop(columns='k'),fam)
        outputs.append(dict(family=fam,base=base,**v[cols].to_dict()))
    fx=pd.read_csv(O/'factorial.csv').query("head=='full' and fraction==1").set_index('family')
    t=pd.DataFrame(outputs);ordered=t[t.base=='S'].set_index('family');direct=t[t.base=='V'].set_index('family')
    both=fx[['S','V','J','n','reports']].copy()
    both['full_refresh']=both.S-both.V;both['full_joint']=both.V-both.J
    both['switch_refresh']=ordered.refresh;both['switch_joint']=ordered.joint
    both['difference_refresh']=both.full_refresh-both.switch_refresh;both['difference_joint']=both.full_joint-both.switch_joint
    both['VJ_immediate']=direct.joint_now;both['VJ_downstream']=direct.joint_later
    np.testing.assert_allclose(both.full_joint,both.VJ_immediate+both.VJ_downstream,atol=2e-6)
    np.testing.assert_allclose(both.full_refresh+both.full_joint,both.switch_refresh+both.switch_joint,atol=2e-6)
    save(both.reset_index(),'two_estimands.csv');save(pd.concat(physical),'switch_specimens.csv')
    log=pd.read_csv(O/'matched_V_prefix.csv.gz').query("head=='full' and fraction==1 and eligible and changed")
    magnitude=log.groupby(['family','direction']).single_gain.agg(['size','median','mean','min','max','sum']).reset_index()
    save(magnitude,'magnitude_by_direction.csv')
    fam='Virkler';v=paths[(paths.family==fam)&(paths.base=='V')&paths.eligible]
    cand=v.groupby(['unit','series','decision']).apply(lambda g:pd.Series(dict(now=g[g.direct].joint.sum(),later=g[~g.direct].joint.sum())),include_groups=False).reset_index()
    reversal=cand[(cand.now>EPS)&(cand.now+cand.later< -EPS)].sort_values(['unit','series','decision'])
    if len(reversal):picked=reversal.iloc[0]
    else:picked=cand.sort_values('later').iloc[0]
    ex=v[(v.unit==picked.unit)&(v.series==picked.series)&(v.decision==picked.decision)]
    save(ex,'failure_path.csv')
    delayed=pd.read_csv(I/'inspection_ledger.csv.gz').query("penalty=='equal' and k>1")
    clip=delayed[delayed.category.isin(['no later reading suffices','later reading could release'])].copy()
    future=pd.read_csv(I/'recorded_future_checks.csv.gz');nextp=future[future.check_k==future.k+1]
    look=delayed[KEY+['k','release']].rename(columns={'k':'check_k','release':'next_delivery'})
    nextp=nextp.merge(look,on=KEY+['check_k'],validate='one_to_one')
    clip=clip.merge(nextp[KEY+['k','next_delivery']],on=KEY+['k'],how='left',validate='one_to_one')
    finite=np.isfinite(clip.held_earliest);following=clip.next_s.notna();passed=following & clip.next_admits.eq(True)
    # group keys for repeated thresholds in the same original archive
    def uid(row):
        family='Langley' if row.family.startswith('Langley') else ('Block DCB' if row.family=='Block starts' else row.family)
        return family+'|'+str(row.unit)
    clip['piece']=clip.apply(uid,axis=1)
    masks={'clipped':np.ones(len(clip),bool),'finite':finite,'with_next':following,'finite_with_next':finite&following,'finite_without_next':finite&~following,'no_finite_with_next':~finite&following,'next_admitted':passed,'admitted_ahead':passed&(clip.next_delivery<clip.proposal),'admitted_expired':passed&(clip.next_delivery>=clip.proposal)}
    flow=[]
    for label,mask in masks.items():
        h=clip[mask];f=h[np.isfinite(h.held_earliest)&h.next_s.notna()]
        flow.append(dict(stage=label,candidates=len(h),archive_unit_keys=h[KEY[:2]].drop_duplicates().shape[0],piece_keys=h.piece.nunique(),series_keys=h[KEY].drop_duplicates().shape[0],median_req_wait=(f.held_earliest-f.s).median(),median_obs_wait=(f.next_s-f.s).median(),median_slack=(f.next_s-f.held_earliest).median()))
    flow=pd.DataFrame(flow);assert list(flow.candidates.iloc[[0,1,2,3,6,7]])==[500,215,368,189,56,37]
    save(flow,'inverse_flow.csv');save(clip,'inverse_candidates.csv.gz')
    sign={'stock_separate':binomtest(8,9).pvalue,'stock_fifths_holm':2*binomtest(11,11).pvalue,'specimen_separate':binomtest(9,11).pvalue}
    (O/'method_checks.json').write_text(json.dumps(dict(counterexample_MAE=simple,counterexample_switch=branch.tolist(),largest_component_discrepancy=float(both.difference_joint.abs().max()),sign=sign),indent=2),'utf8')
    print(both[['full_joint','switch_joint','difference_joint']].round(4).to_string())
if __name__=='__main__':run()

