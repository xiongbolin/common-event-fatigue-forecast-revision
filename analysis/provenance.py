"""Match the steel source sheets and replay actual cycle-only appointments on available acquisitions."""
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from factorial import I,O,W,RULE,EPS,save
from ledger5 import issue,cost_parts
from visual_bounds import parent
def source_series():
    curves={};mapping=[]
    with ZipFile(I/'steel_source.zip') as arc:
        for supplement in ['S1','S5']:
            name=next(n for n in arc.namelist() if '_'+supplement+'_' in n)
            wb=load_workbook(BytesIO(arc.read(name)),read_only=True,data_only=True)
            design={str(x[0]):x for x in list(wb['Study_design'].values)[3:] if x and str(x[0]).startswith('MB_')} if supplement=='S1' else {}
            sheets=list(design) if supplement=='S1' else [p+str(i) for p in ['GMAW','FCAW'] for i in [1,2,3]]
            for sh in sheets:
                data=[];fields=None
                for line,row in enumerate(wb[sh].values,1):
                    if supplement=='S1':
                        if line<4:continue
                        ns,aa=0,2
                    else:
                        if 'Cycles N' in row and 'Crack length a (mm)' in row:
                            fields=row.index('Cycles N'),row.index('Crack length a (mm)');continue
                        if not fields:continue
                        ns,aa=fields
                    if len(row)<=max(ns,aa):continue
                    n,a=row[ns],row[aa]
                    if isinstance(n,(int,float)) and isinstance(a,(int,float)) and np.isfinite(n+a) and n>=0 and a>0:data.append((n,a,line))
                g=pd.DataFrame(data,columns=['N','a','row']).sort_values('N',kind='stable')
                pre=sh in ['MB_01','MB_02','MB_03'];nominal=design[sh][6] if supplement=='S1' else np.nan
                if pre:g=g.iloc[np.flatnonzero(g.a.to_numpy()>=nominal)[0]:]
                g=g.drop_duplicates('N',keep='last')
                origin=g.iloc[0];fam='A572' if supplement=='S1' else 'Welded A572';threshold=origin.a+6
                curves[(fam,sh)]=(g.N.to_numpy(float),g.a.to_numpy(float),threshold)
                mapping.append(dict(family=fam,archive=name,sheet=sh,original_id=sh,study_id=sh,first_included_excel_row=int(origin['row']),N0=origin.N,a0_mm=origin.a,target_mm=threshold,source_nominal_post_mm=nominal,raw_includes_precrack='yes' if pre else ('no, separately precracked' if supplement=='S1' else 'unspecified in S5 raw sheet'),working_origin='first observation at or above nominal post-precrack reference' if pre else 'first valid retained observation',representative_column='absolute crack length a (mm)'))
            wb.close()
    d=pd.DataFrame(mapping)
    frozen=pd.read_csv(I/'frozen_equal.csv.gz')
    ex=frozen[(frozen.k==1)&frozen.family.isin(['A572','Welded A572'])][['family','unit','origin','lo','hi']].rename(columns={'unit':'study_id'})
    d=d.merge(ex,on=['family','study_id'],validate='one_to_one')
    np.testing.assert_allclose(d.N0,d.origin);assert len(d)==14
    for row in d.itertuples():
        n,a,A=curves[(row.family,row.study_id)];j=np.flatnonzero(a>=A-1e-9)[0]
        lo=n[j] if abs(a[j]-A)<1e-9 else n[j-1]
        assert abs(lo-row.lo)<1e-6 and abs(n[j]-row.hi)<1e-6
    save(d,'steel_target_crosswalk.csv')
    for line in (I/'7079_acquisitions.txt').read_text('utf8').splitlines():
        if not line.strip() or line.startswith('#'):continue
        _,_,unit,raw=line.split('|');nv=np.array([[float(u) for u in x.split(':')] for x in raw.split()])
        curves['NASA 7079',unit]=(nv[:,0]*1000,nv[:,1],nv[0,1]+.25)
    face=pd.read_csv(I/'raw_four_faces.csv')
    for u,g in face[face.complete].groupby('unit'):
        g=g.drop_duplicates('cycles',keep='last').sort_values('cycles');a=g.mean_extension.to_numpy()
        curves['Langley +6 mm',u]=(g.cycles.to_numpy(),a,a[0]+6)
    return curves
def scheduled(curves):
    lookup=pd.read_csv(I/'frozen_equal.csv.gz').query("k==1 and family in ['A572','NASA 7079','Langley +6 mm']").set_index(['family','unit']);records=[];coverage=[]
    for (fam,unit),(n,a,A) in curves.items():
        if fam not in ['NASA 7079','A572','Langley +6 mm']:continue
        assert np.all(np.diff(n)>0)
        start=0;idx=1;B=n[1]-n[0];init=None;pp=[];ss=[];due=n[1];seen=[];planned=[]
        while idx<len(n) and len(pp)<6:
            now=n[idx];obs=a[idx];seen.append(idx);planned.append(due)
            if obs>=A-1e-9:break
            if obs>a[start]+1e-9:
                init=now+(A-obs)*(now-n[start])/(obs-a[start])
            if init is not None:
                pp.append(init);ss.append(now)
            due=now+(now-n[start]);start=idx;idx=int(np.searchsorted(n,due-1e-8))
            assert idx>start
        row=lookup.loc[(fam,unit)] if (fam,unit) in lookup.index else None
        T=float(row['T']) if row is not None else np.nan
        # Archive first-crossing score independent of all appointment decisions, including cases absent from the state-triggered ledger.
        crossed=np.flatnonzero(a>=A-1e-9)
        if len(crossed):
            k=crossed[0];calc=n[k] if abs(a[k]-A)<1e-9 else n[k-1]+(A-a[k-1])*(n[k]-n[k-1])/(a[k]-a[k-1])
            if np.isfinite(T):np.testing.assert_allclose(calc,T,atol=.001)
            T=calc
        coverage.append(dict(family=fam,unit=unit,first_gap=B,sampled_indices=str([0]+seen),appointments=str(planned),initializable=int(bool(pp)),scored_revisits=sum(s<T for s in ss[1:]),observed_crossing=np.isfinite(T)))
        if len(pp)<2:continue
        policies={a:issue(pp,ss,B,W,rule)[0] for a,rule in RULE.items()}
        for j in range(1,len(pp)):
            rec=dict(family=fam,unit=unit,k=j+1,s=ss[j],B=B,proposal=pp[j],T=T,eligible=ss[j]<T)
            for key,path in policies.items():
                rec[key]=path[j];rec[key+'_error']=abs(path[j]-T);assert cost_parts(path[:j+1],ss[:j+1],W)[0]<=B+1e-6
            records.append(rec)
    d=pd.DataFrame(records);save(d,'clock_schedule_paths.csv.gz');c=pd.DataFrame(coverage);save(c,'clock_schedule_coverage.csv')
    rows=[]
    for f,g in d[d.eligible].groupby('family'):
        sub=g.groupby('unit')[['S_error','V_error','J_error']].mean()
        weighted=sub.groupby(sub.index.map(parent)).mean() if f=='NASA 7079' else sub
        rows.append(dict(family=f,available=c[c.family==f].unit.nunique(),units=len(sub),reports=len(g),weight_units=len(weighted),**weighted.mean().to_dict()))
    save(pd.DataFrame(rows),'clock_schedule_summary.csv')
def smoothing():
    x=pd.read_csv(I/'frozen_equal.csv.gz')
    rows=[]
    for ids,g in x.groupby(['family','unit','series']):
        if len(g)<2:continue
        g=g.sort_values('k');p=g.proposal.to_numpy();s=g.s.to_numpy();B=g.B.iloc[0];truth=g['T'].iloc[0]
        for w in [0.,.25,.5,.75,1.]:
            trend=[p[0]]
            for v in p[1:]:trend.append(w*trend[-1]+(1-w)*v)
            for protected,seq in [('raw',trend),('J',issue(trend,s,B,W,'common')[0])]:
                z=np.array(seq);cost=max(cost_parts(z[:j+1],s[:j+1],W)[0] for j in range(len(s)))/B
                keep=g.eligible.to_numpy();err=np.mean(abs(z[keep]-truth)) if keep.any() else np.nan
                rows.append(dict(family=ids[0],unit=ids[1],series=ids[2],w=w,projection=protected,mae=err,reports=keep.sum(),max_joint_over_B=cost))
    t=pd.DataFrame(rows);save(t,'smoothing_audit.csv.gz')
if __name__=='__main__':
    scheduled(source_series());smoothing()

