"""Numerical functions from the frozen study used by the figure-only replay."""
import re
from collections import defaultdict
import numpy as np

def parent(u):
    p=u.split('-')[1] if u.startswith('CNL-') else u.split('-')[0]
    assert re.fullmatch('[1256][UPO]',p),u
    return p

def possible(lo,hi,origin,visits,first,second,window,left_open=True):
    if hi<lo:raise ValueError((lo,hi))
    def eligibility(t):
        mask=visits<t
        return mask if window=='all' else mask&(visits>=.8*t+.2*origin-1e-9)
    def value(t,mask):
        return (abs(first[mask]-t)-abs(second[mask]-t)).mean()
    cut=np.r_[lo,hi,visits,first,second]
    if window=='last fifth':cut=np.r_[cut,(visits-.2*origin)/.8]
    knots=np.unique(np.clip(cut,lo,hi));values=[];optional=False
    for left,right in zip(knots[:-1],knots[1:]):
        mask=eligibility(.5*(left+right))
        if mask.any():values.extend([value(left,mask),value(right,mask)])
        else:optional=True
    for t in knots:
        if left_open and lo<hi and t==lo:continue
        mask=eligibility(t)
        if mask.any():values.append(value(t,mask))
        else:optional=True
    return dict(lower=min(values) if values else np.nan,upper=max(values) if values else np.nan,optional=optional or not values)

def combine(items):
    fixed=[v for v in items if np.isfinite(v[0]) and not v[2]]
    optional=[v for v in items if np.isfinite(v[0]) and v[2]]
    n=len(fixed)
    if not (fixed or optional):return np.nan,np.nan,True
    def extreme(i,up):
        values=sorted((v[i] for v in optional),reverse=up)
        totals=sum(v[i] for v in fixed)+np.r_[0,np.cumsum(values)]
        denom=n+np.arange(len(values)+1)
        eligible=denom>0
        return float((np.max if up else np.min)(totals[eligible]/denom[eligible]))
    return extreme(0,False),extreme(1,True),not fixed

def curve(cases,window,by_group,scale,r):
    members=[];groups=defaultdict(list)
    for u,lo,hi,t0,origin,visit,a,b in cases:
        if scale=='cycles':
            l=max(lo,t0-r);h=min(hi,t0+r)
        else:
            l=t0-r*(t0-lo);h=t0+r*(hi-t0)
            if r>=1:l,h=lo,hi
        ans=possible(l,h,origin,visit,a,b,window,left_open=l==lo)
        v=ans['lower'],ans['upper'],ans['optional']
        if by_group:groups[parent(u)].append(v)
        else:members.append(v)
    return combine([combine(v) for v in groups.values()] if by_group else members)[:2]

