"""Exact budgets for identical forecast paths, including different penalties for early and late dates."""
import numpy as np

WEIGHTS={'equal':(1.,1.),'late twice':(2/3,4/3),'early twice':(4/3,2/3)}
POLICIES=('common','refreshed','separate','fifths')
def loss(x,t,weights):
    e,l=weights
    v=np.asarray(x,dtype=float)-t
    return l*np.maximum(0,v)+e*np.maximum(0,-v)
def charges(x,z,s,w):
    """Maximum one-step adverse increase over y>=s. Its maximizer is s or the far tail."""
    x=np.asarray(x,dtype=float);z=np.asarray(z,dtype=float);e,_=w
    return np.maximum.reduce([np.zeros_like(x),loss(z,s,w)-loss(x,s,w),e*(x-z)])
def knot_cost(dates,s,w):
    e,l=w;a=np.asarray(dates,dtype=float);u=a[:-1];v=a[1:]
    mid=np.where(v>=u,(l*v+e*u)/(e+l),(e*v+l*u)/(e+l))
    nodes=np.r_[s,a[-1],u,mid];jump=np.r_[0.,0.,np.full(len(u),-(e+l)),np.full(len(u),e+l)]
    knots,ii=np.unique(nodes,return_inverse=True)
    slope=np.cumsum(np.bincount(ii,weights=jump))
    h=l*np.maximum(v-u,0).sum()+np.r_[0.,np.cumsum(slope[:-1]*np.diff(knots))]
    keep=knots>=s
    return knots[keep],np.maximum(0,h[keep])
def raw_project(hist,m,s,B,w):
    e,l=w;x=hist[-1];y,h=knot_cost(hist,s,w)
    remaining=np.maximum(0.,B-h);radius=loss(x,y,w)+remaining
    low=max(y-radius/e);high=min(y+radius/l)
    return float(np.clip(m,min(x,low),max(x,high)))
def project(hist,m,s,B,w):
    """First project onto the two endpoint constraints; certify that projection, or solve all knots."""
    e,l=w;x=hist[-1];a=np.asarray(hist,dtype=float)
    end_cost=loss(a,s,w);Hs=np.maximum(0.,np.diff(end_cost)).sum()
    tail=e*np.maximum(0.,-np.diff(a)).sum()
    radius=float(end_cost[-1]+max(0.,B-Hs))
    low=max(x-max(0.,B-tail)/e,s-radius/e);high=s+radius/l
    outer=float(np.clip(m,min(x,low),max(x,high)))
    all_dates=np.r_[a,outer]
    if charges(all_dates[:-1],all_dates[1:],s,w).sum()<=B+1.e-8:
        return outer,'endpoint certified'
    return raw_project(hist,m,s,B,w),'all knots'
def unary(x,m,s,b,w):
    e,l=w
    low=x-b/e;high=s+(float(loss(x,s,w))+b)/l
    return float(np.clip(m,low,high))
def cost_parts(path,visits,w,shares=5):
    if len(path)<2:return np.zeros(4)
    a=np.asarray(path,dtype=float);s=np.asarray(visits,dtype=float)
    per=charges(a[:-1],a[1:],s[1:],w);current=charges(a[:-1],a[1:],s[-1],w).sum()
    joint=knot_cost(a,s[-1],w)[1].max()
    return np.array([joint,current,per.sum(),shares*per.max()])
def issue(proposal,s,B,w,policy='common',switch_after=None):
    """When switch_after=j, use the named feasible comparator for j revisits, then exact accounting."""
    z=[float(proposal[0])];route=['initial'];spent=0.
    for i,(m,t) in enumerate(zip(proposal[1:],s[1:]),1):
        current='common' if switch_after is not None and i>switch_after else policy
        if current=='free':new=float(m);branch='free'
        elif current=='common':new,branch=project(z,m,t,B,w)
        else:
            a=np.asarray(z);x=z[-1]
            if current=='separate':credit=B-spent
            elif current=='refreshed':credit=B-charges(a[:-1],a[1:],t,w).sum()
            elif current=='fifths':credit=B/5.
            else:raise ValueError(current)
            if credit< -1.e-5:raise ArithmeticError('infeasible conservative prefix')
            new=unary(x,m,t,max(credit,0.),w);branch=current
            if current=='separate':spent+=float(charges(x,new,t,w))
        z.append(new);route.append(branch)
    return np.array(z),route
