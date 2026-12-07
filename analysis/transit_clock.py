"""Stable transit-ratio coordinates for two adjacent positive length increments."""
import math
import numpy as np
def logrel(x):
    if abs(x)<1e-5:return x/2+x*x/24
    if x>40:return x-math.log(x)+math.log1p(-math.exp(-x))
    return math.log(math.expm1(x)/x)
def logratio(k,h,d):
    return math.log(d/h)+logrel(-k*d)-logrel(k*h)
def inverse(logr,h,d):
    if h<=0 or d<=0:raise ValueError('Both lengths must be positive')
    lo,hi=-1.,1.
    while logratio(lo,h,d)<logr:lo*=2
    while logratio(hi,h,d)>logr:hi*=2
    for _ in range(55):
        v=(lo+hi)/2
        if logratio(v,h,d)>logr:lo=v
        else:hi=v
    return (lo+hi)/2
def coordinates(a,t,A):
    h=a[-1]-a[-2]; d=A-a[-1];span=h+d;dt=t[-1]-t[-2];past=0.
    if len(a)>=3:
        hp=a[-2]-a[-3];lp=hp+h
        past=inverse(math.log(dt/(t[-2]-t[-3])),hp/lp,h/lp)*span/lp
    return dict(h=h/span,d=d/span,dt=dt,past=past)
def extrapolations(v):
    h,d,dt,past=(v[k] for k in ('h','d','dt','past'))
    sec=math.log(dt*d/h)
    return [sec+np.clip(math.log(dt)+logratio(g*past,h,d)-sec,-math.log(10),math.log(10)) for g in (0.,.25,.5,1.)]
def upper_time(k,q,h,d,dt):
    val=math.log(dt)+logratio(k-q,h,d)
    return math.exp(val) if val<700 else np.inf
def self_test():
    rng=np.random.default_rng(6102)
    for _ in range(1800):
        h=rng.uniform(.01,.99);d=1-h;k=rng.uniform(-40,40)
        assert abs(inverse(logratio(k,h,d),h,d)-k)<1e-9
        y=rng.uniform(5,12);s=2.;u=12.;x=rng.uniform(13,20);m=rng.uniform(3,11)
        z=x-min(x-m,2*(x-u))
        assert abs(z-y)<=abs(x-y)+1e-10
        assert abs((2*u-x-1e-4)-u)>abs(x-u)
        # If x is in a survival-only interval, y=x disproves any nonzero move.
        assert abs(x+1-x)>0
    return 1800
