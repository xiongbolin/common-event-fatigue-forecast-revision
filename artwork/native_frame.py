"""Render measured master frames with one isotropic scale in PDF points."""
from pathlib import Path
from functools import lru_cache
import json
import os
import sys

R = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(R / "build/mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle, FancyBboxPatch, FancyArrowPatch, ConnectionPatch
import numpy as np
import pandas as pd

sys.path.insert(0, str(R / "analysis"))
from visual_bounds import parent

LAY = json.loads((R / "inputs/drawing/layouts.json").read_text("utf8"))
INK, GRAY, LIGHT = "#20232b", "#616771", "#b4bbc3"
BLUE, ORANGE, GREEN, RED, PURPLE = "#3268b5", "#df892a", "#32875f", "#b6434f", "#8c66a3"
HEADS = ["full", "residual", "blend"]
HN = ["Full", "Residual", "Blend"]
POL = {"S": GRAY, "V": ORANGE, "J": BLUE}
SYM = {"S": "o", "V": "s", "J": "^"}
DASH = {"S": ":", "V": "--", "J": "-"}
PAL = ["#cb5966", "#db8f57", "#d6bc57", "#8cad58", "#57a3a2", "#648cc2"]
def style(name):
    plt.rcParams.update({"font.family":LAY[name]["font"],"font.weight":"bold" if name=="Fig04" else "normal", "font.size":8.3, "axes.titlesize":9.1,
        "axes.titleweight":"bold", "axes.labelsize":8.3, "axes.labelpad":2,
        "axes.linewidth":.65, "axes.edgecolor":"#41454a", "axes.spines.top":True,
        "axes.spines.right":True, "xtick.labelsize":8.05,"ytick.labelsize":8.05,
        "xtick.major.size":2.4,"ytick.major.size":2.4,"xtick.major.width":.55,
        "ytick.major.width":.55,"xtick.major.pad":1.6,"ytick.major.pad":1.6,
        "legend.fontsize":8.1, "legend.frameon":False,"lines.linewidth":1.3,
        "pdf.fonttype":42,"svg.fonttype":"none","svg.hashsalt":"TREL-R13-native",
        "axes.unicode_minus":True, "savefig.facecolor":"white","axes.facecolor":"white"})
@lru_cache(maxsize=60)
def read(name, folder="results"):
    return pd.read_csv(R / folder / name)
def inp(name): return read(name,"inputs")
def records(name): return read(name+".csv.gz")
def checks(): return records("release_interval_checks").query("head=='full' and fraction==1 and eligible")
def coupon(): return checks().query("unit=='1O-1T' and k==3").iloc[0]
def line(label,c,mark="",ls="-"):
    return Line2D([],[],color=c,marker=mark,ls=ls,ms=4,lw=1.3,label=label,markerfacecolor="none" if "candidate" in label.lower() else c)
def patch(label,c): return Patch(facecolor=c,edgecolor="none",label=label)
def sparse(a,nx=3,ny=3):
    a.xaxis.set_major_locator(ticker.MaxNLocator(nx,min_n_ticks=2))
    a.yaxis.set_major_locator(ticker.MaxNLocator(ny,min_n_ticks=2))
def tag(a,s):
    a.text(.025,.965,s,transform=a.transAxes,va="top",ha="left",weight="bold",fontsize=8.15,
           zorder=8,bbox=dict(facecolor="white",edgecolor="none",alpha=.86,pad=.50))
def grid(a,axis="y"):
    a.set_axisbelow(True);a.grid(axis=axis,color="#c8cdd2",lw=.48,ls=":",alpha=.87)
def zero(a): a.axhline(0,c=GRAY,ls=":",lw=.7,zorder=1)
def noframe(a):
    for s in a.spines.values(): s.set_visible(False)
def title(a,s): a.set_title(s,loc="left",pad=2)
def heatmap(a,values,cmap,vmin,vmax):
    values=np.asarray(values);rows,cols=values.shape
    mesh=a.pcolormesh(np.arange(cols+1)-.5,np.arange(rows+1)-.5,values,
                      cmap=cmap,vmin=vmin,vmax=vmax,shading="flat",
                      edgecolors="face",linewidth=.05,rasterized=False)
    a.set_xlim(-.5,cols-.5);a.set_ylim(rows-.5,-.5)
    return mesh
def summary_box(a,values,x,fill,w=.55,points=True):
    values=np.asarray(values,dtype=float);values=values[np.isfinite(values)]
    if not len(values): return
    if len(values)>1 and np.ptp(values)>1.e-8:
        v=a.violinplot(values,positions=[x],widths=w,showextrema=False,points=90)
        for body in v["bodies"]:body.set(facecolor=fill,edgecolor=fill,linewidth=.7,alpha=.56)
    q1,med,q3=np.percentile(values,[25,50,75])
    a.vlines(x,q1,q3,color="#414750",lw=2.1,zorder=4);a.plot(x,med,"_",c="white",ms=4,mew=.8,zorder=5)
    if points:
        oi=np.argsort(values,kind='stable');off=np.sin(np.arange(len(values))*2.39996)*.19*w
        a.scatter(x+off,values[oi],s=6,facecolor=fill,edgecolor="#40474a",linewidth=.24,zorder=3)
class Plate:
    def __init__(self,name):
        style(name);self.name=name;self.spec=LAY[name];d=self.spec
        self.L,self.T,self.RR,self.B=d["pad"];self.crop=d["crop"];l,t,r,b=self.crop
        self.W=d["width"];self.sc=(self.W-self.L-self.RR)/(r-l)
        self.H=self.T+(b-t)*self.sc+self.B
        self.f=plt.figure(figsize=(self.W/72,self.H/72),facecolor="white")
        self.axes={};self.register={}
    def xy(self,x,y):
        return ((self.L+(x-self.crop[0])*self.sc)/self.W,
                1-(self.T+(y-self.crop[1])*self.sc)/self.H)
    def box(self,r):
        l,t,rr,b=r; x,y=self.xy(l,b)
        return [x,y,(rr-l)*self.sc/self.W,(b-t)*self.sc/self.H]
    def ax(self,key,**kw):
        b=self.spec["anchors"][key];a=self.f.add_axes(self.box(b),**kw);self.axes[key]=a;self.register[key]=b
        return a
    def note(self,x,y,s,**kw):
        defs=dict(ha="left",va="center",fontsize=8.2,color=INK)
        return self.f.text(*self.xy(x,y),s,**{**defs,**kw})
    def label(self,x,y,s,**kw):
        defs=dict(ha="left",va="center",fontsize=8.2,color=INK)
        return self.f.text(x/self.W,1-y/self.H,s,**{**defs,**kw})
    def rect(self,r,fill="white",edge=GRAY,lw=.7,rounded=False,**kw):
        x,y,w,h=self.box(r)
        if rounded:
            obj=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.0015,rounding_size=0.012",fc=fill,ec=edge,lw=lw,**kw)
        else: obj=Rectangle((x,y),w,h,fc=fill,ec=edge,lw=lw,**kw)
        self.f.add_artist(obj);obj.set_transform(self.f.transFigure);return obj
    def node(self,key,txt,fc,ec=GRAY,**kw):
        r=self.spec["anchors"][key];self.register[key]=r;self.rect(r,fc,ec,rounded=True)
        return self.note((r[0]+r[2])/2,(r[1]+r[3])/2,txt,ha="center",zorder=5,**kw)
    def arrow(self,x1,y1,x2,y2,**kw):
        o=FancyArrowPatch(self.xy(x1,y1),self.xy(x2,y2),transform=self.f.transFigure,
            arrowstyle=kw.pop("arrowstyle","-|>"),mutation_scale=7,lw=.78,color=GRAY,shrinkA=0,shrinkB=1,**kw)
        self.f.add_artist(o);return o
    def key(self,handles,y=5,cols=None,x=.5):
        return self.f.legend(handles=handles,loc="center",bbox_to_anchor=(x,1-y/self.H),
            ncols=cols or len(handles),handlelength=1.38,handletextpad=.38,columnspacing=1.02,
            borderaxespad=0,borderpad=0,labelspacing=.2)
    def finish(self):
        for fol in ["build/frames","figure_assets","supplement","artwork/vector","artwork/png"]:
            (R/fol).mkdir(parents=True,exist_ok=True)
        for axes in self.f.axes:
            for col in axes.collections:
                if col.get_rasterized():col.set_rasterized(False)
        self.f.canvas.draw()
        # Axes use one transform for both dimensions; record actual PDF-point coordinates.
        g={}
        for key,r in self.register.items():
            expected=np.array(self.box(r))*[self.W,self.H,self.W,self.H]
            actual=expected if key not in self.axes else np.asarray(self.axes[key].get_position().bounds)*[self.W,self.H,self.W,self.H]
            g[key]={"source":r,"expected_pt":expected.round(4).tolist(),"actual_pt":actual.round(4).tolist(),
                    "max_error_pt":round(float(np.max(np.abs(actual-expected))),5)}
        (R/"build/frames"/(self.name+".json")).write_text(json.dumps(g,indent=1),"utf8")
        out=R/("supplement" if "S" in self.name else "figure_assets")/(self.name+".pdf")
        self.f.savefig(out,metadata={"Creator":"TREL fatigue study","CreationDate":None,"ModDate":None})
        self.f.savefig(R/"artwork/vector"/(self.name+".svg"),metadata={"Date":None})
        self.f.savefig(R/"artwork/png"/(self.name+".png"),dpi=300)
        plt.close(self.f)

