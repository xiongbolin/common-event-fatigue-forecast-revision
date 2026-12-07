from native_frame import *
from PIL import Image
from matplotlib.patches import Ellipse
import warnings

def delft():
    p=Plate("FigS1");raw=inp("supplement/05_delft.csv");h=inp("supplement/R7_05_heads.csv").copy()
    receipts=inp("frozen_equal.csv.gz").query("family=='Delft CA'")[["unit","k","release","eligible","common"]]
    h=h.merge(receipts,on=["unit","k"],validate="one_to_one");ids=sorted(h.unit.unique())
    assert (len(h),h.eligible.sum())==(30,22);np.testing.assert_allclose(h.new,h.common,atol=.0002,rtol=0)
    cols=["#487fc0","#ea9b49","#5c9e73","#ad7098","#7066a4"]
    for i,(key,txt) in enumerate([("stage1","1    Measure crack growth"),("stage2","2    Compare completed intervals"),("stage3","3    Check candidate errors"),("stage4","4    Follow the issued trajectory")]):
        r=p.spec["anchors"][key];p.register[key]=r
        p.rect(r,"#ffffff","#94a6b5",lw=.62,zorder=-6)
        yy=r[1] if i<2 else r[3]-20
        p.rect([r[0],yy,r[2],yy+20],"#dfeaf4","#94a6b5",lw=.5,zorder=-5)
        p.note(r[0]+5,yy+10,txt,weight="bold",fontsize=9.6)
    a=p.ax("photo");im=Image.open(R/"inputs/supplement/delft_electrode.jpeg").convert("RGB")
    # Preserve photograph proportions inside the measured source slot.
    w,hh=im.size;r=p.spec["anchors"]["photo"];ratio=(r[2]-r[0])/(r[3]-r[1])
    a.imshow(im,extent=[0,w/hh,0,1],aspect="auto");a.set_xlim(-(ratio-w/hh)/2,(ratio+w/hh)/2);a.set_ylim(0,1);a.axis("off")
    p.note(48,92,"A   Potential-drop probe",ha="center",fontsize=8.1)
    a=p.ax("raw");b=p.ax("clock")
    for name,col in zip(ids,cols):
        v=raw[raw.subject==name];a.plot(v.cycle/1000,v.a,color=col,lw=.95);b.plot(v.a,v.transit_units,color=col,lw=.95)
    a.axhline(35,c=GRAY,ls=":",lw=.7);b.axvspan(9,12,color="#d4dfed")
    for ax,st,xl,yl in [(a,"B   Length","kcycles","mm"),(b,"C   Transit","Length (mm)","Transit units")]:
        title(ax,st);sparse(ax,2,2);ax.set(xlabel=xl,ylabel=yl)
    p.note(12,115,"Peak stress (MPa)",weight="bold")
    for j,(name,color) in enumerate(zip(ids,cols)):
        y=131+j*15;p.rect([13,y-2.4,21,y+2.4],color,color,lw=.3);p.note(26,y,f"{name}     {raw.loc[raw.subject==name,'smax'].iloc[0]:.1f}")
    p.arrow(80,58,89,58);p.arrow(80,172,89,172)
    p.note(13,219,"35 mm threshold",weight="bold");p.note(13,232,"First transit: 9 to 12 mm")
    p.note(13,245,"Five constant-amplitude tests")
    q=h.pivot(index="unit",columns="k",values="dt").loc[ids]
    for key,k in [("sim1",1),("sim6",6)]:
        ax=p.ax(key);v=np.log(q[k].to_numpy());score=np.exp(-abs(v[:,None]-v[None,:]))
        heatmap(ax,score,"YlGnBu",0,1)
        ax.set(xticks=range(5),xticklabels=ids,yticks=range(5),yticklabels=ids);ax.tick_params(length=0,pad=1)
        title(ax,("D   First" if k==1 else "E   Last")+" interval")
    p.arrow(295,93,315,93)
    colbar=p.f.add_axes(p.box([281,143,355,147]));p.f.colorbar(plt.cm.ScalarMappable(colors.Normalize(0,1),cmap="YlGnBu"),cax=colbar,orientation="horizontal",ticks=[0,.5,1]);colbar.tick_params(length=1)
    ax=p.ax("errors")
    for j,(name,color) in enumerate(zip(ids,cols)):
        g=h[h.unit==name];summary_box(ax,abs(g.proposal-g["T"])/(g["T"]-g.origin),j,color,w=.64)
    ax.set(xticks=range(5),xticklabels=ids,ylabel="|Error| / life");ax.yaxis.set_major_locator(ticker.MaxNLocator(3));title(ax,"F   Candidate error");grid(ax)
    for key,field,cap in [("fleet","fleet","G   Fleet"),("secant","local0","H   Secant")]:
        ax=p.ax(key)
        for name,color in zip(ids,cols):
            g=h[h.unit==name];y=(g.s+np.exp(g[field])-g["T"])/(g["T"]-g.origin)
            ax.plot(g.advance,y,"o-",color=color,lw=.85,ms=2.5)
        title(ax,cap);sparse(ax,2,2);zero(ax);ax.set_xlabel("Advance")
        if key=="fleet":ax.set_ylabel("Error / life")
    ax=p.ax("signed")
    for name,color in zip(ids,cols):
        g=h[h.unit==name];x=(g.proposal-g["T"])/(g["T"]-g.origin);y=(g.new-g["T"])/(g["T"]-g.origin);ax.scatter(x,y,color=color,s=7)
    ra=ax.get_xlim();ax.plot(ra,ra,c=GRAY,ls=":",lw=.7);ax.set(xlabel="Proposed error / life",ylabel="Issued / life");sparse(ax,3,2);title(ax,"I   Proposal and release")
    ax=p.ax("rul");g=h[h.unit=="D1"];x=(g.s-g.origin)/(g["T"]-g.origin)
    ax.plot(x,1-x,c=GRAY,ls="--",lw=.95);ax.plot(x,(g.new-g.s)/(g["T"]-g.origin),"o-",c=BLUE,lw=1.1,ms=3)
    ax.set(xlabel="Elapsed life fraction",ylabel="Remaining");sparse(ax,2,2);title(ax,"J   D1 remaining life")
    ax=p.ax("heat");v=h.assign(err=(h.new-h["T"])/(h["T"]-h.origin)).pivot(index="unit",columns="k",values="err").loc[ids]
    peak=np.abs(v).to_numpy().max();im=heatmap(ax,v,"RdBu_r",-peak,peak)
    late=h[(h.k>1)&~h.eligible];ax.scatter(late.k-1,[ids.index(u) for u in late.unit],marker="x",c="black",s=20,lw=.9);ax.set(xticks=range(6),xticklabels=range(1,7),yticks=range(5),yticklabels=ids,xlabel="Report");ax.tick_params(length=0,pad=.8);title(ax,"K   Signed error")
    cb=p.ax("cb");p.f.colorbar(im,cax=cb,ticks=[-peak,0,peak],format="%.1f");cb.tick_params(pad=1)
    p.note(311,278,"30 Delft reports",ha="center",weight="bold",fontsize=10)
    for x,txt,fill in [(233,"5 initialize","#dbd3e9"),(311,"22 scored","#c5dcee"),(389,"3 late","#f1dbbf")]:
        p.arrow(311,285,x,298,zorder=1)
        r=p.box([x-28,299,x+28,319]);o=Ellipse((r[0]+r[2]/2,r[1]+r[3]/2),r[2],r[3],transform=p.f.transFigure,fc=fill,ec="#8092a3",lw=.6);p.f.add_artist(o)
        p.note(x,309,txt,ha="center",weight="bold")
    p.note(311,330,"Blue, issued   ·   dashes, observed   ·   ×, after crossing",ha="center",fontsize=8)
    p.finish()

def unit_curves(case,x,rule):
    h=case.iloc[0];t=h.lo+x*(h.hi-h.lo);issued=case.release.to_numpy()[:,None]
    active=(issued<t)&(issued>=.8*t+.2*h.origin-1e-9);n=active.sum(axis=0)
    loss=(abs(case[rule].to_numpy()[:,None]-t)*active).sum(axis=0)
    vals=np.divide(loss,n*h.B,out=np.full_like(t,np.nan),where=n>0)
    if h.hi>h.lo:vals[x==0]=np.nan
    obs=(case.release<h["T"])&(case.release>=.8*h["T"]+.2*h.origin-1e-9)
    dot=(((h["T"]-h.lo)/(h.hi-h.lo) if h.hi>h.lo else .5),abs(case.loc[obs,rule]-h["T"]).mean()/h.B) if obs.any() else None
    return vals,dot

def panel_stocks():
    p=Plate("FigS2");d=inp("frozen_equal.csv.gz").query("family=='NASA 7079' and k>1 and T==T").copy();d["stock"]=d.unit.map(parent)
    for i,stock in enumerate(sorted(d.stock.unique())):
        cases=[g for _,g in d[d.stock==stock].groupby("unit")];xx=list(np.linspace(0,1,101))
        for g in cases:
            h=g.iloc[0]
            if h.hi>h.lo:
                knots=(np.r_[g.release,(g.release-.2*h.origin)/.8,h["T"]]-h.lo)/(h.hi-h.lo)
                for v in knots[(knots>=0)&(knots<=1)]:xx.extend([v-1e-7,v,v+1e-7])
        x=np.unique(np.clip(xx,0,1));axes=[];peak=.12
        for j,ref in enumerate(["separate","fifths"]):
            ax=p.ax("g"+str(i//2*4+i%2+2*j));axes.append(ax)
            for rule,col,ls in [("common","#357c47","-"),(ref,"#34383e","--")]:
                seq=[]
                for g in cases:
                    y,dot=unit_curves(g,x,rule);seq.append(y);ax.plot(x,y,c="#7896bc" if rule=="common" else "#b9b9b9",lw=.44,alpha=.68)
                    if dot:ax.plot(*dot,marker="o" if rule=="common" else "x",ms=2.6,mew=.6,c=col)
                ar=np.asarray(seq)
                if np.isfinite(ar).any():
                    peak=max(peak,float(np.nanmax(ar)))
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore",category=RuntimeWarning);mean=np.nanmean(ar,axis=0);lo,hi=np.nanpercentile(ar,[25,75],axis=0)
                    if rule=="common":ax.fill_between(x,lo,hi,color="#9dc59f",alpha=.45,lw=0)
                    ax.plot(x,mean,c=col,ls=ls,lw=1.05)
            tag(ax,"Stock "+stock);ax.set(xticks=[0,.5,1],xticklabels=["0",".5","1"],xlim=(0,1.015));ax.tick_params(labelbottom=i//2==5,pad=1)
        for ax in axes:ax.set_ylim(-.025*peak,1.31*peak);ax.yaxis.set_major_locator(ticker.MaxNLocator(2,min_n_ticks=2))
    p.key([line("J mean","#357c47"),line("Comparator","#34383e","","--"),patch("J quartiles","#a9cdab"),line("Specimen","#7896bc")],6)
    p.note(122,-8,"A   J and separate maxima (S)",ha="center",weight="bold",fontsize=9.1)
    p.note(358,-8,"B   J and five equal shares",ha="center",weight="bold",fontsize=9.1)
    p.note(234,426,"Position within the measured crossing bracket",ha="center")
    p.label(7,p.H*.50,"Terminal absolute error / allowance",rotation=90,ha="center")
    p.finish()

def controls():
    p=Plate("FigS3");d=inp("supplement/R7_12_members.csv");bounds=inp("supplement/R7_12_limits.csv")
    pairs=[("common","residual","Full − residual"),("free","free residual","Free full − free residual"),("residual","blend","Residual − blend"),("curvature","blend","Curvature − blend"),("common","half","One − half interval"),("common","free","Protected − free")]
    fam=["NASA 7079","A572","Welded A572"];tr=lambda y:np.arcsinh(np.asarray(y)/1000)
    extent=max(1,round(np.max(abs(tr(np.r_[d.delta,bounds.ci_lo,bounds.ci_hi,bounds.lower,bounds.upper])))*2+.5)/2)
    for i,(lhs,rhs,title_) in enumerate(pairs):
        for j,window in enumerate(["all","last fifth"]):
            a=p.ax("v%d%d"%(i,j));zero(a);grid(a)
            for k,(f,color) in enumerate(zip(fam,[PAL[0],PAL[3],PAL[5]])):
                select=(d.family==f)&(d.window==window)&(d.rule==lhs)&(d.reference==rhs);y=d.loc[select,"delta"].to_numpy()
                v=bounds.query("family==@f and window==@window and rule==@lhs and reference==@rhs").iloc[0]
                assert len(y)==v.n and abs(np.mean(y)-v.delta)<1e-5
                summary_box(a,tr(y),k,color,w=.62)
                a.vlines(k+.22,tr(v.ci_lo),tr(v.ci_hi),color=INK,lw=1.1);a.plot(k+.22,tr(v.delta),"D",ms=3.4,color=INK)
                a.vlines(k+.30,tr(v.lower),tr(v.upper),color=GRAY,ls="--",lw=.88)
            a.set(xlim=(-.57,2.59),ylim=(-extent,extent),xticks=[0,1,2],xticklabels=["7079","A572","Weld"],
                yticks=tr([-50000,-5000,0,5000,50000]),yticklabels=["−50","−5","0","5","50"]);a.tick_params(labelbottom=i==5,labelleft=j==0,pad=1)
            tag(a,chr(65+i*2+j)+"   "+title_)
            if i==0:title(a,"All revisits" if j==0 else "Final fifth")
    p.key([line("Mean and 95% interval",INK,"D"),line("Crossing range",GRAY,"","--"),patch("Specimens and quartiles",PAL[3])],6)
    p.label(7,p.H*.5,"Left minus right MAE (thousand cycles, asinh spacing)",rotation=90,ha="center")
    p.finish()

