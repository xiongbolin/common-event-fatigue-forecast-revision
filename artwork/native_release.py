from native_frame import *

def decision_plane():
    p=Plate("Fig07");d=checks()
    arcs=lambda x:np.arcsinh(4*np.asarray(x))/4
    cases=[("NASA 7079","7079"),("A572","A572"),("FM94","FM94"),("Langley +6 mm","Langley +6"),("Langley +12 mm","Langley +12"),("Virkler","Virkler")]
    margin=p.ax("dist0"); ticks=[]; labels=[]
    ridges=["#5586b9","#e89a4d","#69a5ae","#b7779e","#98a76c","#7d8190"]
    for j,(fam,label) in enumerate(cases):
        a=p.ax("r%dc%d"%divmod(j,3));h=d[d.family==fam]
        x=(h.request-h.V_radius)/h.B;y=np.maximum(0,(h.J_radius-h.V_radius)/h.B)
        a.fill_between([0,arcs(28)],0,1.08,color="#e0efed",zorder=0)
        a.axhline(0,c="#7a828a",lw=.6);a.axvline(0,c="#7a828a",lw=.6)
        for mask,col,m in [(~h.changed,"#8b9199","o"),(h.J_only_full,BLUE,"o"),(h.changed&~h.J_only_full,ORANGE,"^")]:
            a.scatter(arcs(x[mask]),y[mask],color=col,s=13,edgecolors="white",linewidth=.35,zorder=3)
        a.set(ylim=(-.13,1.10),xlim=(arcs(-1.7),arcs(28)),xticks=arcs([-1,0,1,10]),xticklabels=["−1","0","1","10"],yticks=[0,.5,1])
        if j%3:a.tick_params(labelleft=False)
        title(a,label+f"   {h.changed.sum()}/{len(h)}")
        # A mirrored empirical histogram keeps the observed positive values discrete.
        # The sampling mass at exactly zero is shown separately for each setting.
        positive=np.asarray(y[y>1e-8]);mass0=1-len(positive)/len(y);ticks.append(j)
        short=["7079","A572","FM94","L+6","L+12","Virkler"][j]
        labels.append(f"{short}  {100*mass0:.0f}%")
        edges=np.linspace(0,1.0001,13);counts,_=np.histogram(positive,bins=edges)
        assert counts.sum()==len(positive)
        if counts.max():
            half=.31*counts/counts.max()
            xx=np.repeat(edges,2)[1:-1];hh=np.repeat(half,2)
            margin.fill_between(xx,j-hh,j+hh,color=ridges[j],alpha=.81,linewidth=.5,edgecolor=ridges[j])
        margin.vlines(0,j-.39*mass0,j+.39*mass0,color=ridges[j],lw=2.2)
        lo,hi=np.percentile(y,[25,75]);margin.hlines(j,lo,hi,color=INK,lw=.75)
        margin.plot(np.mean(y),j,"|",c=INK,ms=5.3,mew=.95)
    margin.set(xlim=(-.035,1.04),ylim=(5.58,-.65),xticks=[0,.5,1],yticks=ticks,yticklabels=labels,xlabel="Extra room / B")
    margin.tick_params(axis="y",length=0,pad=2);grid(margin,"x");title(margin,"Room distribution")
    p.label(7,p.H*.52,"Extra room / B",rotation=90,ha="center")
    p.note(193,232,"Requested movement beyond V / B",ha="center")
    p.key([line("Same release","#8b9199","o",""),line("Full J release only",BLUE,"o",""),line("J farther, still clipped",ORANGE,"^","")],7)
    p.finish()

def stocks():
    p=Plate("Fig08");d=records("unit_mae").query("family=='NASA 7079' and head=='full' and fraction==1").copy();d["stock"]=d.unit.map(parent)
    r=read("same_date_stocks.csv").query("head=='full' and convention=='exact-hit'");ss=sorted(d.stock.unique())
    for z in range(2):
        a=p.ax("bars"+str(z));b=p.ax("dots"+str(z));S=ss[6*z:6*z+6]
        for i,stock in enumerate(S):
            h=d[d.stock==stock]
            for off,pol,co,m in [(-.17,"S",PURPLE,"s"),(.17,"V","#478b73","D")]:
                t=r[(r.contrast==pol+"-J@1")&(r.stock==stock)].iloc[0];g=(h[pol]-h.J)/1000
                y=i+off;a.barh(y,t.point/1000,height=.29,facecolor=co,edgecolor=co,linewidth=.4)
                b.scatter(g,y+np.linspace(-.075,.075,len(g)),c="#9ca5af",s=7,alpha=.82,linewidths=0)
                b.plot([t.lower/1000,t.upper/1000],[y,y],color=co,lw=1);b.plot(t.point/1000,y,marker=m,c=co,ms=3)
        for a0 in [a,b]:
            a0.axvline(0,c=INK,ls=":",lw=.7);a0.set(ylim=(5.65,-.65),yticks=range(6));grid(a0,"x")
        a.set(yticklabels=[f"{u} ({(d.stock==u).sum()})" for u in S],xlim=(-1.15,4.25),xticks=[-1,0,1,2,3])
        b.set(yticklabels=[],xlim=(min(-4, (d.S-d.J).min()/1000-.1),max(8,(d.S-d.J).max()/1000+.2)));b.xaxis.set_major_locator(ticker.MaxNLocator(5))
        if z==0:title(a,"A   Stock mean");title(b,"B   Specimens and stock ranges")
        if z==1:a.set_xlabel("Gain (thousand cycles)");b.set_xlabel("Gain (thousand cycles)")
    pooled=read("same_date_summary.csv").query("head=='full' and convention=='exact-hit'").set_index("contrast")
    p.note(310,132,"12-stock mean      S − J   +%d      V − J   +%d cycles"%(round(pooled.loc["S-J@1"].point),round(pooled.loc["V-J@1"].point)),ha="center",weight="bold")
    p.key([patch("S − J",PURPLE),patch("V − J","#478b73"),line("Specimen","#9ca5af","o",""),line("Compatible range",GRAY)],6)
    p.finish()

def attribution():
    p=Plate("Fig09");d=inp("figure09_stock_cells.csv");g=inp("by_revisit.csv").query("family=='NASA 7079' and window=='all'")
    cmap=plt.get_cmap("RdBu_r"); # warm values are positive, identical scale in both stock maps
    for i,(comp,lab) in enumerate([("refresh","Refresh past charges"),("joint","Share the crossing")],1):
        a=p.ax("heat"+str(i));cb=p.ax("cb"+str(i));b=p.ax("trace"+str(i))
        mat=d.pivot(index="stock",columns="decision",values=comp)
        im=heatmap(a,mat.to_numpy()/1000,cmap,-2,2)
        a.set(yticks=np.arange(0,len(mat),2),yticklabels=mat.index[::2],xticks=range(len(mat.columns)),xticklabels=mat.columns)
        a.tick_params(axis="y",length=0,pad=2);a.set_xticks(np.arange(len(mat.columns)-1)+.5,minor=True);a.grid(which="minor",axis="x",lw=.4,color="#d9dce1");a.tick_params(which="minor",length=0)
        p.f.colorbar(im,cax=cb,ticks=[-2,0,2]);cb.tick_params(labelsize=8,pad=1)
        title(a,chr(63+2*i)+"   "+lab);title(b,chr(64+2*i)+"   Ordered gain (cycles)")
        x=g.decision;direct=g[comp+"_direct"].to_numpy();later=g[comp+"_later"].to_numpy()
        b.bar(x,direct,.65,color="#f4aa39",ec="#cf8827",lw=.45);bottom=np.where(np.sign(direct)==np.sign(later),direct,0)
        b.bar(x,later,.65,bottom=bottom,color="#6c83d7",ec="#4f69b4",lw=.45)
        b.plot(x,g[comp].cumsum(),"-o",ms=3.75,c="#384e9e",mec="white",mew=.45)
        if comp=="joint":
            for report in [3,4]:
                cell=g[g.decision==report].iloc[0];val=cell[comp+"_later"]
                b.annotate(f"+{val:.1f} later",(report,cell[comp]),xytext=(6,10 if report==3 else 4),textcoords="offset points",ha="left",fontsize=8,color="#384e9e",arrowprops=dict(arrowstyle="-",lw=.55,color="#384e9e"))
        zero(b);grid(b);b.set(xticks=x,xlim=(1.45,6.55));b.yaxis.set_major_locator(ticker.MaxNLocator(4))
        a.set_ylabel("Stock")
        if i==2:a.set_xlabel("Revision number");b.set_xlabel("Revision number")
    p.key([patch("At revision","#f4aa39"),patch("Later","#6c83d7"),line("Running total","#384e9e","o")],6)
    p.finish()

def timing():
    p=Plate("Fig10");g=read("interaction_grid.csv");s=read("same_date_summary.csv").query("convention=='exact-hit'")
    a=p.ax("lhs0");b=p.ax("lhs1");cols=[BLUE,ORANGE,GREEN]
    for j,(head,col) in enumerate(zip(HEADS,cols)):
        r=s[s["head"]==head].set_index("contrast")
        for k,contrast in enumerate(["V-J@0.25","V-J@1"]):
            q=r.loc[contrast];x=k+(j-1)*.15;a.vlines(x,q.lower/1000,q.upper/1000,color=col,lw=1.25);a.plot(x,q.point/1000,"o",c=col,ms=3.2)
        q=r.loc["VJ@1 - VJ@0.25"];b.vlines(j,q.lower/1000,q.upper/1000,color=col,lw=1.6);b.plot(j,q.point/1000,"D",c=col,ms=3.65)
    for ax in [a,b]:zero(ax);grid(ax);ax.set(ylim=(-.36,1.2),yticks=[0,.5,1])
    a.set(xticks=[0,1],xticklabels=["¼","1"],xlim=(-.4,1.4),xlabel="Budget",ylabel="Gain (kcycles)");title(a,"A   D(B)")
    b.set(xticks=[0,1,2],xticklabels=["F","R","B"],xlim=(-.5,2.5),xlabel="Stream");b.tick_params(labelleft=False);title(b,"B   Paired Δ")
    lim=np.ceil(abs(g[["lower","upper"]]).to_numpy().max()/100)*.1
    norm=colors.Normalize(-lim,lim);cm=plt.get_cmap("RdYlBu_r")
    for j,(name,ab) in enumerate(zip(HEADS,["Full","Residual","Blend"])):
        for i,field in enumerate(["lower","upper"]):
            ax=p.ax("m%d%d"%(i,j));v=g[g["head"]==name].pivot(index="late",columns="early",values=field)/1000
            ax.pcolormesh(v.columns,v.index,v,shading="nearest",cmap=cm,norm=norm)
            if v.min().min()<0<v.max().max():ax.contour(v.columns,v.index,v,levels=[0],colors=INK,linewidths=.7)
            ax.scatter([0,1],[0,1],s=12,facecolors="white",edgecolors=INK,linewidth=.55,clip_on=False,zorder=6)
            ax.set(xticks=[0,1],yticks=[0,1],xlim=(0,1),ylim=(0,1));ax.tick_params(length=1,labelbottom=i==1,labelleft=j==0 and i==0,pad=.7)
            for tick,align in zip(ax.get_xticklabels(),["left","right"]):tick.set_ha(align)
            if i==0:title(ax,ab)
    p.note(429,21,"Top: lower");p.note(429,37,"Bottom: upper");p.note(429,56,"Δ (kcycles)")
    cb=p.f.add_axes(p.box([432,66,440,124]));p.f.colorbar(plt.cm.ScalarMappable(norm,cmap=cm),cax=cb,ticks=[-lim,0,lim])
    p.note(315,152,"Crossing fraction u (x), v (y)",ha="center")
    p.key([line("Full",cols[0],"o",""),line("Residual",cols[1],"o",""),line("Fleet–secant",cols[2],"o","")],5);p.finish()

def paths():
    p=Plate("Fig11");d=checks();pairs=records("release_suffix_pairs").query("head=='full' and fraction==1 and switch_k==3")
    for j,(unit,name) in enumerate([("1O-1T","1O-1T  ·  7079"),("V44","V44  ·  Virkler")]):
        r=d[(d.unit==unit)&(d.k==3)].iloc[0];h=pairs[pairs.unit==unit].sort_values("outcome_k")
        k=np.r_[3,h.outcome_k];v=np.r_[r.zV,h.date_V_then_J];z=np.r_[r.zJ,h.date_J_then_J];tar=r["T"]
        a=p.ax("ab"[j]);b=p.ax("cd"[j]);c=p.ax("ef"[j])
        a.axhspan(r.lo/1000,r.hi/1000,color="#e3e9f4");a.axhline(tar/1000,c=GRAY,ls=":",lw=.8)
        for arr,col,mark,ls in [(v,"#e8a029","s","--"),(z,"#4c6dd8","o","-")]:
            a.plot(k,arr/1000,c=col,marker=mark,ms=3.5,ls=ls)
            b.plot(k,np.abs(tar-arr)/1000,c=col,marker=mark,ms=3.5,ls=ls)
        nearest=np.maximum(np.maximum(r.lo-z,z-r.hi),0)/1000
        farthest=np.maximum(abs(r.lo-z),abs(r.hi-z))/1000
        b.fill_between(k,nearest,farthest,step="mid",facecolor="#c2d2f3",alpha=.85,edgecolor="none",zorder=0)
        gain=lambda t:(abs(t-v)-abs(t-z))/1000
        gl,gu=gain(r.lo),gain(r.hi);cur=gain(tar)
        c.vlines(k,np.minimum(gl,gu),np.maximum(gl,gu),color="#a6b4d9",lw=3.1)
        c.bar(k,cur,.34,color=["#7997dd" if y>=0 else "#e7a444" for y in cur]);c.plot(k,np.cumsum(cur),"o-",c="#3b4c85",ms=3)
        for ax in (a,b,c):
            ax.set(xticks=k,xlim=(min(k)-.4,max(k)+.4));ax.yaxis.set_major_locator(ticker.MaxNLocator(3));grid(ax)
        title(a,name);zero(c);c.set_xlabel("Report")
        if j==1:
            for ax in [a,b,c]:ax.yaxis.tick_right()
        if j==0:a.set_ylabel("Date");b.set_ylabel("|Error|");c.set_ylabel("Gain")
    p.key([line("V once","#e8a029","s","--"),line("Always J","#4c6dd8","o"),line("Cumulative gain","#3b4c85","o")],6)
    p.finish()

