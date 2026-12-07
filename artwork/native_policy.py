from native_frame import *

def heads():
    p=Plate("Fig12");units=records("unit_mae").query("fraction==1").copy();table=read("factorial.csv").query("fraction==1")
    for i,(fam,label) in enumerate([("NASA 7079","7079  ·  12 stocks"),("A572","A572  ·  8 specimens"),("FM94","FM94  ·  8 specimens")]):
        a=p.ax("v%d0"%i);b=p.ax("v%d1"%i);h=units[units.family==fam].copy()
        h["group"]=h.unit.map(parent) if fam=="NASA 7079" else h.unit
        d=h.groupby(["head","group"])[["S","V","J"]].mean()/1000
        ref=table[table.family==fam].set_index("head")
        for j,head in enumerate(HEADS):
            u=d.loc[head];center=(j+1)*1.3
            for n,pol in enumerate(["S","V","J"]):
                pos=center+(n-1)*.31;vv=u[pol].to_numpy();summary_box(a,vv,pos,[PAL[1],PAL[2],PAL[5]][n],w=.27,points=False)
                m=float(ref.loc[head,pol])/1000;np.testing.assert_allclose(vv.mean(),m,atol=1e-6);a.plot(pos,m,"D",ms=3,c=INK)
            gain=(u.V-u.J).to_numpy();summary_box(b,gain,center,PAL[[0,3,5][j]],w=.71);b.plot(center,gain.mean(),"D",color=INK,ms=3.6,mec="white",mew=.35)
        for ax in (a,b):
            ax.set(xticks=[1.3,2.6,3.9],xticklabels=HN,xlim=(.66,4.55));ax.yaxis.set_major_locator(ticker.MaxNLocator(3));grid(ax)
            if i!=2:ax.tick_params(labelbottom=False)
        a.set_ylabel("MAE (kcycles)");zero(b);tag(a,label)
        if i==0:title(a,"A   Absolute error by policy");title(b,"B   Paired V − J (kcycles)")
    p.key([patch("S",PAL[1]),patch("V",PAL[2]),patch("J",PAL[5]),line("Mean",INK,"D",""),line("Weight unit",GRAY,"o","")],6);p.finish()

def inverse_counts():
    p=Plate("Fig13");x=records("inverse_candidates");h=x[(x.penalty=="equal")&np.isfinite(x.held_earliest)&x.next_s.notna()&(np.abs(x.current-x.proposal)>1e-5)]
    a=p.ax("a");b=p.ax("b");c=p.ax("mat0");cb=p.ax("cb0");log=lambda x:np.log10(1+np.asarray(x))
    valid=h.next_admits.eq(True);ahead=h.proposal>h.next_delivery;xr=log((h.held_earliest-h.s)/1000);yr=log((h.next_s-h.s)/1000)
    for mask,color,mark in [(~valid,GRAY,"o"),(valid&~ahead,ORANGE,"s"),(valid&ahead,BLUE,"^")]:
        a.scatter(xr[mask],yr[mask],s=13,marker=mark,color=color,alpha=.74,edgecolors="white",linewidth=.25)
    maxval=max(xr.max(),yr.max())*1.025;a.plot([0,maxval],[0,maxval],":",color=GRAY,lw=.8);ticks=np.arange(int(maxval)+1);labels=[str(10**int(t)-1) for t in ticks]
    a.set(xticks=ticks,xticklabels=labels,yticks=ticks,yticklabels=labels,xlabel="Required wait (kcycles)",ylabel="Recorded wait");grid(a)
    v=records("inverse_prefix_comparison").query("penalty=='equal'").delay.dropna().clip(lower=0)
    assert (len(h),len(v),sum(v>1e-5),sum(valid),sum(valid&ahead))==(189,215,150,56,37)
    u,cnt=np.unique(np.where(v<1.e-5,0,v/1000),return_counts=True);y=100*cnt.cumsum()/len(v)
    b.step(log(u),y,where="post",c=BLUE,lw=1.5);b.plot(0,y[0],"o",ms=3.8,c=BLUE);b.axvline(log(1),c=ORANGE,ls=":",lw=1)
    b.set(xticks=log([0,1,9,99]),xticklabels=["0","1","9","99"],yticks=[0,50,100],ylim=(-4,105),xlabel="Extra verification wait (kcycles)",ylabel="Cumulative (%)");grid(b)
    f=read("inverse_flow.csv").set_index("stage").candidates
    t=np.array([[f.finite_with_next,f.finite_without_next],[f.no_finite_with_next,f.clipped-f.finite-f.no_finite_with_next]])
    cm=colors.LinearSegmentedColormap.from_list("source_counts",["#344996","#599ac1","#d3e8df","#f8e3a6","#d48337"])
    im=heatmap(c,t,cm,0,200);c.set(xticks=[0,1],xticklabels=["Next reading","No next"],yticks=[0,1],yticklabels=["Finite","Infinite"]);c.tick_params(axis="y",labelrotation=90,pad=3);c.tick_params(length=0)
    for i,j in np.ndindex(t.shape):
        c.text(j,i-.06,f"{t[i,j]}",ha="center",va="center",weight="bold",fontsize=18,color="white" if t[i,j]<55 else INK)
        c.text(j,i+.21,f"{t[i,j]/t.sum():.1%}",ha="center",va="center",fontsize=9,color="white" if t[i,j]<55 else INK)
    c.set_xticks([.5],minor=True);c.set_yticks([.5],minor=True);c.grid(which="minor",color="white",lw=1.2);c.tick_params(which="minor",length=0)
    k0=0
    for n,c0 in [(int((~valid).sum()),GRAY),(int((valid&~ahead).sum()),ORANGE),(int((valid&ahead).sum()),BLUE)]:
        c.add_patch(Rectangle((-.42+.84*k0/len(h),.36),.84*n/len(h),.065,fc=c0,ec="white",lw=.35));k0+=n
    p.f.colorbar(im,cax=cb,ticks=[0,50,100,150,200]);title(c,"C   500 clipped candidates")
    tag(a,"A   189 with both");tag(b,"B   215 finite thresholds")
    p.key([line("Still clipped (133)",GRAY,"o",""),line("Admitted, expired (19)",ORANGE,"s",""),line("Admitted, ahead (37)",BLUE,"^","")],6)
    p.finish()

def budget():
    p=Plate("Fig14");f=read("factorial.csv").query("family=='NASA 7079'");g=read("release_channels.csv").query("family=='NASA 7079'")
    a,b,c,d=[p.ax(k) for k in ["tl","bl","tr","br"]]
    bg=["#f5dfe2","#faf1cd","#dfe5f4"];cs={"S":"#596777","V":"#df963d","J":"#426fbc"}
    for ax in (a,b,c,d):
        for j,col in enumerate(bg):ax.axvspan(4*j-.5,4*j+3.5,color=col,alpha=.9,lw=0)
        ax.set_xlim(-.55,11.55);grid(ax)
    for j,head in enumerate(HEADS):
        h=f[f["head"]==head].sort_values("fraction");q=g[g["head"]==head].sort_values("fraction");x=j*4+np.arange(4)
        for pol,bar in zip(["S","V","J"],[-.22,0,.22]):a.bar(x+bar,h[pol]/1000,.20,color=cs[pol],ec=cs[pol],lw=.25)
        b.bar(x-.16,q.local/1000,.34,color=BLUE);b.bar(x+.16,q.carried/1000,.34,color=ORANGE);b.plot(x,q.full/1000,"D-",ms=2.8,lw=.75,c=INK)
        c.bar(x-.17,q.V_blocks,.34,color=BLUE);c.bar(x+.17,q.expands,.34,color=ORANGE)
        d.bar(x,q.full_only,.56,color=BLUE);d.bar(x,q.partial,.56,bottom=q.full_only,color=ORANGE)
    for ax in (a,c):ax.set_xticks([]);ax.tick_params(labelbottom=False)
    for ax in (b,d):
        ax.set(xticks=np.arange(12),xticklabels=["¼","½","1","2"]*3,xlabel="Allowance / first interval");ax.tick_params(length=1.5)
    a.set(ylabel="MAE (kcycles)",yticks=[0,3,6]);b.set(ylabel="Gain (kcycles)",yticks=[0,.4,.8]);c.set(ylabel="Requests",yticks=[0,40,80]);d.set(ylabel="Moved dates",yticks=[0,10,20])
    for J,ax in enumerate([a,c]):
        for j,s in enumerate(HN):ax.text((j+.5)/3,1.04,s,transform=ax.transAxes,ha="center",va="bottom",fontsize=8.15,weight="bold")
    zero(b);p.key([patch("S",cs["S"]),patch("V",cs["V"]),patch("J",cs["J"]),line("Net gain",INK,"D")],5,x=.27)
    p.key([patch("V blocks / full J",BLUE),patch("J extra room / partial J",ORANGE)],5,x=.75)
    p.note(127,165,"Gain: at release (blue), later (orange)",ha="center")
    p.note(376,165,"Requests (top), changed releases (bottom)",ha="center")
    p.finish()

def regimes():
    p=Plate("Fig15");b=read("two_estimands.csv").set_index("family").copy()
    c=read("release_channels.csv").query("head=='full' and fraction==1").set_index("family");b["Now"]=c.local;b["Later"]=c.carried;b["Total"]=b.S-b.J
    groups=[("Aluminium",["NASA 7079","D-8224","Virkler","Langley +6 mm","Langley +12 mm"],["7079","D-8224","Virkler","L+6","L+12"]),("Steel",["A572","Welded A572","S460","Oklahoma MT"],["Base","Weld","S460","OK MT"]),("Delft",["Delft CA","Delft OL"],["CA","OL"]),("Adhesives",["FM94","FM94 80C","FM94 B/C","FM94 series D/E"],["FM94","80°C","B/C","D/E"]),("DCB",["Block DCB","Block starts"],["Block","Restart"]),("Other",["Zhang","Lu-Meeker"],["Zhang","Lu–M."])]
    cm=colors.LinearSegmentedColormap.from_list("loss_gain",["#ac3842","#efc0bc","#f8f8ed","#b1d6a7","#367945"])
    for i,(title_,keys,labels) in enumerate(groups):
        a=p.ax("h"+str(i));h=b.loc[keys];m=(h[["Now","Later","full_joint","switch_joint","Total"]].div(h.S,axis=0)*100).T.to_numpy()
        im=heatmap(a,m,cm,-10,10)
        a.set(xticks=range(len(keys)),xticklabels=labels,yticks=range(5),yticklabels=["At issue","Later","V − J","S-prefix","S − J"] if i==0 else [])
        for l in a.get_xticklabels():l.set_rotation(48);l.set_ha("right");l.set_rotation_mode("anchor")
        for row,col in np.ndindex(m.shape):
            val=m[row,col];lab=str(round(val)).replace("-","−") if abs(val)>=.5 else ("0" if abs(val)<1e-7 else ("+" if val>0 else "−"))
            a.text(col,row,lab,ha="center",va="center",fontsize=8,color="white" if abs(val)>7.8 else "#17251a")
        a.set_title(title_,fontsize=8.5,pad=3);a.tick_params(length=0,pad=1.3);a.axhline(1.5,color="white",lw=1);a.axhline(3.5,color="white",lw=1)
    cb=p.ax("cb");p.f.colorbar(im,cax=cb,ticks=[-10,0,10]);cb.set_yticklabels(["≤−10","0","≥10"])
    cb.tick_params(labelsize=8,length=2,pad=1);p.note(195,84,"Gain as a percentage of full S MAE",ha="center")
    p.finish()

