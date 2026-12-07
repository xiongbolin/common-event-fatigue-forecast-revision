from native_frame import *

def first():
    p=Plate("Fig01");h=inp("frozen_equal.csv.gz").query("family=='NASA 7079' and unit=='1O-1T'").sort_values("k")
    q=checks().query("unit=='1O-1T'").sort_values("k");r=coupon();a=p.ax("main")
    a.axhspan(r.lo/1000,r.hi/1000,color="#e2e7ef");a.axhline(r["T"]/1000,c="#8392a6",lw=.65,ls=":")
    for col,c,marker,ls in [("refreshed","#2055a4","s","--"),("common","#cc4a45","o","-")]:
        a.plot(h.s/1000,h[col]/1000,ls,marker=marker,c=c,ms=3.3)
    a.scatter(h.s/1000,h.proposal/1000,marker="D",facecolor="none",edgecolor=INK,s=26,lw=.65,zorder=4)
    a.set(xlim=(20,69),ylim=(48,132),xticks=[25,45,65],yticks=[50,75,100,125],ylabel="Issued date (kcycles)")
    a.add_patch(Rectangle((42,55.5),6,10,ec=INK,fc="none",lw=.65))
    z=p.ax("zoom",facecolor="#fcfcfd")
    for col,c,marker,ls in [("refreshed","#2055a4","s","--"),("common","#cc4a45","o","-")]:
        z.plot(h.s/1000,h[col]/1000,ls,marker=marker,c=c,ms=3)
    z.scatter([45],[r.m/1000],marker="D",facecolor="none",edgecolor=INK,s=27,lw=.65)
    z.set(xlim=(42,48),ylim=(55.5,65.5),xticks=[45],yticks=[58,63]);z.tick_params(direction="in",axis="y",pad=-13);z.tick_params(direction="in",axis="x",pad=-10)
    for xyA,xyB in [((1,0),(48,55.5)),((1,1),(48,65.5))]:
        p.f.add_artist(ConnectionPatch(xyA=xyA,coordsA=z.transAxes,xyB=xyB,coordsB=a.transData,color=GRAY,lw=.55,zorder=1))
    p.note(263,47,"1O-1T",fontsize=10.1,weight="bold");p.note(263,73,"45 kcycle revisit",fontsize=8.15)
    for key,pol,c in [("s1","V","#2055a4"),("s2","J","#cc4a45")]:
        b=p.ax(key);b.fill_between(q.s/1000,q[pol+"_low"]/1000,q[pol+"_high"]/1000,color=c,alpha=.21)
        b.plot(q.s/1000,q[pol+"_high"]/1000,color=c,lw=.8);b.plot(q.s/1000,q[pol+"_low"]/1000,color=c,lw=.8)
        b.plot(q.s/1000,q["z"+pol]/1000,"o-",c=c,ms=2.6)
        b.set(xlim=(33,68),ylim=(45,99),xticks=[35,65],yticks=[50,90]);tag(b,pol+" interval")
    b=p.ax("s3");b.axvspan(r.lo/1000,r.hi/1000,color="#e2e7ef")
    t=np.linspace(48,81,241)
    for pol,c,ls in [("V","#2055a4","--"),("J","#cc4a45","-")]:
        b.plot(t,np.abs(t-r["z"+pol]/1000),c=c,ls=ls,lw=1.0)
    b.set(xticks=[50,75],yticks=[0,20],ylim=(0,29));tag(b,"|Error|")
    b=p.ax("s4")
    prices=records("matched_V_prefix").query("head=='full' and fraction==1 and unit=='1O-1T' and k==3").iloc[0]
    b.bar([0,1],np.array([prices.price_V,prices.price_J])/1000,color=["#2055a4","#cc4a45"],width=.51)
    b.axhline(r.B/1000,c=INK,ls=":",lw=.85);b.set(xticks=[0,1],xticklabels=["V","J"],ylim=(0,41),yticks=[0,30]);tag(b,"Price")
    p.key([line("V","#2055a4","s","--"),line("J","#cc4a45","o"),line("Candidate",INK,"D",""),patch("Crossing","#e2e7ef")],8)
    p.note(238,288,"Verified cycle (thousands)",ha="center")
    p.note(143,590,"Crossing (kcycles)",ha="center");p.note(347,590,"B = 23 kcycles",ha="center")
    p.finish()

def inverse():
    p=Plate("Fig02");a=p.ax("band");b=p.ax("rail");g=inp("figure02_profiles.csv")
    s=np.sort(g.verified.unique());s=s[s<=9];lo=np.full_like(s,5);hi=2*s-5
    a.fill_between(s,lo,hi,color="#b5d9ee",alpha=.95);a.plot(s,hi,color="#326fa5",lw=1.5);a.plot(s,lo,color="#326fa5",lw=.8)
    for y,c in [(4,"#b82735"),(7,"#337452"),(9,"#cb841c")]:
        a.plot(s,np.full(len(s),y),ls="--",color=c,lw=1);h=g[g.proposal==y];k=h.earliest.iloc[0]
        if np.isfinite(k):a.scatter(k,y,marker="v",s=32,c=c,edgecolors="white",linewidths=.5,clip_on=False,zorder=5)
    cost=a.inset_axes([.11,.53,.31,.40],zorder=5);cost.set_facecolor("#fbfcfd")
    for m,col in [(4,"#b82735"),(7,"#337452"),(9,"#cb841c")]:
        z=g[(g.proposal==m)&(g.verified<=9)];cost.plot(z.verified,z.required_budget,c=col,lw=.95)
    cost.axhline(1,c=INK,ls=":",lw=.6);cost.set(xticks=[6,9],yticks=[0,3],xlim=(6,9));cost.tick_params(labelsize=8,pad=.9)
    cost.text(.98,.90,"Price / B",ha="right",va="top",transform=cost.transAxes,fontsize=8)
    a.set(xlim=(6,9),ylim=(3.5,13.6),yticks=[4,7,9,13],xticks=[6,7,8,9],ylabel="Candidate date");a.tick_params(labelbottom=False);grid(a)
    for j,(m,c) in enumerate([(7,"#337452"),(9,"#cb841c"),(4,"#b82735")]):
        h=g[g.proposal==m];k=h.earliest.iloc[0];b.hlines(j,6,9,color="#aab2ba",lw=.65,ls=":")
        if np.isfinite(k):
            b.hlines(j,k,9,color=c,lw=1.8);b.scatter(k,j,marker="v",facecolor=c,edgecolor=INK,linewidth=.35,s=36,clip_on=False,zorder=4)
            b.annotate("fits now" if k==6 else "first fits",(k,j),xytext=(7,1),textcoords="offset points",fontsize=8.2,va="bottom",color=c)
        else:b.text(8.9,j+.06,"never admissible",ha="right",color=c)
    b.set(xlim=(6,9),ylim=(2.7,-.75),xticks=[6,7,8,9],yticks=[0,1,2],yticklabels=["m = 7","m = 9","m = 4"],xlabel="Verification cycle, s")
    p.key([patch("Admissible interval","#b5d9ee"),line("Held proposals",GRAY,"","--"),line("Earliest release",INK,"v","")],7);p.finish()

def sharp():
    p=Plate("Fig03");xx=np.linspace(8.8,16.3,501)
    for i,(path,s,name,nums) in enumerate([([10,11],9,"One delay","1 / 1 / 1"),([10,11,10],9,"Opposite moves","1 / 2 / 2"),(list(range(10,16)),14,"Five delays","1 / 1 / 5")]):
        a=p.ax("abc"[i]);mat=np.maximum(0,np.diff(abs(np.array(path)[:,None]-xx),axis=0))
        a.axvspan(s,16.3,color="#eaf2e7");a.axvline(s,c=GRAY,lw=.65,ls=":")
        for y0 in [0,1.3,2.6]:
            a.axhline(y0,color="#b9c0c5",ls=":",lw=.6)
        knots=np.unique(np.r_[9,path,16]);def_cost=lambda knots:np.maximum(0,np.diff(abs(np.array(path)[:,None]-knots),axis=0))
        raw_points=def_cost(knots)
        for j,vec in enumerate(mat[:-1]):
            a.plot(xx,.86*vec,color="#5b9355",ls=["-","--",":","-."][j%4],lw=.9)
            a.plot(knots,.86*raw_points[j],"o",color="#5b9355",ms=2.5,mfc="white",mew=.65)
        if len(mat)==1:a.plot(xx,np.zeros_like(xx),color="#5b9355",ls=":",lw=.75)
        a.plot(xx,1.3+.86*mat[-1],c="#d18034",lw=1.1)
        a.plot(knots,1.3+.86*raw_points[-1],"o",ms=3,c="#d18034",mfc="white",mew=.7)
        a.plot(xx[xx>=s],2.6+.86*mat[:,xx>=s].sum(axis=0),c="#416aa5",lw=1.4)
        valid=knots>=s;a.plot(knots[valid],2.6+.86*raw_points.sum(axis=0)[valid],"o",ms=3.2,c="#416aa5")
        a.set(xlim=(8.8,16.3),ylim=(-.14,3.65),xticks=[9,12,15],yticks=[.32,1.62,2.92],yticklabels=["Prior","Last","Sum"])
        a.set_axisbelow(True);a.grid(axis="x",lw=.4,ls=":",c="#c5cbd1")
        if i:a.tick_params(labelleft=False)
        title(a,"("+chr(97+i)+")  "+name);a.set_xlabel("Crossing cycle");p.note([66,199,332][i],110,"J / V / S     "+nums,ha="center",weight="bold")
    p.key([line("Shared total","#416aa5","o"),line("Last move","#d18034","o"),line("Earlier moves","#5b9355","o"),patch("Surviving crossings","#eaf2e7")],6);p.finish()

def interior():
    p=Plate("Fig04");d=inp("R7_04_profiles.csv");heat=[];cmap=plt.get_cmap("RdYlBu_r")
    for i,(_,g) in enumerate(d.groupby("panel")):
        a=p.ax("p"+str(i));x=g.y/1000;v=g.outer;idx=v.idxmax()
        a.fill_between(x,0,g.past,color="#c7d8e8");a.fill_between(x,g.past,v,color="#f5d6af")
        a.plot(x,g.past,c="#4980ad",lw=.85);a.plot(x,g.exact,c="#5d9561",lw=.85,ls="-.");a.plot(x,v,c="#b9593c")
        a.axhline(1,c=INK,lw=.65,ls=":");a.plot(x.loc[idx],v.loc[idx],"o",c="#9a3541",ms=3)
        a.set(ylim=(-.01,1.47),yticks=[0,1]);a.xaxis.set_major_locator(ticker.MaxNLocator(2));title(a,chr(65+i)+"  "+("CT01" if i<4 else "T11B05DEM01")+"  #"+str(g.k.iloc[0]))
        heat.append([v.iloc[0],v.max(),v.iloc[-1]])
    b=p.ax("hm");im=heatmap(b,heat,cmap,.5,1.3)
    b.set(xticks=[0,1,2],xticklabels=["L","Peak","R"],yticks=range(5),yticklabels=list("ABCDE"));b.tick_params(length=0);title(b,"F  Charge / B")
    for i,j in np.ndindex((5,3)):
        val=heat[i][j];b.text(j,i,f"{val:.2f}".lstrip("0"),ha="center",va="center",fontsize=8,color="white" if val>1.16 or val<.66 else INK)
    c=p.ax("cb");p.f.colorbar(im,cax=c,ticks=[.5,1,1.3]);c.tick_params(labelsize=8)
    p.key([line("Prior","#4980ad"),line("Exact","#5d9561","","-."),line("Endpoint","#b9593c"),line("B",INK,"",":")],5)
    p.note(122,268,"Possible crossing (thousand cycles)",ha="center")
    p.finish()

def interface():
    p=Plate("Fig05");r=coupon();m=records("reconstructed_proposals").query("unit=='1O-1T' and family=='NASA 7079' and s==45000").iloc[0]
    s=p.spec["anchors"];p.node("input","Observed\ntransits","#edf4f4",weight="bold")
    p.node("linear","Clock","#f5c8c4",rotation=90)
    p.node("encoder","","#f4e9df");p.note(71,26,"Context",ha="center",weight="bold")
    for y,txt,fc in [(34,"Donor fleet","#f4e8ab"),(47,"Last secant","#dbe7f3"),(60,"Curvature","#d9e4f0"),(73,"Past error","#e2e9d5")]:
        p.rect([57,y,86,y+8],fc,edge="#9a9b9c",rounded=True);p.note(71.5,y+4,txt,ha="center",fontsize=8.0,zorder=5)
    p.node("latent","Fixed\nV prefix","#e4eced",weight="bold")
    p.node("decoder","","#dce9f6",ec="#8198b1");p.rect([137,11,195,92],"none","#788a99",lw=.55,rounded=True,linestyle=":");p.note(177,6,"Frozen candidate streams",ha="center",weight="bold")
    for fr,to in [((26,49),(36,49)),((43,49),(54,49)),((89,49),(97,49)),((128,49),(134,49))]:p.arrow(*fr,*to)
    vals=[];cols=["#efdf9e","#badca8","#ccb5d7"]
    for i,(head,headname,legend) in enumerate(zip(HEADS,HN,["fleet · secant · slope · error","fleet · secant · error","fleet · secant"])):
        key="row"+str(i);y=[24,51,78][i];p.node(key,"",cols[i]);p.note(165,y-5.2,headname,ha="center",weight="bold")
        active=([1,1,1,1],[1,1,0,1],[1,1,0,0])[i]
        for k,(token,on) in enumerate(zip(["T","F","K","E"],active)):
            left=143+k*11
            if k<3:p.arrow(left+6,y+3.7,left+11,y+3.7,arrowstyle="-",zorder=4)
            p.rect([left,y+.4,left+6.4,y+7.2],"#fffffa" if on else cols[i],edge="#566573" if on else "#a3a8a9",rounded=True,zorder=4,linestyle="-" if on else ":")
            p.note(left+3.2,y+3.8,token if on else "·",ha="center",fontsize=8,zorder=6)
        p.node("out"+str(i),"Clip", "#b7cde6",weight="bold");p.arrow(193,y,201,y);p.arrow(219,y,226,y)
        a=p.ax("strip"+str(i));v=float(m[head])/1000;u=np.clip(v,r.V_low/1000,r.V_high/1000);j=np.clip(v,r.J_low/1000,r.J_high/1000)
        a.plot([u,j],[.3,.7],c=GRAY,lw=.7);a.plot(u,.3,"s",color=ORANGE,ms=3.6);a.plot(j,.7,"o",color=BLUE,ms=3.5);a.plot(v,.7,"D",mfc="none",mec=INK,ms=5.3)
        a.set(xlim=(52,73),ylim=(-.2,1.2),xticks=[55,70] if i==2 else [],yticks=[]);noframe(a)
    p.note(176,97,"Same history at 45,000 cycles",ha="center");p.note(118,109,"T   Transit       F   Donor fleet       K   Curvature       E   Completed-transit error",ha="center")
    p.key([line("Raw candidate",INK,"D",""),line("V release",ORANGE,"s",""),line("J release",BLUE,"o","")],p.H-9)
    p.note(235,98,"kcycles",ha="center");p.finish()

def samples():
    p=Plate("Fig06");d=inp("raw_four_faces.csv").query("complete");s=read("steel_target_crosswalk.csv").query("family=='A572'")
    a=p.ax("large0");colors={"7075-T6":BLUE,"2024-T351":ORANGE}
    for u,h in d.groupby("unit"):
        a.plot(h.cycles/1000,h.mean_extension-h.mean_extension.iloc[0],c=colors[h.alloy.iloc[0]],lw=1)
    a.axhline(6,c=INK,ls=":",lw=.7);sparse(a);a.set_ylabel("Growth (mm)");tag(a,"A   Langley");a.text(.97,.06,"kcycles",transform=a.transAxes,ha="right",va="bottom",fontsize=8)
    b=p.ax("large1")
    for i,r in enumerate(s.itertuples()):
        co=BLUE if i<3 else ORANGE;b.plot([r.a0_mm,r.target_mm],[i,i],c=co,lw=1);b.plot(r.a0_mm,i,"o",c=co,ms=3);b.plot(r.target_mm,i,"s",mfc="white",mec=co,ms=3.5)
    b.set(yticks=[0,3,7],yticklabels=["01","04","08"],ylim=(8.3,-1.7),xticks=[15,18,21],xlabel="Crack length (mm)",ylabel="MB sheet");tag(b,"B   A572");grid(b,"x")
    c=p.ax("large2");raw=[l for l in (R/"inputs/7079_acquisitions.txt").read_text().splitlines() if l and not l.startswith("#")]
    bracket=sum(max(v)>=v[0]+.25-1e-9 for v in [[float(k.split(":")[1]) for k in l.split("|")[-1].split()] for l in raw])
    obs=inp("frozen_equal.csv.gz").query("family=='NASA 7079' and k>1")
    counts=[len(raw),bracket,obs.loc[obs.eligible,"unit"].nunique(),obs.loc[obs.eligible&obs.late,"unit"].nunique()]
    assert counts==[71,70,45,39]
    c.bar(range(4),counts,color=[BLUE,"#679aca",ORANGE,"#eeac69"],width=.62)
    for i,v in enumerate(counts):c.text(i,v-2,str(v),ha="center",va="top",fontsize=8.1,color="white" if i<2 else INK,weight="bold")
    c.set(ylim=(0,98),yticks=[0,40,80],xticks=range(4),xticklabels=["Raw","Bracket","Revisit","Final fifth"],ylabel="Specimens");grid(c);tag(c,"C   7079")
    for i,(u,h) in enumerate(d.groupby("unit")):
        ax=p.ax("s%d%d"%divmod(i,2));x=h.cycles/1000
        for j,(k,col) in enumerate(zip(["front_left","front_right","back_left","back_right"],["#99b9db","#c6a1c8","#ecc38b","#9bc5b0"])):
            ax.plot(x,h[k],c=col,lw=.85,ls=["-","--","-.",":"][j],marker=["o","s","^","D"][j],mfc="none",ms=2.3,mew=.5,markevery=(2*j,max(6,len(h)//12)))
        ax.plot(x,h.mean_extension,c=colors[h.alloy.iloc[0]],lw=1.25);sparse(ax,2,2);tag(ax,u)
        if i>=4:ax.set_xlabel("kcycles")
    p.key([line("7075-T6",BLUE),line("2024-T351",ORANGE),line("Four face readings","#a299b3","","--")],5)
    p.finish()

