"""Render the original study and the C032 rotation comparison separately."""
from pathlib import Path
import argparse
from math import fsum
import matplotlib.pyplot as plt
from compare_study import check
from plot_ch05 import RED, INK, GREY, write


def panels(titles,h=2.62,wspace=.42):
    fig,axs = plt.subplots(1,2,figsize=(5.8,h))
    fig.subplots_adjust(left=.104,right=.976,bottom=.206,top=.815,wspace=wspace)
    for a,title in zip(axs,titles):
        a.set_title(title,loc="left",pad=8,size=9.3,weight="bold")
        a.tick_params(length=2,labelsize=8.1)
        a.set_axisbelow(True)
    return fig,axs


def series(ax,x,y,label,color,marker,style):
    ax.plot(x,y,color=color,lw=1.1,ms=4.2,marker=marker,ls=style,
            mfc="white",mew=.9,label=label)


def loss(data,dest):
    fig,axes = plt.subplots(2,2,figsize=(5.8,4.06))
    fig.subplots_adjust(left=.09,right=.97,bottom=.16,top=.88,hspace=.6,wspace=.31)
    steps = [0,12,24,36,48]
    for a,field,title in zip(axes.flat,["lm","drop","peak","entropy"],
                ["Loss in nats per target","Rejected requests (%)","Peak / mean demand",
                 "Normalized entropy"]):
        a.set_title(title,loc="left",pad=6,size=9,weight="bold")
        a.set(xticks=steps,xlim=(-2,50))
        a.tick_params(labelsize=8.1,length=2)
        a.grid(axis="y",lw=.55,color="#B8B8B8",ls=":")
        for label,color,marker,ls in [("Shared",INK,"o","--"),("Bias",RED,"s","-")]:
            v = [data[label.lower(),17,t][field] for t in steps]
            series(a,steps,[q*(100 if field=="drop" else 1) for q in v],label,color,marker,ls)
    axes[0,0].set(yticks=[1,2,3,4],ylim=(.9,4.06))
    axes[0,1].set(yticks=[0,10,20],ylim=(-1,25))
    axes[1,0].set(yticks=[1,1.2,1.4],ylim=(.97,1.54))
    axes[1,1].set(yticks=[.94,.96,.98,1.],ylim=(.93,1.006))
    for ax in axes[1]:
        ax.set_xlabel("Completed updates",fontsize=8.3)
    axes[0,0].legend(frameon=False,loc="upper right",fontsize=8,handlelength=1.4)
    write(fig,dest/"loss.pdf")


def contrasts(m,data,dest):
    fig,(a,b) = panels(["Validation loss","Rejected requests"],h=2.98,wspace=.25)
    fig.subplots_adjust(left=.124,right=.98,top=.84)
    for i,arm in enumerate(m["arms"]):
        name = arm["name"]
        for ax,field,k in [(a,"lm",1),(b,"drop",100)]:
            if field=="drop" and not i:
                ax.text(15,i,"No router",ha="center",va="center",size=8,color=GREY)
                continue
            vals = [data[name,s,48][field]*k for s in m["seeds"]]
            ax.plot([min(vals),max(vals)],[i,i],c="#B8B8B8",lw=.65)
            ax.scatter(vals,[i+(j-2)*.089 for j in range(5)],s=12,
                       edgecolors=INK,linewidth=.7,facecolors="white",zorder=3)
            ax.scatter([fsum(vals)/len(vals)],[i],s=19,marker="D",color=RED,zorder=4)
    for ax in a,b:
        ax.set(ylim=(6.48,-.56))
        ax.grid(axis="x",lw=.5,ls=":",color="#B8B8B8")
        ax.tick_params(axis="y",length=0)
    a.set(yticks=range(7),yticklabels=[x["name"].capitalize() for x in m["arms"]],
          xlim=(1.03,1.50),xticks=[1.1,1.2,1.3,1.4],xlabel="Nats per target")
    b.set(xlim=(-1,31),xticks=[0,10,20,30],yticks=[],xlabel="Percent of requests")
    write(fig,dest/"contrasts.pdf")


def usage(traces,valid,dest):
    fig,axes = panels(["Before training","After 48 updates"],h=2.68,wspace=.44)
    fig.subplots_adjust(left=.1,right=.98,bottom=.23,top=.78)
    for ax,t in zip(axes,(0,48)):
        r, = [r for r in traces if r["arm"]=="bias" and r["seed"]==17 and r["step"]==t]
        letters = "fdch"
        for j,ch in enumerate(letters):
            inds = [12*i+9 for i in range(16) if valid[13*i+9]==ord(ch)-ord("a")+3]
            assert len(inds)==4
            for e in range(4):
                v = sum(e in r["ids"][i] for i in inds)
                ax.text(e,j-.055,str(v),color=INK,size=9,va="center",ha="center")
                ax.plot([e-.34,e+.34],[j+.266]*2,color="#D6D6D6",lw=.8)
                if v:
                    ax.plot([e-.34,e-.34+.68*v/4],[j+.266]*2,color=RED,lw=1.6,
                            solid_capstyle="butt")
        for i in range(5):
            ax.axhline(i-.5,color="#B8B8B8",lw=.5)
            ax.axvline(i-.5,color="#B8B8B8",lw=.5)
        ax.set(xlim=(-.5,3.5),ylim=(3.5,-.5),xticks=range(4),yticks=range(4),
               yticklabels=["fox","dog","cat","hen"],xlabel="Requested expert ID")
        ax.tick_params(length=0,pad=4)
        for s in ax.spines.values():
            s.set_visible(False)
    write(fig,dest/"usage.pdf")


def capacity(rows,dest):
    fig,(a,b) = panels(["Routed slots per batch","Loss change from quota 6"],wspace=.43)
    caps = [3,6,9,12]
    groups = [[r for r in rows if r["capacity"]==c] for c in caps]
    used = [384-fsum(r["rejected"] for r in group)/5 for group in groups]
    series(a,caps,[16*4*c for c in caps],"Packed",GREY,"^","--")
    series(a,caps,used,"Served",RED,"s","-")
    a.legend(loc="upper left",fontsize=8,frameon=False,handlelength=1.3)
    a.set(ylim=(-20,825),yticks=[0,192,384,576,768])
    b.axhline(0,color=INK,lw=.65)
    for col in zip(*groups):
        assert len({r["seed"] for r in col})==1
        b.plot(caps,[1000*(r["lm"]-col[1]["lm"]) for r in col],c="#989898",lw=.78,
               marker="o",mfc="white",ms=3)
    avgs = [fsum(r["lm"] for r in group)/5 for group in groups]
    series(b,caps,[1000*(v-avgs[1]) for v in avgs],"Mean",RED,"s","-")
    b.set_ylabel(r"$10^{-3}$ nats per target",size=8.4)
    for ax in a,b:
        ax.set(xticks=caps,xlim=(2.5,12.5),xlabel="Quota per expert")
        ax.grid(axis="y",lw=.55,ls=":",color="#B8B8B8")
    write(fig,dest/"capacity.pdf")


def rotations(src, dest):
    """Plot every fold-averaged contrast with the same seed order in both panels."""
    import csv
    import json
    from statistics import mean

    info = json.loads((src/"summary.json").read_text())
    seeds = info["seed_order"]
    with (src/"seed_effects.csv").open() as f:
        data = [r for r in csv.DictReader(f) if r["treatment"]=="bias" and
                r["reference"]=="shared" and r["cap"]=="6"]
    fig, axes = plt.subplots(1, 2, figsize=(5.8,3.38))
    fig.subplots_adjust(left=.085, right=.963, top=.86, bottom=.19, wspace=.26)
    for j, (metric, scale, title, unit) in enumerate([
            ("drop",100,"Rejected requests","Percentage points"),
            ("nll",1000,"Validation loss","Thousandths of a nat per target")]):
        ax = axes[j]
        rows = [r for r in data if r["metric"]==metric]
        x = [float(r["difference"]) for r in rows]
        if len(set(seeds))!=12 or [int(r["seed"]) for r in rows]!=seeds or x!=info["primary"][metric]["seeds"]:
            raise ValueError("Invalid rotation contrasts")
        x = [v*scale for v in x]
        y = range(len(seeds))
        ax.set_title(title, loc="left", pad=9, weight="bold", size=9.3)
        ax.set_xlabel(unit, fontsize=8.1)
        ax.axvline(0,lw=.75,color=INK)
        ax.hlines(y,0,x,color="#959595",linewidth=.85)
        ax.plot(x,y,"o",ms=4,markeredgecolor=INK,markerfacecolor="white",mew=.85)
        lo, hi = (v*scale for v in info["primary"][metric]["interval"])
        ax.hlines(12.5,lo,hi,color=RED,lw=1.6)
        ax.plot(mean(x),12.5,"D",ms=4,color=RED)
        ax.set_yticks([*y,12.5],[*map(str,seeds),"Mean"] if not j else [])
        ax.set_ylim(13.25,-.65)
        ax.set_xlim((-17,1) if not j else (-20,36))
        ax.set_xticks([-15,-10,-5,0] if not j else [-20,-10,0,10,20,30])
        ax.tick_params(labelsize=8, length=2)
        ax.tick_params(axis="y",length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y",lw=.4,ls=":",color="#C4C4C4")
        ax.set_axisbelow(True)
    dest.mkdir(parents=True,exist_ok=True)
    write(fig,dest/"rotations.pdf")


def main(src,dest):
    m,runs,traces,sweep = check(src)
    data = {(r["arm"],r["seed"],r["step"]):r for r in runs if r["split"]=="valid"}
    dest.mkdir(parents=True,exist_ok=False)
    loss(data,dest)
    contrasts(m,data,dest)
    usage(traces,(src/"valid.bin").read_bytes(),dest)
    capacity(sweep,dest)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path)
    p.add_argument("--rotations",action="store_true")
    args = p.parse_args()
    (rotations if args.rotations else main)(args.source,args.destination)
