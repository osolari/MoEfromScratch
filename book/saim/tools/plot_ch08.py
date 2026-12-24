"""Plot the measured Chapter 8 split, swap and label-shuffle controls."""
import argparse
import csv
from math import fsum, isfinite
from pathlib import Path
from statistics import median
from compare_split import load, effect, influence
from plot_ch05 import INK, RED, GREY, axes, write, plt
from matplotlib.patches import Rectangle


def read(file,header,n):
    with file.open(newline="") as stream:
        reader=csv.reader(stream)
        if next(reader)!=header:
            raise ValueError(header)
        rows=[tuple(map(float,row)) for row in reader]
    if len(rows)!=n or any(len(row)!=2 or not all(map(isfinite,row)) for row in rows):
        raise ValueError(file)
    return zip(*rows)


def usage(data,folder,out):
    counts=[[0]*4 for _ in range(3)]
    for row in data:
        for key in ("first","second"):
            counts[row["category"]][row[key]] += 1
    total=list(map(sum,zip(*counts)))
    tv=fsum(abs(x-sum(row)*m/256) for row in counts for x,m in zip(row,total))/512
    index,values=read(folder/"shuffle.csv",["index","tv"],1000)
    if list(index)!=list(range(1000)) or abs(tv-values[0])>1e-12:
        raise ValueError("Usage and shuffle totals disagree")
    fig,(a,b)=axes(["Request shares by input","Within-window shuffle"])
    fig.subplots_adjust(left=.127,right=.973,wspace=.40,bottom=.235)
    a.set(xlim=(0,4),ylim=(4,0),xticks=[.5,1.5,2.5,3.5],
          xticklabels=list("0123"),xlabel="Routed expert",
          yticks=[.5,1.5,2.5,3.5],yticklabels=["Space","Vowel","Other","All"])
    a.grid(False)
    a.tick_params(length=0)
    for sp in a.spines.values():
        sp.set_visible(False)
    for i,row in enumerate(counts+[total]):
        for j,x in enumerate(row):
            p=x/sum(row)
            a.add_patch(Rectangle((j+.01,i+.01),.98,.98,fc=str(1-.70*p),ec="white"))
            a.text(j+.5,i+.5,f"{p:.2f}",ha="center",va="center",fontsize=8)
    a.add_patch(Rectangle((1.02,.03),.96,.94,fc="none",ec=RED,lw=1.15))
    a.axhline(3,color=INK,lw=.6)
    b.hist(values[1:],bins=[i/100 for i in range(18)],color="white",ec=GREY,lw=.9)
    b.axvline(tv,color=RED,lw=1.3)
    b.text(tv-.005,.89,"Observed",ha="right",color=RED,fontsize=8,transform=b.get_xaxis_transform())
    b.set(xlim=(0,.185),xticks=[0,.05,.10,.15],xlabel="Weighted TV",ylabel="Shuffles")
    write(fig,out/"usage.pdf")


def windows(data,out):
    fig,panels=axes(["One window at a time","Leave one window out"])
    for i,(ax,d) in enumerate(zip(panels,zip(*influence(data)))):
        ax.axhline(0,color=INK,lw=.7)
        for j,value in enumerate(d):
            c=RED if j==6 else INK
            ax.plot([j,j],[0,1000*value],lw=1.1,color=c)
            ax.plot(j,1000*value,marker="s" if j==6 else "o",ms=4,mfc="white",mec=c)
        ax.set(xticks=range(8),xlim=(-.55,7.55),xlabel="Omitted window" if i else "Window",
               ylabel=r"Loss gap ($10^{-3}$ nats)")
        if i:
            ax.axhline(1000*effect(data),ls="--",color=GREY,lw=.85)
            ax.text(5.15,1.35,"All eight",fontsize=8,color=GREY,bbox=dict(fc="white",ec="none",pad=0.6))
            ax.set_ylim(-1.1,3.45)
        else:
            ax.set_ylim(-6,23)
    write(fig,out/"windows.pdf")


def sweep(data,folder,out):
    t,loss=read(folder/"sweep.csv",["t","nll"],17)
    if t!=tuple(i/8 for i in range(-8,9)):
        raise ValueError("Expected 17 gate settings")
    for i,mode in [(0,"swapped"),(8,"equal"),(16,"both")]:
        if abs(fsum(r[mode] for r in data)/128-loss[i])>1e-9:
            raise ValueError(mode)
    fig,(a,b)=axes(["Removing whole paths","Moving the gates"])
    for j,k in enumerate(["both","shared","routed","neither"]):
        val=fsum(r[k] for r in data)/128
        a.plot([.25,val],[j,j],color="#B8B8B8",lw=.85)
        a.plot(val,j,"o",mec=RED if j==0 else INK,ms=5,mfc="white")
    fig.subplots_adjust(left=.134,wspace=.48)
    a.set(yticks=range(4),yticklabels=["Both","Shared","Routed","Neither"],
          xlim=(.25,.47),ylim=(3.45,-.45),xlabel="Nats per target")
    b.plot(t,[(v-loss[8])*1000 for v in loss],color=INK,marker="o",mfc="white",ms=3,lw=1)
    b.axhline(0,lw=.65,color=GREY,ls="--")
    b.plot(0,0,marker="s",mec=RED,mfc="white",ms=5)
    b.text(-.02,.23,"Dense",color=RED,ha="right",fontsize=8)
    b.text(-.99,-.30,"Swap",ha="left",fontsize=8)
    b.text(.99,.44,"Both",ha="right",fontsize=8)
    b.set(xticks=[-1,-.5,0,.5,1],xlabel=r"Gate setting $t$",ylabel=r"Change ($10^{-3}$ nats)")
    write(fig,out/"sweep.pdf")


def plot_c032(report, folder):
    """Compare ID labels with functions, then expose sensitivity to panel choice."""
    fig, (a, b) = axes(["Panel incidence", "Ordinary minus swap"])
    groups = report["groups"]
    counts = groups["panel"]["incidence"]
    tv = [counts[k]["tv"] for k in ["id", "pair", "family"]]
    for i, value in enumerate(tv):
        a.bar(i, value, width=.64, color="white", ec=INK, hatch="///")
        a.text(i, value+.008, f"{value:.3f}", ha="center", size=8)
    a.set(xticks=[0, 1, 2], xticklabels=["ID", "Pair", "Family"], ylim=(0, .30),
          ylabel="Total variation", xlabel="Grouping of requests")
    gaps = [groups[k]["gap"]*1000 for k in ("panel", "all", "seen", "absent")]
    b.axvline(0, color=GREY, lw=.7)
    b.hlines(range(4), 0, gaps, color=INK, lw=.8)
    b.plot(gaps, range(4), "o", ms=5, color=RED, mfc="white")
    b.set(yticks=range(4), yticklabels=["Panel", "All", "Match", "Miss"], ylim=(3.5, -.5),
          xlim=(-.08, 2.4), xlabel="Nats per target × 1,000")
    write(fig, folder/"ch08-functions.pdf")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--decoder",type=Path)
    a=p.parse_args()
    data=load(a.decoder or a.folder/"decoder.csv")
    a.output.mkdir(parents=True,exist_ok=False)
    usage(data,a.folder,a.output)
    windows(data,a.output)
    sweep(data,a.folder,a.output)
    print("Wrote usage.pdf, windows.pdf and sweep.pdf")
