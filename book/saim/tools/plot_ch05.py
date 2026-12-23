"""Render both Chapter 5 experiments from their raw CSVs."""
import argparse
from collections import Counter
import csv
from itertools import permutations
from math import isfinite
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, RED, GREY = "#171717", "#A61E3C", "#595959"
plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,
                     "font.size":9, "axes.spines.right":False,
                     "axes.spines.top":False,"axes.linewidth":.6})


def axes(titles):
    fig, panels = plt.subplots(1, 2, figsize=(5.8,2.45))
    fig.subplots_adjust(left=.105,right=.978,top=.822,bottom=.22,wspace=.46)
    for ax, title in zip(panels,titles):
        ax.set_title(title,loc="left",size=9,weight="bold",pad=8)
        ax.tick_params(labelsize=8.3,length=2,pad=3)
        ax.grid(axis="y",color="#B8B8B8",lw=.5,ls=":")
        ax.set_axisbelow(True)
    return fig, panels


def write(fig, path):
    fig.savefig(path, metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def plot_orders(rows,dest):
    expected = {(str(c),"".join(s)) for c in [1,2] for s in permutations("0123")}
    if len(rows)!=48 or {(r["c"],r["order"]) for r in rows}!=expected:
        raise ValueError("Require every order at both capacities.")
    fig, (a,b)=axes(["One slot per expert","Two slots per expert"])
    empty=Counter(int(r["empty"]) for r in rows if r["c"]=="1")
    mass=Counter(round(100*float(r["lost"]),2) for r in rows if r["c"]=="2")
    if set(empty)!={1,2} or set(mass)!={12.75,17.5,20}:
        raise ValueError("Unexpected results. Check the experiment.")
    for ax, counts, xlabel in [(a,empty,"Tokens with neither path"),
                                (b,mass,"Gate mass lost (%)")]:
        labels = sorted(counts)
        for i,x in enumerate(labels):
            h = counts[x]
            ax.bar(i,h,width=.56,edgecolor=RED if i==0 else INK,
                   hatch="///" if i==0 else None,facecolor="none",lw=.9)
            ax.text(i,h+.42,str(h),ha="center",fontsize=8.6)
        ax.set(xticks=range(len(labels)),xticklabels=[f"{x:g}" for x in labels],
               xlabel=xlabel,ylim=(0,16.5),yticks=[0,4,8,12,16],ylabel="Orders")
    write(fig,dest/"orders.pdf")


def plot_shift(rows,dest):
    ts,w,p,s=([float(r[k]) for r in rows] for k in ["t","sigmoid_gate","softmax_gate","slope"])
    if ts!=[n/4 for n in range(-48,49)] or not all(map(isfinite,w+p+s)):
        raise ValueError("Invalid sweep.")
    fig,(a,b)=axes(["First gate","Change per unit shift"])
    a.plot(ts,p,ls="--",lw=1,color=INK)
    a.plot(ts,w,lw=1.35,color=RED)
    a.text(1,.741,"Softmax",fontsize=8.2)
    a.text(-10,.55,"Normalized\nsigmoids",color=RED,fontsize=8.3)
    a.set(ylim=(.475,.783),yticks=[.5,.6,.7])
    b.axhline(0,ls="--",color=INK,lw=1)
    b.plot(ts,s,lw=1.35,color=RED)
    b.set(ylim=(-.067,.006),yticks=[-.06,-.04,-.02,0])
    for ax,values in [(a,w),(b,s)]:
        ax.plot([0],[values[48]],"o",ms=4,mfc="white",mec=RED)
        ax.set(xlabel="Common shift t",xticks=[-12,-6,0,6,12],xlim=(-12.6,12.6))
    write(fig,dest/"shift.pdf")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("dest",type=Path)
    args=parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    for name,func in [("orders",plot_orders),("shift",plot_shift)]:
        with (args.source/(name+".csv")).open() as stream:
            func(list(csv.DictReader(stream)),args.dest)
