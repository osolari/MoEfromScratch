"""Generate three vector figures from the saved Chapter 7 study."""
import argparse
import csv
from pathlib import Path
from math import isfinite
from plot_ch05 import INK, RED, GREY, axes, write, plt


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def shift(rows, dest):
    d = [float(r["shift"]) for r in rows]
    if d != [k/8 for k in range(-32,33)]:
        raise ValueError("Require 65 shifts in order")
    fig,(a,b) = axes(["One row, two weights","Partition penalty"])
    for ax in (a,b):
        ax.set(xlim=(-4,4),xticks=[-4,-2,0,2,4],xlabel="Common shift")
    for name,color,style,mark in [("gate0",RED,"-","o"),("p0",INK,"--","s")]:
        a.plot(d,[float(r[name]) for r in rows],color=color,lw=1.3,
               ls=style,marker=mark,mfc='white',ms=3,markevery=8)
    a.set(ylim=(.454,.69),yticks=[.5,.55,.6,.65],ylabel="Weight on expert 0")
    a.text(-3.85,.574,"Selected gate",color=RED,fontsize=8.1)
    a.text(-3.85,.466,"Full softmax",color=INK,fontsize=8.1)
    b.plot(d,[float(r["z"]) for r in rows],color=INK,lw=1.25)
    b.plot(0,0,'o',mfc='white',mec=RED,ms=4.5,mew=1.3)
    b.set(ylim=(-.8,17),yticks=[0,4,8,12,16],ylabel="z-loss")
    b.text(0,8.8,"Same loss",ha="center",fontsize=8.2)
    b.plot([-2,2],[4,4],ls=":",lw=1,color=RED,marker="o",ms=3.5,mfc="white")
    write(fig,dest/"shift.pdf")


def series(data,run,split,key):
    rows = [r for r in data if r['run']==run and r['split']==split]
    if [int(r['step']) for r in rows] != list(range(21)):
        raise ValueError(f"Need 21 ordered records for {run} on {split}")
    y = [float(r[key]) for r in rows]
    if not all(map(isfinite,y)):
        raise ValueError(f"Nonfinite {key}")
    return y


def dashboard(data,dest):
    fig,panels=plt.subplots(2,2,figsize=(5.8,4.05))
    fig.subplots_adjust(left=.115,right=.983,top=.913,bottom=.125,
                        wspace=.38,hspace=.58)
    keys = [('lm','Task loss','Nats per target'),('dropped','Rejected requests','Count out of 256'),
            ('z','z-loss','Mean square'),('max_abs','Largest absolute logit','Magnitude')]
    for i,(key,title,unit) in enumerate(keys):
        ax=panels.flat[i]
        ax.set_title(title,loc="left",weight="bold",fontsize=9,pad=6)
        ax.grid(axis="y",color="#B8B8B8",lw=.5,ls=":")
        ax.tick_params(labelsize=8,length=2,pad=2)
        ax.set(xlim=(-.35,20.35),xticks=range(0,21,5),ylabel=unit)
        if i>1:
            ax.set_xlabel("Updates completed")
        v = series(data,'both','train',key)
        if key=='lm':
            v = [(x-v[0])*1e4 for x in v]
            ax.set_ylabel(r"Change ($10^{-4}$ nats)")
            ax.axhline(0,ls="--",color=GREY,lw=.75)
        if key=='dropped':
            ax.set(yticks=range(31,35),ylim=(30.7,34.3))
        ax.plot(range(21),v,color=RED if i<2 else INK,lw=1.1,
                marker='o',ms=2.7,mfc='white',drawstyle="steps-post" if i==1 else "default")
    write(fig,dest/"dashboard.pdf")


def comparison(data,dest):
    fig,(a,b)=axes(["Prediction cost","Capacity failures"])
    fig.subplots_adjust(top=.743,left=.103,right=.985,wspace=.39)
    for name,color,style,shape,label in (
            ('task',INK,'--','s','Task only'),('balance',GREY,':','^','With balance'),
            ('both',RED,'-','o','With both')):
        v=series(data,name,'valid','lm')
        for ax,y in [(a,[1e3*(x-v[0]) for x in v]),(b,series(data,name,'valid','dropped'))]:
            ax.plot(range(21),y,ls=style,lw=1.4,color=color,marker=shape,
                    ms=3.5,mfc='white',markevery=4,label=label,
                    drawstyle="steps-post" if ax is b else 'default')
            ax.set(xlim=(-.4,20.4),xticks=range(0,21,5),xlabel='Updates completed')
    a.set(ylim=(-.09,1.58),yticks=[0,.5,1,1.5],ylabel=r"Change ($10^{-3}$ nats)")
    b.set(ylim=(35.75,38.25),yticks=[36,37,38],ylabel="Count out of 256")
    fig.legend(*a.get_legend_handles_labels(),frameon=False,ncol=3,
               loc='upper center',fontsize=8.5,bbox_to_anchor=(.52,1.03))
    write(fig,dest/"training.pdf")


def plot_c032(report, folder):
    """Expose the conditional contrasts in the complete validation factorial."""
    fig, panels = axes(["Validation loss", "Rejected requests"])
    for ax, key, ylabel in zip(panels, ["lm", "dropped"],
                                ["Nats per target", "Count out of 256"], strict=True):
        for ids, label, fmt, color in [(("task", "zonly"), "0", "o-", INK),
                                        (("balance", "both"), "0.1", "s--", RED)]:
            ax.plot([0, 1], [report["endpoints"][i][key] for i in ids], fmt,
                    color=color, lw=1.2, ms=5, mfc="white", label=label)
        ax.set(xticks=[0, 1], xticklabels=["0", ".01"], xlabel="Partition weight",
               ylabel=ylabel, xlim=(-.2, 1.2))
    panels[0].ticklabel_format(axis="y", useOffset=False)
    panels[1].set(yticks=[36, 37, 38], ylim=(35.7, 38.3))
    fig.subplots_adjust(top=.75, left=.138, wspace=.55)
    fig.legend(*panels[0].get_legend_handles_labels(), title=None, frameon=False, ncol=2,
               loc="upper right", bbox_to_anchor=(.98, 1.02), fontsize=8)
    fig.text(.65, .943, "Balance weight", ha="right", fontsize=8)
    write(fig, folder/"ch07-objectives.pdf")



if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--training",type=Path)
    args=parser.parse_args()
    training=read(args.training or args.source/"training.csv")
    if len(training)!=126:
        raise ValueError("Expected 126 training and validation records")
    args.destination.mkdir(parents=True,exist_ok=False)
    shift(read(args.source/"shift.csv"),args.destination)
    dashboard(training,args.destination)
    comparison(training,args.destination)
    print("Wrote shift.pdf, dashboard.pdf and training.pdf")
