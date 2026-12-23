"""Render the measured Chapter 10 records as vector figures."""
import argparse
import csv
from math import isfinite
from pathlib import Path
from compare_model import check,load
from plot_ch05 import INK, RED, GREY, axes, write


def read(path,names):
    with path.open(newline="") as f:
        rows = csv.DictReader(f)
        check(rows.fieldnames==names.split(),path.name)
        data = list(rows)
    for r in data:
        check(None not in r and None not in r.values(),path.name)
        for k in r:
            if k!="mode":
                r[k] = float(r[k])
                check(isfinite(r[k]),k)
    return data


def line(ax,x,y,label,ink=INK,marker="o",style="-"):
    ax.plot(x,y,lw=1.,ms=4.4,mew=.9,marker=marker,color=ink,mfc="white",
            ls=style,label=label,clip_on=False)


def key(ax,where="best"):
    ax.legend(loc=where,fontsize=7.7,frameon=True,facecolor="white",edgecolor="none",
              framealpha=1.,handlelength=1.7,handletextpad=.55,borderpad=.3)


def training(data,dest):
    fig,(a,b) = axes(["Next-character loss","Requests by expert"])
    fig.subplots_adjust(left=.1,right=.98,wspace=.38)
    for i,args in enumerate([("Dense",GREY,"^","--"),("Aux",INK,"o"),("Bias",RED,"s",":")]):
        line(a,range(3),[r["lm"] for r in data[3*i:3*i+3]],*args)
    a.set(xlim=(-.12,2.12),xticks=range(3),xlabel="Completed steps",ylabel="Nats per target",
          ylim=(1.4,3.8),yticks=[1.5,2.,2.5,3.,3.5])
    key(a,"upper right")
    b.axhline(8,ls=":",color=GREY,lw=.95)
    for i,args in enumerate([("Start",GREY,"^","--"),("Step 1",INK,"o"),("Step 2",RED,"s",":")]):
        line(b,[j+(i-1)*.14 for j in range(4)],[data[6+i][f"m{j}"] for j in range(4)],*args[:3],style="none")
    b.set(xlim=(-.3,3.3),ylim=(2,16),yticks=[2,5,8,11,14],xticks=range(4),
          xlabel="Expert ID",ylabel="Requests")
    key(b,"upper right")
    write(fig,dest/"training.pdf")


def causality(data,dest):
    modes = ("correct","lookahead","last_first")
    check([(r["mode"],r["position"]) for r in data]==[(k,i) for k in modes for i in range(8)],"Prefix order")
    fig,panels = axes(["Unmasked attention","Reversed admission"])
    fig.subplots_adjust(left=.118,right=.979,wspace=.24)
    for i,ax in enumerate(panels):
        ax.axvline(3.5,color=GREY,lw=.85,ls=":")
        for mode,args in [(modes[i+1],("Fault",RED,"s","--")),("correct",("Correct",INK,"o"))]:
            y = [r["maximum"] for r in data if r["mode"]==mode]
            check(min(y)>=0 and (max(y[:4])==0)==(mode=="correct"),"Prefix control")
            line(ax,range(8),y,*args)
        ax.set(xlim=(-.3,7.3),xticks=range(8),ylim=(-.1,1.95),yticks=[0,.5,1.,1.5],
               xlabel="Input position")
    panels[0].set_ylabel("Max. logit change")
    key(panels[1],"upper left")
    write(fig,dest/"causality.pdf")


def work(data,dest):
    check([r["capacity"] for r in data]==[1,2,3,4,5,6,7,8,16,32],"Quota grid")
    for r in data:
        check(r["admitted"]+r["dropped"]==32 and r["admitted"]+r["empty"]==
              r["slots"]==8*r["capacity"] and min(r.values())>=0,"Accounting")
    fig,(a,b) = axes(["Routed projections","Loss at fixed weights"])
    fig.subplots_adjust(left=.103,right=.976,wspace=.46,bottom=.248)
    for field,params in [("slots",("Packed",GREY,"^","--")),("admitted",("Used",RED,"s"))]:
        line(a,range(10),[r[field] for r in data],*params)
    a.set_ylabel("Slots")
    a.set(ylim=(-9,268),yticks=[0,32,96,160,224])
    key(a,"upper left")
    line(b,range(10),[r["lm"] for r in data],"Task loss")
    b.set(ylabel="Nats per target",ylim=(1.638,1.687),yticks=[1.64,1.66,1.68])
    for ax in (a,b):
        ax.set(xlim=(-.35,9.45),xticks=range(10),xlabel="Quota per expert",
               xticklabels=[str(int(r["capacity"])) for r in data])
        ax.tick_params(axis="x",labelsize=7.1)
        ax.axvline(6,color=GREY,ls=":",lw=.8)
    write(fig,dest/"work.pdf")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("destination",type=Path)
    args = parser.parse_args()
    root,dest = args.folder,args.destination
    dest.mkdir(parents=True,exist_ok=False)
    training(load(root/"runs.csv"),dest)
    causality(read(root/"causality.csv","mode position maximum"),dest)
    work(read(root/"work.csv","capacity admitted dropped slots empty lm"),dest)


if __name__=="__main__":
    main()
