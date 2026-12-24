"""Chapter 9 vector plots from the measured routing and training records."""
import argparse
import csv
from pathlib import Path
from math import isfinite
from compare_balance import load, HEADER, ARMS
from plot_ch05 import INK, RED, GREY, axes, write, plt


def read(path, header, n):
    with path.open(newline="") as stream:
        r = csv.DictReader(stream)
        if r.fieldnames!=header:
            raise ValueError(header)
        data = list(r)
    if len(data)!=n:
        raise ValueError(n)
    for row in data:
        for key in header:
            if key!="split":
                row[key] = float(row[key])
                if not isfinite(row[key]):
                    raise ValueError(key)
    return data


def curve(a,x,y,c,marker,ls="-",label=None,every=1):
    a.plot(x,y,color=c,marker=marker,ms=3.4,lw=.95,mfc="white",mew=.85,
           ls=ls,label=label,markevery=every,clip_on=False)


def key(a,where="best"):
    a.legend(frameon=True,loc=where,fontsize=7.8,facecolor="white",edgecolor="none",
             framealpha=.96,borderpad=.25,handlelength=1.6,handletextpad=.5)


def thresholds(folder,dest):
    rows = read(folder/"thresholds.csv","d first second true1 wrong1".split(),21)
    if any(r["d"]!=i/100 or r["second"]!=1 for i,r in enumerate(rows)):
        raise ValueError("Threshold grid")
    fig,panels = axes(["Gate on expert 1","Using the ranking scores"])
    fig.subplots_adjust(left=.116,right=.965,wspace=.40)
    for i,a in enumerate(panels):
        a.axvline(.1,color=GREY,ls=":",lw=.8)
        a.set(xlim=(-.005,.205),xticks=[0,.05,.1,.15,.20],xlabel="Adjustment d",
              ylim=(.39,.585),yticks=[.4,.45,.50,.55])
        a.tick_params(axis="x",labelsize=7.5)
        if i==0:
            a.set_ylabel("Weight")
        for seg in [rows[:11],rows[11:]]:
            x = [r["d"] for r in seg]
            curve(a,x,[r["true1"] for r in seg],INK,"o")
            if i:
                curve(a,x,[r["wrong1"] for r in seg],RED,"s","--")
        if not i:
            a.text(.048,.467,"5/11",ha="center",size=8)
            a.text(.153,.526,"5/9",ha="center",size=8)
        else:
            a.text(.158,.511,"Wrong",color=RED,ha="center",size=8)
    write(fig,dest/"thresholds.pdf")


def comparison(rows,dest):
    fig,(a,b) = axes(["Validation loss","Rejected requests"])
    fig.subplots_adjust(left=.117,right=.975,wspace=.43)
    sets = [[r for r in rows if r["run"]==k and r["split"]=="valid"] for k in ARMS]
    baseline = sets[0][0]["lm"]
    for j,(data,c,m,s,label) in enumerate(zip(sets,(INK,GREY,RED),("o","^","s"),("-","--","-"),
                                               ("Task","Aux","Bias"))):
        curve(a,range(21),[1e3*(r["lm"]-baseline) for r in data],c,m,s,label,2)
        curve(b,range(21),[r["dropped"] for r in data],c,m,s,label,2)
    a.set(ylabel=r"Change ($10^{-3}$ nats)",ylim=(-.4,4.6))
    b.set(ylabel="Out of 256",ylim=(18,41),yticks=[20,26,32,38])
    for ax in (a,b):
        ax.set(xlabel="State",xticks=[0,5,10,15,20],xlim=(-.6,20.6))
    key(b,"center right")
    write(fig,dest/"comparison.pdf")


def feedback(rows,dest):
    fig,(a,b) = axes(["Bias before routing","Training requests"])
    fig.subplots_adjust(left=.11,right=.976,wspace=.42)
    data = [r for r in rows if r["run"]=="bias" and r["split"]=="train"]
    b.axhline(64,color=GREY,ls=":",lw=.85)
    for e,c,m in [(0,INK,"o"),(1,RED,"s")]:
        for ax,k in ((a,"b"),(b,"m")):
            curve(ax,range(21),[r[f"{k}{e}"] for r in data],c,m,label="ID "+str(e))
    a.set(ylabel="Adjustment",ylim=(-.123,.123),yticks=[-.1,0,.1])
    b.set(ylabel="Count",ylim=(34,94),yticks=[40,52,64,76,88])
    for ax in (a,b):
        ax.set(xlabel="State",xticks=[0,5,10,15,20],xlim=(-.6,20.6))
    key(a,"center right")
    write(fig,dest/"feedback.pdf")


def rates(folder,dest):
    data = read(folder/"rates.csv",["rate"]+HEADER[1:],252)
    grid = (0,.001,.005,.01,.02,.05)
    if [(r["rate"],r["step"],r["split"]) for r in data] != [
        (g,t,k) for g in grid for t in range(21) for k in ("train","valid")]:
        raise ValueError("Rate grid")
    rows = [r for r in data if r["split"]=="valid" and r["step"]==20]
    fig,(a,b) = axes(["Rejections at state 20","Loss relative to task only"])
    fig.subplots_adjust(left=.098,right=.975,wspace=.43,bottom=.245)
    for ax in (a,b):
        ax.set(xticks=range(6),xticklabels=["0",".001",".005",".01",".02",".05"],
               xlabel="Update rate",xlim=(-.54,5.54))
        ax.tick_params(axis="x",labelsize=7.3)
        for i,r in enumerate(rows):
            y = r["dropped"] if ax is a else (r["lm"]-rows[0]["lm"])*1000
            c = RED if i==3 else INK
            ax.vlines(i,20 if ax is a else 0,y,color=c,lw=1.)
            ax.plot(i,y,marker="s" if i==3 else "o",ms=4,mfc="white",mec=c)
    a.set(ylim=(19,40),yticks=[20,26,32,38],ylabel="Out of 256")
    b.set(ylim=(-.2,3.4),yticks=range(4),ylabel=r"Change ($10^{-3}$ nats)")
    write(fig,dest/"rates.pdf")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("destination",type=Path)
    p.add_argument("--runs",type=Path)
    args = p.parse_args()
    data = load(args.runs or args.folder/"runs.csv")
    out = args.destination
    out.mkdir(parents=True,exist_ok=False)
    thresholds(args.folder,out)
    feedback(data,out)
    comparison(data,out)
    rates(args.folder,out)


def plot_c032(report, folder):
    """Show both highlighted rates over the final six measured states."""
    fig, (a, b) = axes(["Validation rejections", "Validation loss"])
    for k, fmt, color in [("0.005", "o-", INK), ("0.01", "s--", RED)]:
        points = report["rates"][k]["tail"]
        for ax, key in [(a, "dropped"), (b, "lm")]:
            ax.plot(range(15, 21), [r[key] for r in points], fmt,
                    color=color, lw=1, ms=4, mfc="white", label=k)
            ax.set(xticks=range(15, 21), xlabel="State")
    a.set(ylabel="Count out of 256")
    b.set(ylabel="Nats per target")
    b.ticklabel_format(axis="y", useOffset=False)
    fig.subplots_adjust(top=.75, wspace=.62)
    fig.legend(*a.get_legend_handles_labels(), frameon=False, ncol=2, loc="upper right",
               bbox_to_anchor=(.98, 1.02), fontsize=8)
    fig.text(.58, .943, "Feedback rate", ha="right", fontsize=8)
    write(fig, folder/"ch09-feedback-history.pdf")



if __name__=="__main__":
    main()
