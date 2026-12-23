"""Draw the capacity and decoder figures from measured CSV records."""
import argparse
import csv
from pathlib import Path
from plot_ch05 import INK, RED, GREY, axes, write


def read(src):
    with src.open() as file:
        return list(csv.DictReader(file))


def capacity(rows, dest):
    c, admitted, rejected, idle = ([int(row[key]) for row in rows]
                                   for key in ("c","admitted","rejected","unused"))
    if c!=list(range(1,13)) or any(a+r!=24 or a+i!=4*t for t,a,r,i in
                                   zip(c,admitted,rejected,idle)):
        raise ValueError("Unexpected capacity counts")
    fig,(a,b)=axes(["Where the slots go","Work in the projections"])
    for axis in (a,b):
        axis.set(xlim=(.5,12.5),xticks=[1,3,6,8,10,12],xlabel="Slots per expert")
    a.plot(c,rejected,color=RED,lw=1.35,marker="o",markersize=3.4,mfc="white")
    a.plot(c,idle,color=INK,lw=1.,marker="s",markersize=3.2,mfc="white")
    a.set(ylim=(-1.7,26),yticks=[0,6,12,18,24],ylabel="Rows per window")
    a.text(1.0,22.7,"Rejected",color=RED,fontsize=8.2)
    a.text(7.0,21.8,"Unused",color=INK,fontsize=8.2)
    for key,color in [("padded_macs",INK),("useful_macs",RED)]:
        b.plot(c,[int(r[key]) for r in rows],color=color,lw=1.3)
    b.set(ylim=(0,2450),yticks=[0,576,1152,1728,2304],ylabel="Expert MACs")
    b.text(5.2,1970,"Padded",fontsize=8.2)
    b.text(8.5,652,"Useful",color=RED,fontsize=8.2)
    b.plot([10,10],[1152,1920],lw=.85,ls=":",color=GREY)
    b.scatter([10,10],[1152,1920],s=15,facecolor="white",edgecolor=[RED,INK],zorder=3)
    write(fig,dest/"capacity.pdf")


def decoder(rows,dest):
    if [r["case"] for r in rows]!=["dense"]+list(map(str,range(1,17))):
        raise ValueError("Expected dense and 16 capacities.")
    if any(int(r["targets"])!=10288 for r in rows):
        raise ValueError("Unequal denominators")
    base=float(rows[0]["nll"])
    delta=[float(r["nll"])-base for r in rows[1:]]
    fig,(a,b)=axes(["Loss relative to dense","Last four capacities"])
    a.plot(range(1,17),delta,color=RED,lw=1.25,marker="o",ms=3.2,mfc="white")
    a.set(xlim=(.6,16.5),xticks=[1,4,8,12,16],ylim=(-.005,.132),
          yticks=[0,.03,.06,.09,.12],ylabel="Nats per target")
    a.text(6.1,.101,"10,288 targets",fontsize=8,color=GREY)
    b.set(xlim=(12.6,16.45),xticks=[13,14,15,16],ylim=(-2.1,7.8),
          yticks=[-2,0,2,4,6],ylabel="Nats per target (× 10⁻⁵)")
    small=[d*1e5 for d in delta[-4:]]
    b.vlines(range(13,17),0,small,color=INK,lw=.9)
    b.scatter(range(13,17),small,facecolor="white",edgecolor=RED,s=20,zorder=3)
    b.text(14.5,4.7,"Dense = 0",fontsize=8,color=GREY)
    for axis in [a,b]:
        axis.axhline(0,color=INK,lw=.75,ls="--",zorder=1)
        axis.set_xlabel("Slots per expert")
    write(fig,dest/"decoder.pdf")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("dest",type=Path)
    args=parser.parse_args()
    args.dest.mkdir(exist_ok=False,parents=True)
    capacity(read(args.folder/"slots.csv"),args.dest)
    decoder(read(args.folder/"decoder.csv"),args.dest)
