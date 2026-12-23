"""Plot the independent scalar calculation in Section 3.5 from its CSV."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.csv.open() as stream:
        rows = list(csv.DictReader(stream))
    x = [float(r["h"]) for r in rows]
    plt.rcParams.update({"font.size":9, "font.family":"DejaVu Sans",
        "pdf.fonttype":42,"axes.spines.right":False,"axes.spines.top":False,
        "axes.linewidth":.55, "text.color":"#171717", "axes.edgecolor":"#595959",
        "axes.labelcolor":"#171717","xtick.color":"#595959","ytick.color":"#595959"})
    fig, axes = plt.subplots(1, 2, figsize=(5.75, 2.35))
    fig.subplots_adjust(left=.084, right=.976, bottom=.244, top=.757, wspace=.33)
    series = [("error", "Fixed IDs  [0, 2]", "Absolute derivative error", "#171717", "o"),
              ("across_tie", "Changing second ID", "Central difference across a tie", "#A61E3C", "s")]
    for ax,(key,title,subtitle,ink,marker) in zip(axes,series):
        ys = [float(r[key]) for r in rows]
        ax.loglog(x,ys,color=ink,marker=marker,markerfacecolor="white",
                  markeredgewidth=.9,ms=4.2,lw=.95)
        ax.set_xlim(.22,4e-15)
        ax.set_xticks([1e-1,1e-5,1e-9,1e-13])
        ax.set_yticks([1e-3,1e-6,1e-9,1e-12] if key=="error" else [1,1e4,1e8,1e12])
        ax.minorticks_off()
        ax.tick_params(labelsize=8.3,length=2.8,pad=2)
        ax.grid(axis="y",color="#B8B8B8",lw=.5,linestyle=":")
        ax.text(0,1.19,title,weight="bold",size=9.6,transform=ax.transAxes)
        ax.text(0,1.055,subtitle,transform=ax.transAxes,fontsize=8.8)
        ax.set_xlabel("Step size h",labelpad=3)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(args.output,metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)

if __name__ == "__main__":
    main()
