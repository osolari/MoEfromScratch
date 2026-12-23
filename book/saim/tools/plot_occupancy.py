"""Reproduce the exact six-request experiment in Section 4.5."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.csv.open() as stream:
        rows = list(csv.DictReader(stream))
    hist = {(int(r["capacity"]), int(r["drops"])): int(r["sequences"])
            for r in rows}
    cap = range(1, 7)
    if (len(rows) != len(hist) or len(hist) != 36 or min(hist.values()) < 0
            or any(sum(hist[c, k] for k in range(6)) != 4096 for c in cap)):
        raise ValueError("Expected all 4^6 assignments at each capacity")
    ink, red = "#171717", "#A61E3C"
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans",
                         "pdf.fonttype": 42, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.linewidth": .6})
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.77, 2.48))
    fig.subplots_adjust(left=.106, right=.974, top=.78, bottom=.224, wspace=.42)
    for ax, title, subtitle in [(left, "Groups by overflow", "Capacity 2 per expert"),
                                (right, "Groups with any drop", "Share of 4,096 groups")]:
        ax.text(0, 1.22, title, weight="bold", transform=ax.transAxes, color=ink)
        ax.text(0, 1.075, subtitle, transform=ax.transAxes, color="#595959")
        ax.tick_params(labelsize=8.3, length=2, pad=3)
        ax.grid(axis="y", color="#B8B8B8", linestyle=":", lw=.5)
        ax.set_axisbelow(True)
    ds = range(5)
    ys = [hist[2, k] for k in ds]
    left.bar(ds, ys, width=.69, facecolor="none", edgecolor=[ink]+[red]*4, lw=1)
    for k, v in zip(ds, ys):
        left.text(k, v+68, str(v), ha="center", size=8.1)
    left.set(xticks=list(ds), ylim=(0, 2350), yticks=[0, 1000, 2000],
             xlabel="Dropped rows per group")
    frac = [1-hist[c, 0]/4096 for c in cap]
    right.plot(cap, frac, color=ink, marker="o", ms=4.3, mfc="white", lw=1)
    right.plot([2], [frac[1]], marker="o", mfc="white", mec=red, mew=1.4)
    right.text(2.3, .675, f"{frac[1]:.2%}", color=red, size=8.5)
    right.set(xticks=list(cap), ylim=(-.065, 1.08), yticks=[0, .5, 1],
              yticklabels=["0%", "50%", "100%"], xlabel="Slots per expert")
    fig.savefig(args.output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
