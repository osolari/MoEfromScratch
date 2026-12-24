"""Plot the four synthetic Section 4.5 experiments from scalar or PyTorch counts."""
import argparse
import csv
from math import fsum, isclose, isfinite
from pathlib import Path

CASES = ("balanced", "worked", "skewed", "collapsed")
ROWS, EXPERTS, CAP = 6, 4, 2
INK, GREY, RULE, RED = "#171717", "#595959", "#B8B8B8", "#A61E3C"


def read_cases(path):
    cases = {name: {} for name in CASES}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            name, e = row["case"], int(row["expert"])
            if name not in cases or e not in range(EXPERTS) or e in cases[name]:
                raise ValueError("Unknown or duplicate case and expert")
            a, b, d = (int(row[k]) for k in ("attempted", "accepted", "dropped"))
            p = float(row["mean_probability"])
            if (a < 0 or b != min(a, CAP) or d != a-b or
                    not isfinite(p) or not 0 <= p <= 1):
                raise ValueError("Invalid capacity counts or probability")
            cases[name][e] = (a, b, d, p)
    for data in cases.values():
        if len(data) != EXPERTS or sum(t[0] for t in data.values()) != ROWS:
            raise ValueError("Expected four experts and six requests per case")
        if not isclose(fsum(t[3] for t in data.values()), 1, abs_tol=1e-7):
            raise ValueError("Mean probabilities must sum to one")
    return cases


def plot(cases, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
        "text.color": INK, "axes.labelcolor": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False, "axes.linewidth": .6,
        "axes.edgecolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
        "pdf.fonttype": 42, "hatch.linewidth": .5})
    fig, axes = plt.subplots(1, 4, figsize=(5.75, 2.47), sharey=True)
    fig.subplots_adjust(left=.083, right=.994, bottom=.195, top=.718, wspace=.15)
    handles = [
        Patch(edgecolor=INK, facecolor="none", lw=.9, label="Admitted"),
        Patch(edgecolor=RED, facecolor="none", lw=1, hatch="///", label="Dropped"),
        Line2D([], [], marker="D", color=INK, mfc="none", ms=4, lw=0,
               label="Sum of probabilities"),
        Line2D([], [], color=GREY, lw=.85, ls=(0, (3, 2)), label="Capacity"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               handlelength=1.45, columnspacing=1.25, handletextpad=.48,
               fontsize=8.7, borderaxespad=.16)
    for ax, name in zip(axes, CASES, strict=True):
        ax.set_title(name.title(), fontsize=9.3, weight="bold", pad=6)
        ax.set_ylim(0, 6.32)
        ax.set_xlim(-.5, 3.5)
        ax.set_xticks(range(EXPERTS))
        ax.set_yticks([0, 2, 4, 6])
        ax.tick_params(length=0, labelsize=8.6, pad=3)
        for y in (4, 6):
            ax.axhline(y, color=RULE, lw=.5, ls=":", zorder=0)
        ax.axhline(CAP, color=GREY, lw=.8, ls=(0, (3, 2)), zorder=0)
        for e, (_, b, d, p) in cases[name].items():
            if b:
                ax.bar(e-.14, b, width=.47, edgecolor=INK, facecolor="none", lw=.9)
            if d:
                ax.bar(e-.14, d, width=.47, bottom=b, edgecolor=RED,
                       facecolor="none", lw=1, hatch="///")
            ax.plot(e+.285, ROWS*p, marker="D", mfc="none", ms=4, mew=.88,
                    color=INK, lw=0)
    axes[0].set_ylabel("Rows or probability sum", labelpad=3, size=8.7)
    fig.text(.538, .035, "Expert ID", ha="center", va="bottom")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(read_cases(args.csv), args.output)


def plot_c032(report, folder):
    """Top-one losses and rejections use every validation window at each position."""
    from plot_ch05 import axes, write

    rows = report["positions"]
    x = [r["position"] for r in rows]
    fig, (a, b) = axes(["Quota failures", "Cap penalty"])
    a.plot(x, [100*r["rejected"]/r["targets"] for r in rows], "o-", color=RED,
           lw=1, ms=3, mfc="white", label="Observed")
    a.plot(x, [100*r["uniform_rate"] for r in rows], "--", color=INK, label="Uniform", lw=1)
    b.axhline(0, color=GREY, lw=.6)
    for k, label, mark, color in [("retained", "Retained", "o-", RED), ("unit", "Unit", "s--", INK)]:
        b.plot(x, [r[k] for r in rows], mark, color=color, label=label, lw=1, ms=3, mfc="white")
    for panel in (a, b):
        panel.set(xticks=[0, 3, 6, 9, 12, 15], xlabel="Position in window")
        panel.legend(frameon=False, loc="upper left", fontsize=8)
    a.set(ylabel="Rejected (%)")
    b.set(ylabel="Nats per target")
    write(fig, folder/"ch04-overflow-by-position.pdf")



if __name__ == "__main__":
    main()
