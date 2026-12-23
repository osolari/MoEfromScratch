"""Plot split losses and their gap from the recorded Chapter 2 evaluations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


INK, GRAY, GRID, ACCENT = "#171717", "#595959", "#B8B8B8", "#A61E3C"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    history = json.loads(args.metrics.read_text(encoding="utf-8"))["history"]
    steps = [row["step"] for row in history]
    train = [row["train_nll"] for row in history]
    valid = [row["valid_nll"] for row in history]
    gaps = [v - t for t, v in zip(train, valid)]

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": GRAY, "axes.linewidth": 0.55,
        "xtick.color": GRAY, "ytick.color": GRAY, "text.color": INK,
        "axes.labelcolor": INK, "pdf.fonttype": 42,
    })
    fig, (loss, gap) = plt.subplots(1, 2, figsize=(5.65, 2.55))
    fig.subplots_adjust(left=0.075, right=0.96, bottom=0.23,
                        top=0.82, wspace=0.43)
    for ax, title in [(loss, "Mean NLL (nats)"), (gap, "Held-out − train (nats)")]:
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9.5, pad=10)
        ax.set_xlabel("Optimizer updates", labelpad=4)
        ax.tick_params(length=3, labelsize=8.4)
        ax.set_xticks(steps)
        ax.grid(axis="y", color=GRID, lw=0.45, linestyle=":")
        ax.set_axisbelow(True)
        ax.margins(x=0.07)
    loss.plot(steps, train, label="Train", color=INK, ls="--", marker="+",
              markeredgewidth=1.1, markersize=5, lw=1.2, zorder=3)
    loss.plot(steps, valid, label="Held-out", color=ACCENT, ls="-", marker="o",
              markerfacecolor="none", markersize=7, markeredgewidth=1, lw=0.9)
    loss.set_ylim(0, max(train + valid) * 1.1)
    loss.legend(frameon=False, loc="upper right", fontsize=8.4, handlelength=2.3)
    # A positive gap means higher per-target loss on the held-out windows.
    gap.axhline(0, lw=0.7, color=INK)
    gap.vlines(steps, 0, gaps, color=GRAY, lw=1.1)
    gap.plot(steps, gaps, color=ACCENT, linestyle="none",
             marker="o", markersize=5.2, markerfacecolor="none")
    gap.margins(y=0.16)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
