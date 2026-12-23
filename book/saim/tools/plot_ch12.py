"""Generate the four Chapter 12 vector graphics from the trace and timing records."""
import argparse
from pathlib import Path

from plot_ch05 import plt, INK, RED, GREY, write
from matplotlib.legend_handler import HandlerTuple
from compare_inference import check, timings

GRID = "#B8B8B8"


def panels(titles, height, space, left=.1, bottom=.25):
    fig, axes = plt.subplots(1, 2, figsize=(5.8, height))
    fig.subplots_adjust(left=left, right=.975, bottom=bottom, top=.84, wspace=space)
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", size=9.1, weight="bold", pad=9)
        ax.tick_params(labelsize=8.3, length=2, pad=3)
        ax.set_axisbelow(True)
    return fig, axes


def batch(study, path):
    fig, (a, b) = panels(["Four predictions combined", "One prediction at a time"],
                         3.02, .40, bottom=.295)
    keys, labels = [], []
    for i, (row, color, hatch, mark, line) in enumerate(zip(
            study["profiles"], (GREY, INK, RED), ("//", "", r"\\"), ("^", "o", "s"),
            (":", "--", "-"), strict=True)):
        h = row["histogram"]
        bins = [h[0], h[1], sum(h[2:4]), sum(h[4:8]), sum(h[8:])]
        bars = a.bar([j+.26*(i-1) for j in range(5)], bins, width=.225,
                     facecolor="white", edgecolor=color, lw=1, hatch=hatch)
        active = [sum(v > 0 for v in counts) for counts in row["served"]]
        # The three offsets separate markers at ties without changing the counts.
        positions = [j+.128*(i-1) for j in range(4)]
        b.plot(positions, active, color=color, lw=.95, ls=line)
        series, = b.plot(positions, active, color=color, marker=mark, ms=4.05,
                         ls="none", mfc="white", zorder=3)
        keys.append((bars[0], series))
        labels.append(f'B = {row["batch"]}')
    for ax in (a, b):
        ax.grid(axis="y", color=GRID, lw=.55, ls=":")
    a.set(xticks=range(5), xticklabels=["0", "1", "2–3", "4–7", "8–16"],
          xlabel="Rows per group", ylabel="Groups out of 16",
          yticks=range(0, 11, 2), ylim=(0, 10.6))
    b.set(xticks=range(4), xticklabels=range(8, 12), xlabel="Last input position",
          ylabel="Active experts", yticks=range(5), ylim=(0, 4.1))
    fig.legend(keys, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=.55)},
               ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.53, .01),
               fontsize=8.4, handlelength=3.3, handletextpad=.6, columnspacing=2.1)
    write(fig, path/"batching.pdf")


def memory(study, path):
    fig, ax = plt.subplots(figsize=(5.8, 2.56))
    fig.subplots_adjust(left=.115, right=.966, top=.947, bottom=.225)
    rows = study["memory"]
    x = [r["batch"] for r in rows]
    weight = rows[0]["bytes"][0]/1024
    ax.tick_params(length=2, pad=3, labelsize=8.3)
    ax.set(xlim=(1, 32), ylim=(0, 54), xticks=[1, 4, 8, 12, 16, 20, 24, 28, 32],
           yticks=[0, 12, 24, 36, 48], xlabel="Concurrent sequences, B", ylabel="Storage (KiB)")
    ax.grid(axis="y", color=GRID, ls=":", lw=.55)
    ax.axhline(weight, lw=1.1, color=INK)
    ax.text(31.5, weight-2, f"Weights   {weight:g} KiB", ha="right", va="top", size=8.3)
    # Each record holds the full 12-position cache, linear in its length n.
    for n, color, line, marker, position in [(9, GREY, "--", "s", (18, 5)),
                                              (12, RED, "-", "o", (4, 41))]:
        y = [r["bytes"][1]*n/(12*1024) for r in rows]
        ax.plot(x, y, color=color, ls=line, lw=1.3)
        ax.text(31.7, y[-1]+1.2 if n == 12 else 25.7, f"Cache, n = {n}", ha="right", va="bottom",
                color=color, size=8.3)
        first = next(i for i, size in enumerate(y) if size > weight)
        point = (x[first], y[first])
        ax.plot(*point, marker=marker, ms=5, mfc="white", mec=color, zorder=4)
        ax.annotate(f"B = {x[first]}", xy=point, xytext=position, color=color, size=8.5,
                    weight="bold", ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", lw=.75, color=color, shrinkB=4))
    write(fig, path/"memory.pdf")


def traffic(study, path):
    fig, axes = panels(["Round-trip payload (KiB)", "Busiest device (rows)"],
                       2.78, .29, left=.138, bottom=.225)
    rows = [v for v in study["placements"] if v["case"] == "sixteen"]

    def efficient(r):
        """Keep a placement if improving either count requires worsening the other."""
        return not any(s["bytes"] <= r["bytes"] and s["peak"] <= r["peak"] and
                       (s["bytes"] < r["bytes"] or s["peak"] < r["peak"]) for s in rows)

    axes[0].set_ylabel("Experts on A", labelpad=6)
    for ax, k, unit, ticks, limits in zip(
            axes, ("bytes", "peak"), (1024, 1),
            ([3, 3.125, 3.25, 3.375, 3.5], [52, 60, 68, 76, 84]),
            ((2.96, 3.53), (50, 86)), strict=True):
        ax.set(xlim=limits, ylim=(5.55, -.55), xticks=ticks,
               xticklabels=[f"{x:g}" for x in ticks], yticks=range(6),
               yticklabels=[", ".join(map(str, v["local"])) for v in rows])
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="x", color=GRID, ls=":", lw=.55)
        for j, row in enumerate(rows):
            x = row[k]/unit
            best = efficient(row)
            color = RED if best else INK
            ax.plot([limits[0], x], [j, j], color=GRID, lw=.9)
            ax.plot(x, j, marker="s" if best else "o", mfc="white", ms=5, c=color, lw=0)
            if best:
                ax.annotate(f"{x:g}", (x, j), (6, 0), textcoords="offset points",
                            color=RED, fontsize=8.1, weight="bold", va="center")
    fig.text(.54, .044, "At either square, reducing traffic or load would increase the other.",
             ha="center", size=8, color=INK)
    write(fig, path/"traffic.pdf")


def timing(time, path):
    fig, axes = panels(["Four emitted characters", "Six emitted characters"],
                       3.04, .21, bottom=.288)
    for j, ax in enumerate(axes):
        ax.set(xticks=(1, 2, 3), xticklabels=(1, 4, 16), xlabel="Batch size, B")
        ax.set_xlim(.5, 3.5)
        equal = ax.axhline(1, lw=.8, color=INK)
        work = ax.axhline((42/12, 66/36)[j], lw=1, color=GREY, ls="--")
        ax.grid(axis="y", lw=.5, ls=":", color=GRID)
        for i, case in enumerate(time["cases"][3*j:3*j+3], 1):
            y = [p["replay"]/p["cache"] for p in case["pairs"]]
            dots = ax.scatter([i+.071*(k-5) for k in range(11)], y,
                              facecolors="white", edgecolors=INK, linewidths=.7, s=11, zorder=3)
            mid, = ax.plot([i-.23, i+.23], [case["summary"][2]]*2, color=RED, zorder=4, lw=1.5)
    hi = max(p["replay"]/p["cache"] for case in time["cases"] for p in case["pairs"])
    for ax in axes:
        ax.set_ylim(0, max(4, hi*1.07))
    axes[0].set_ylabel("Replay time / cache time", size=8.5)
    fig.legend([dots, mid, work, equal], ["One pair", "Paired median", "Input row ratio", "Equal time"],
               ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(.53, .01),
               fontsize=8.1, handlelength=2.1, handletextpad=.6, columnspacing=1.25)
    write(fig, path/"timing.pdf")


def main(src, dest):
    s, _ = check(src)
    t = timings(src)
    dest.mkdir(exist_ok=False, parents=True)
    batch(s, dest)
    memory(s, dest)
    traffic(s, dest)
    timing(t, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    main(a.source, a.destination)
