"""Verify the C032 Study D schedule and regenerate the tables and timing plots."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from random import Random
import shutil
from statistics import median

from c032_bench import (CELLS, FIELDS, METHODS, MODES, PROTOCOL, SEEDS, SHAPES,
                        digest, methods, require, save, schedule)

PREFIX = ("arm", "batch", "quota", "method")
ACCOUNT = ("requests", "accepted", "issued_rows", "accepted_mac", "issued_mac",
           "cold_weight_bytes", "packed_activation_bytes")
PRIMARY = ("shared", 4, 6, "inference", "grouped")
STAGES = ("check", "pilot", *map(str, SEEDS))


def read(path):
    return json.loads(path.read_text())


def table(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_times(path, seed):
    with gzip.open(path, "rt") as stream:
        reader = csv.reader(stream)
        require(tuple(next(reader)) == FIELDS, "Timing schema")
        data = [(a, int(b), int(c), m, f, int(i), int(j), int(ns))
                for a, b, c, m, f, i, j, ns in reader]
    return validate(data, seed)


def validate(data, seed):
    result = {}
    for row, target in zip(data, schedule(seed), strict=True):
        require(row[:-1] == target and row[-1] > 0, "Schedule or duration")
        key, block = row[:5], row[5]
        if block >= 0:
            group = result.setdefault(key, [])
            require(block == len(group), "Missing or duplicate block")
            group.append(row[-1])
    require(len(result) == 222 and all(len(x) == (3 if seed == 300 else 51)
                                      for x in result.values()), "Incomplete launch")
    return result


def check_records(data):
    design = {(*cell, method) for cell in CELLS for method in methods(cell[0])}
    require({tuple(row[k] for k in PREFIX) for row in data} == design
            and len(data) == len(design) == 111, "Check keys")
    shapes = {a.name: a for a in SHAPES}
    for row in data:
        arm = shapes[row["arm"]]
        m, b, c = row["method"], row["batch"], row["quota"]
        n = 12*b
        requests, accepted = n*arm.k, sum(row["accepted_by_expert"])
        require(requests == row["requests"] and accepted == row["accepted"]
                and 0 <= accepted <= requests and (c != 12 or requests == accepted),
                "Request denominator")
        issued = dict(dense=0, padded=b*4*c, grouped=accepted, all=n*4)[m]
        common = n*(64 + 48*arm.s if arm.k else 3072)
        require(issued == row["issued_rows"] and issued >= accepted, "Issued rows")
        require(row["issued_mac"] == common+48*arm.r*issued
                and row["accepted_mac"] == common+48*arm.r*accepted, "Projection counts")
        active = sum(v > 0 for v in row["accepted_by_expert"]) if m == "grouped" else 4
        require(row["cold_weight_bytes"] == 8*(common//n + active*48*arm.r)
                and row["packed_activation_bytes"] == (128 if m == "all" else 256)*issued,
                "Storage counts")
        require(all(0 <= v <= 1e-10 for k, v in row.items() if k.endswith("_error")),
                "Tolerance")
    for cell in CELLS:
        group = [r for r in data if (r["arm"], r["batch"], r["quota"]) == cell]
        for field in ("accepted_by_expert", "input_sha256", "upstream_sha256"):
            require(all(g[field] == group[0][field] for g in group), "Unpaired inputs")


def evidence(folder):
    manifest = read(folder/"manifest.json")
    require(manifest["identity"]["protocol_sha256"] == digest(PROTOCOL), "Protocol changed")
    require(manifest["audit_cell"] == list(Random(307).choice(CELLS)), "Control draw")
    require(manifest["environment"]["threads"] == manifest["environment"]["interop_threads"] == 1,
            "Thread count")
    checks = read(folder/"checks.json")
    check_records(checks)
    logs = {}
    timed = {}
    for stage in STAGES:
        meta = logs[stage] = read(folder/f"{stage}.json")
        require(meta["manifest_sha256"] == digest(folder/"manifest.json")
                and meta["checks_sha256"] == digest(folder/"checks.json")
                and meta["success"] and meta["passed"] == 111
                and meta["peak_rss_bytes"] < 2_000_000_000, "Process record")
        if stage == "check":
            continue
        seed = 300 if stage == "pilot" else int(stage)
        path = folder/f"{stage}.csv.gz"
        require(meta["timing_sha256"] == digest(path) and meta["order_seed"] == seed
                and meta["calls"] == (1110 if seed == 300 else 13542), "Raw observation file")
        times = load_times(path, seed)
        if seed in SEEDS:
            timed[seed] = times
    require(len({x["pid"] for x in logs.values()}) == 5, "Expected separate processes")
    require(not (folder/"failures.jsonl").exists(), "Review unsuccessful runs")
    return manifest, checks, logs, timed


def tables(timed):
    times, paired = [], []
    for seed, records in timed.items():
        for key, ns in sorted(records.items()):
            # For 51 samples, the 10th, 50th and 90th percentiles fall on observations.
            values = sorted(ns)
            base = dict(launch=seed, arm=key[0], batch=key[1], quota=key[2],
                        mode=key[3], method=key[4], blocks=len(ns))
            times.append(dict(**base, p10_ns=values[5], median_ns=values[25], p90_ns=values[45]))
            if key[4] in ("grouped", "all"):
                padded = records[(*key[:-1], "padded")]
                ratios = sorted(a/b for a, b in zip(ns, padded, strict=True))
                paired.append(dict(**base, p10_ratio=ratios[5], median_ratio=ratios[25],
                                   p90_ratio=ratios[45], faster=sum(r < 1 for r in ratios)))
    require(len(times) == 666 and len(paired) == 432, "Table sizes")
    return times, paired


def aggregate(rows, field):
    values = {}
    for row in rows:
        key = tuple(row[k] for k in ("arm", "batch", "quota", "mode", "method"))
        values.setdefault(key, []).append(row[field])
    require(all(len(x) == 3 for x in values.values()), "Missing launch")
    return {k: median(x) for k, x in values.items()}


def summarize(checks, logs, times, paired):
    ratios = aggregate(paired, "median_ratio")
    elapsed = aggregate(times, "median_ns")
    primary = [r for r in paired if (r["arm"], r["batch"], r["quota"], r["mode"],
                                     r["method"]) == PRIMARY]
    wins = {}
    for mode in MODES:
        cells = [(*cell, mode) for cell in CELLS if cell[0] != "dense"]
        wins[mode] = {f"{m}_faster_than_padded": sum(ratios[(*k, m)] < 1 for k in cells)
                      for m in METHODS[1:]}
        wins[mode]["faster_than_dense"] = sum(
            elapsed[(*k, m)] < elapsed["dense", k[1], 0, mode, "dense"]
            for k in cells for m in METHODS)
    return dict(primary=primary, median_primary=ratios[PRIMARY], method_counts=wins,
                maximum_errors={k: max(r[k] for r in checks)
                                for k in checks[0] if k.endswith("_error")},
                cases=len(CELLS), comparisons=len(checks), measured_calls=len(times)*51,
                warmup_calls=len(times)*10, pilot_calls=logs["pilot"]["calls"],
                peak_rss_bytes=max(x["peak_rss_bytes"] for x in logs.values()),
                launch_seconds=[logs[str(s)]["elapsed_s"] for s in SEEDS],
                failures=0, report_source_sha256=digest(Path(__file__)))



def check_rejections(checks):
    """Reject incomplete or inconsistent controls before summarizing real times."""
    rows = [(*key, 1) for key in schedule(300)]
    bad = [rows[:-1], rows+[rows[-1]], [rows[0]]+rows, [(*rows[0][:-1], 0)]+rows[1:]]
    trials = [("missing", lambda: validate(bad[0], 300)),
              ("extra", lambda: validate(bad[1], 300)),
              ("duplicate", lambda: validate(bad[2], 300)),
              ("zero duration", lambda: validate(bad[3], 300)),
              ("wrong denominator", lambda: check_records([dict(checks[0], requests=999)]+checks[1:])),
              ("large error", lambda: check_records([dict(checks[0], input_error=1e-9)]+checks[1:]))]
    for name, trial in trials:
        try:
            trial()
        except ValueError:
            continue
        raise RuntimeError(f"Accepted {name}")
    return [name for name, _ in trials]


def plot(path, checks, times, timed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    elapsed = aggregate(times, "median_ns")
    fraction = {(r["arm"], r["batch"], r["quota"]): r["accepted"]/r["requests"]
                for r in checks if r["method"] == "padded"}
    colors = ("#382689", "#C63927", "#007B75")
    markers = ("o", "^", "s")
    names = ("Padded", "Grouped", "All then mask")
    styles = ("-", "--", "-.")
    labels = ("One · K 1, width 32", "Two · K 2, width 32", "Thin · K 2, width 16",
              "Shared · K 2, width 16 + 32")
    ink, light = "#222036", "#65647D"
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "text.color": ink,
                         "axes.labelcolor": ink, "xtick.color": light, "ytick.color": light})
    with PdfPages(path, metadata={"CreationDate": None, "ModDate": None}) as pdf:
        for mode, title in zip(MODES, ("Inference", "Forward and backward"), strict=True):
            fig, axes = plt.subplots(4, 3, sharex=True, sharey=True, figsize=(10.5, 10.6))
            fig.subplots_adjust(left=.106, right=.965, bottom=.124, top=.806, hspace=.415, wspace=.15)
            fig.text(.058, .949, "MOE MODELS FROM SCRATCH     /     C032     /     STUDY D",
                     color=colors[0], fontsize=9, weight="bold")
            fig.text(.058, .902, title + " time for the last feedforward layer", fontsize=18, weight="bold")
            fig.text(.058, .87, "Each line follows quotas 3, 6 and 12 from left to right. Each point is the median of three launch medians.",
                     fontsize=10)
            handles = [Line2D([0], [0], color=color, marker=marker, ls=ls, label=name)
                       for color, marker, ls, name in zip(colors, markers, styles, names, strict=True)]
            handles.append(Line2D([0], [0], color=light, ls=":", label="Dense reference"))
            fig.legend(handles=handles, ncol=4, loc="center", bbox_to_anchor=(.50, .844),
                       handlelength=3.1, frameon=False, fontsize=10)
            high = max(v/1e3 for key, v in elapsed.items() if key[3] == mode)
            for i, arm in enumerate(SHAPES[1:]):
                for j, batch in enumerate((1, 4, 16)):
                    ax = axes[i, j]
                    ax.set_title(f"{labels[i]}    ·    B {batch}" if j == 0 else f"B {batch}",
                                 loc="left", fontsize=9, weight="bold", pad=7)
                    for m, color, marker, ls in zip(METHODS, colors, markers, styles, strict=True):
                        cells = [(arm.name, batch, c) for c in (3, 6, 12)]
                        ax.plot([fraction[k] for k in cells], [elapsed[(*k, mode, m)]/1e3 for k in cells],
                                color=color, marker=marker, markersize=5, markerfacecolor="white",
                                markeredgewidth=1.4, lw=1.4, ls=ls)
                    ax.axhline(elapsed["dense", batch, 0, mode, "dense"]/1e3,
                               color=light, linestyle=":", linewidth=1.8)
                    ax.set_xlim(.4, 1.035)
                    ax.set_xticks([.4, .6, .8, 1.])
                    ax.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))
                    ax.set_ylim(0, high*1.12)
                    ax.yaxis.set_major_locator(MaxNLocator(4))
                    ax.grid(axis="y", color="#E9E7F1", lw=.8)
                    ax.tick_params(length=0, pad=5)
                    ax.set_axisbelow(True)
                    for spine in ax.spines.values():
                        spine.set_visible(False)
            fig.text(.028, .465, "Elapsed microseconds per call", ha="center", va="center",
                     rotation=90, fontsize=11, weight="bold")
            fig.text(.52, .074, "Accepted requests / total requests", ha="center", fontsize=11, weight="bold")
            fig.text(.058, .026, "Seed 17  •  First B validation sequences  •  12 positions each  •  CPU float64  •  One thread  •  51 timed blocks per launch",
                     color=light, fontsize=9)
            pdf.savefig(fig)
            plt.close(fig)


        fig, axes = plt.subplots(3, 1, sharex=True, sharey=True, figsize=(10.5, 10.6))
        fig.subplots_adjust(left=.11, right=.765, bottom=.227, top=.804, hspace=.375)
        fig.text(.058, .949, "MOE MODELS FROM SCRATCH     /     C032     /     STUDY D",
                 color=colors[0], fontsize=9, weight="bold")
        fig.text(.058, .902, "How often did grouping save time?", fontsize=19, weight="bold")
        fig.text(.058, .866, "Primary comparison   /   Shared   •   Inference   •   Batch 4   •   Quota 6   •   79 of 96 requests admitted",
                 fontsize=10)
        fig.text(.058, .839, "Each dot compares two calls in the same block. Lower values favor grouping. The band spans the 10th to 90th percentiles.",
                 color=light, fontsize=9.5)
        centers = []
        for ax, seed in zip(axes, SEEDS, strict=True):
            rows = timed[seed]
            pair = zip(rows[PRIMARY], rows[(*PRIMARY[:-1], "padded")], strict=True)
            ratios = [g/p for g, p in pair]
            lo, center, hi = (sorted(ratios)[j] for j in (5, 25, 45))
            centers.append(center)
            ax.axhspan(lo, hi, color="#ECE9F9")
            ax.axhline(1, color=ink, lw=1.1, ls="--")
            ax.axhline(center, color=colors[0], lw=1.3)
            ax.scatter(range(1, 52), ratios, c=colors[0], s=20, zorder=3,
                       edgecolor="white", linewidth=.45)
            ax.set_xlim(.1, 51.9)
            ax.set_xticks([1, 10, 20, 30, 40, 51])
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.set_title(f"Order seed {seed}", loc="left", fontsize=10, weight="bold", pad=5)
            ax.grid(axis="y", color="#E9E7F1", lw=.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=5)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.text(1.04, .78, f"{sum(v < 1 for v in ratios)} of 51 faster", transform=ax.transAxes,
                    fontsize=11, weight="bold")
            ax.text(1.04, .52, f"Median   {center:.4f}", transform=ax.transAxes, color=colors[0])
            ax.text(1.04, .30, "10th–90th percentiles", transform=ax.transAxes, color=light)
            ax.text(1.04, .12, f"{lo:.4f} to {hi:.4f}", transform=ax.transAxes, color=light)
        fig.text(.028, .516, "Grouped time / padded time", ha="center", va="center",
                 rotation=90, fontsize=11, weight="bold")
        fig.text(.438, .175, "Timed block within launch", ha="center", fontsize=11, weight="bold")
        fig.text(.058, .113, f"Median of launch medians     {median(centers):.4f}",
                 fontsize=14, weight="bold", color=colors[0])
        fig.text(.058, .081, "The dashed line marks equal time. Solid lines mark the three launch medians. Each launch used a fresh Python process.",
                 color=ink, fontsize=9.5)
        fig.text(.058, .050, "Timing variation on this CPU covers repeated calls with one frozen input and one set of weights.",
                 color=light, fontsize=9.5)
        pdf.savefig(fig)
        plt.close(fig)


def main(folder, out):
    _, checks, logs, timed = evidence(folder)
    times, paired = tables(timed)
    stats = summarize(checks, logs, times, paired)
    stats["rejected_mutations"] = check_rejections(checks)
    out.mkdir(parents=True, exist_ok=True)
    files = ["manifest.json", "checks.json"] + [f"{s}.json" for s in STAGES]
    files += [f"{s}.csv.gz" for s in STAGES[1:]]
    for name in files:
        require(not (out/name).exists(), "Choose a fresh output")
        shutil.copyfile(folder/name, out/name)
    table(out/"costs.csv", [{k: r[k] for k in PREFIX+ACCOUNT} for r in checks])
    table(out/"times.csv", times)
    table(out/"paired.csv", paired)
    plot(out/"timing.pdf", checks, times, timed)
    save(out/"summary.json", stats)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.folder, args.out)

