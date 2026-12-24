"""Validate the completed Study B grid and summarize its paired measurements."""
import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import json
import math
import os
from pathlib import Path
from random import Random
from statistics import fmean, stdev

from c032_cue import (ADAMW, BATCH, CELLS, CONDITIONS, FIRST, PROTOCOL, REPEAT,
                      ROOT, SEEDS, STEPS, dataset, decoder, digest, dump,
                      evaluate, identity, present, require, torch, write)


def read(path):
    def unique(pairs):
        require(len(dict(pairs)) == len(pairs), f"duplicate fields in {path}")
        return dict(pairs)
    return json.loads(path.read_text(), object_pairs_hook=unique)


def check_run(folder, grid, design):
    m = read(folder / "manifest.json")
    initial = read(folder / "start.json")
    keys = {f"{seed}-{arm}" for seed, arm in grid}
    require(m["grid"] == list(map(list, grid)) and set(m["cells"]) == keys and
            {p.name for p in folder.iterdir() if p.is_dir()} == keys and
            not m["failed"] and not (folder / "failure.txt").exists(), "incomplete grid")
    require(initial["cells"] == {} and
            all(m[k] == v for k, v in initial.items() if k != "cells"), "start manifest")
    env = m["env"]
    require(env["protocol"] == digest(PROTOCOL) and env["device"] == "cpu" and
            env["dtype"] == "float64" and env["intraop"] == env["interop"] == 1 and
            set(env["threads"].values()) == {"1"} and env["deterministic"] and
            m["peak_bytes"] < 2_000_000_000, "run controls")
    require(all(digest(ROOT / path) == sha for path, sha in env["sources"].items()),
            "training source mismatch")
    require(m["batch"] == BATCH and dump(m["adamw"]) == dump(ADAMW) and
            m["repeat"] == list(REPEAT), "training settings")
    require(m["data"] == digest(folder / "data.json") and
            read(folder / "data.json") == design, "dataset or order mismatch")
    return m


def check_steps(folder, cell, expected):
    rows = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
    require(len(rows) == 512 and [v["batch"] for v in rows] == expected, "batch order")
    offset = [0.]*4
    for step, row in enumerate(rows, 1):
        require(row["step"] == step and math.isfinite(row["loss"]), "training trace")
        if cell["arm"] != "dense":
            counts = row["counts"]
            require(len(counts) == 4 and sum(counts) == 768 and min(counts) >= 0 and
                    max(counts) <= 384 and 0 <= row["dropped"] <= 768, "demand")
            if cell["arm"] == "bias":
                for expert, n in enumerate(counts):
                    offset[expert] += .01*((n < 192) - (n > 192))
            require(row["bias"] == offset, "bias history")
    return {k: [v[k] for v in rows] for k in ("loss", "counts", "dropped") if k in rows[0]}


def check_cell(folder, seed, arm, data, train, batches):
    r = read(folder / "cell.json")
    require((r["seed"], r["arm"], r["steps"], r["positions"]) ==
            (seed, arm, 512, 196608) and r["first_update_max_error"] <= 1e-12 and
            r["feedback"] == (512 if arm == "bias" else 0), "fit identity")
    require(r["train_ids"] == identity(train) and r["paired_ids"] == identity(train[:, 1:])
            and r["trace"] == digest(folder / "steps.jsonl") and
            r["test_rows"] == digest(folder / "test.json"), "cell hashes")
    trace = check_steps(folder, r, batches)
    require([v["step"] for v in r["valid"]] == STEPS and
            all(v["n"] == 256 and 0 <= v["correct29"] <= v["correct4"] <= 256 and
                v["requests11"] == (0 if arm == "dense" else 512) and
                math.isfinite(v["nll"]) for v in r["valid"]), "curve")
    model = decoder(arm, seed)
    require(r["initial"] == identity(model.state_dict()) and
            r["config"] == asdict(model.cfg), "initial model")
    saved = torch.load(folder / "last.pt", weights_only=True)
    require(r["checkpoint"] == identity(saved) and saved["step"] == 512 and
            saved["config"] == r["config"] and (saved["seed"], saved["arm"]) == (seed, arm),
            "checkpoint")
    opt = saved["optimizer"]
    require(len(opt["param_groups"]) == 1 and
            all(opt["param_groups"][0][k] == v for k, v in ADAMW.items()) and
            len(opt["state"]) == len(list(model.parameters())) and
            all(state["step"].item() == 512 for state in opt["state"].values()), "AdamW")
    model.load_state_dict(saved["model"], strict=True)
    valid, _ = evaluate(model, data["valid"], arm)
    require(r["valid"][-1] == dict(valid, step=512), "last validation")
    details = read(folder / "test.json")
    for tag in ("original", "rotated"):
        result, rows = evaluate(model, data["test"], arm, tag == "rotated")
        require(r[tag] == result and details[tag] == rows and result["n"] == 256 and
                result["requests11"] == (0 if arm == "dense" else 512), "test replay")
    base, changed = details["original"], details["rotated"]
    require(base["targets"] == changed["targets"], "changed test labels")
    if arm == "masked":
        require(base == changed and all(v["correct4"] == 64 and v["correct29"] <= 64
                                        for v in r["valid"]), "mask")
    else:
        # Full cue expansion makes the rotation an exact permutation within fillers.
        perm = [4*(i//4) + (i+1) % 4 for i in range(256)]
        for key in ("pred29", "pred4", "ids11", "keep11"):
            if key in base:
                require(changed[key] == [base[key][j] for j in perm], "rotation")
    return r, trace, details


def validate(src):
    data, design = dataset()
    fit, replay = src / "fit", src / "replay"
    m = check_run(fit, CELLS, design)
    again = check_run(replay, [REPEAT], design)
    key = f"{REPEAT[0]}-{REPEAT[1]}"
    require(again["env"] == m["env"] and again["started"] != m["started"] and
            again["cells"][key] == m["cells"][key], "replay run")
    for name in ("cell.json", "steps.jsonl", "test.json"):
        require(digest(fit / key / name) == digest(replay / key / name), "replayed trace")
    require(identity(torch.load(replay / key / "last.pt", weights_only=True)) ==
            identity(torch.load(fit / key / "last.pt", weights_only=True)), "replayed state")
    cells, raw, ids = {}, {}, {}
    for arm in CONDITIONS:
        x, y = present(data["train"], arm)
        ordered = torch.cat([x, y[:, None]], 1)[torch.tensor(design["orders"]).flatten()]
        ids[arm] = ordered, [identity(t) for t in ordered.split(BATCH)]
    for seed, arm in CELLS:
        cell = f"{seed}-{arm}"
        require(m["cells"][cell] == digest(fit / cell / "cell.json"), "cell digest")
        r, trace, detail = check_cell(fit / cell, seed, arm, data, *ids[arm])
        cells[seed, arm] = r
        raw[cell] = dict(training=trace, test=detail)
    for seed in SEEDS:
        group = [cells[seed, a] for a in CONDITIONS]
        require(len({v["common"] for v in group}) == 1 and
                len({v["initial"] for v in group[1:]}) == 1 and
                len({v["train_ids"] for v in group[:-1]}) == 1, "initial pairing")
    require(len({v["paired_ids"] for v in cells.values()}) == 1 and
            len({v["common"] for v in cells.values()}) == len(SEEDS) and
            sum(v["positions"] for v in cells.values()) == 3_932_160, "grid pairing")
    controls = dict(filler_draws=design["draws"], split_ids=design["split_ids"],
                    fillers={k: len(v) for k, v in design["fillers"].items()},
                    target_counts={k: dict(Counter(y.tolist())) for k, (_, y) in data.items()},
                    train_positions=sum(v["positions"] for v in cells.values()),
                    train_targets=sum(v["positions"]//12 for v in cells.values()),
                    test_targets_per_condition=256*len(cells),
                    test_requests11_per_condition=sum(v["original"]["requests11"]
                                                      for v in cells.values()),
                    uniform_nll=math.log(4), uniform_accuracy=.25,
                    visible_copy_nll=0., visible_copy_accuracy=1.,
                    matched_initial_and_training_inputs=True, validated_last_states=len(cells),
                    masked_identical_across_labels=True, rotation_permutation=True,
                    replay_cell=key, repeat_identical=True,
                    replay_files={name: digest(replay / key / name)
                                  for name in ("cell.json", "steps.jsonl", "test.json", "last.pt")},
                    checkpoint_file_identical=(digest(fit / key / "last.pt") ==
                                               digest(replay / key / "last.pt")))
    return cells, controls, dict(design=design, cells=raw), m, again


def measures(row):
    out = dict(nll=row["nll"], accuracy4=row["correct4"]/row["n"],
               accuracy29=row["correct29"]/row["n"], next_cue29=row["next_cue29"]/row["n"])
    if row["requests11"]:
        out.update(drop_fraction=row["dropped11"]/row["requests11"],
                   empty_fraction=row["empty11"]/row["n"])
    return out


def describe(v, samples):
    values = sorted(sum(v[i] for i in draw)/len(draw) for draw in samples)

    def quantile(q):
        pos = (len(values)-1)*q
        j = int(pos)
        return values[j] + (pos-j)*(values[j+1]-values[j])

    return dict(paired=v, mean=fmean(v), sd=stdev(v), percentile95=[quantile(.025), quantile(.975)])


def summarize(cells):
    rng = Random(305)
    draws = [rng.choices(range(len(SEEDS)), k=len(SEEDS)) for _ in range(10_000)]
    summary = dict(seed_order=list(SEEDS), primary="shared_minus_masked.accuracy29",
                   test={}, contrasts={})
    for arm in CONDITIONS:
        rows = [cells[seed, arm] for seed in SEEDS]
        block = {}
        for tag in ("original", "rotated"):
            values = [measures(r[tag]) for r in rows]
            block[tag] = {k: fmean(v[k] for v in values) for k in values[0]}
            block[tag].update({k: sum(r[tag][k] for r in rows) for k in
                               ("n", "requests11", "correct4", "correct29", "dropped11", "empty11")
                               if rows[0][tag][k] is not None})
        summary["test"][arm] = block

    def compare(name, left, right):
        pairs = [(measures(cells[s, left[0]][left[1]]),
                  measures(cells[s, right[0]][right[1]])) for s in SEEDS]
        summary["contrasts"][name] = {
            k: describe([a[k]-b[k] for a, b in pairs], draws)
            for k in pairs[0][0] if k in pairs[0][1]}

    for a in CONDITIONS:
        compare(a+"_rotation", (a, "rotated"), (a, "original"))
    for a, b in [("shared", "masked"), ("bias", "shared"), ("shared", "dense"),
                 ("bias", "dense"), ("dense", "masked"), ("bias", "masked")]:
        compare(a+"_minus_"+b, (a, "original"), (b, "original"))
    return summary


def plot(cells, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    ink, accent = "#171717", "#A61E3C"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .6, "pdf.fonttype": 42, "text.color": ink})
    fig, axes = plt.subplots(1, 3, figsize=(8, 3.35), sharey=True)
    fig.subplots_adjust(left=.085, right=.976, top=.77, bottom=.24, wspace=.16)
    for ax, arm in zip(axes, CONDITIONS[:3], strict=True):
        for source, color, style, marker in [(arm, accent, "-", "o"),
                                             ("masked", ink, "--", "s")]:
            series = [[100*r["correct29"]/r["n"] for r in cells[seed, source]["valid"]]
                      for seed in SEEDS]
            by_step = list(zip(*series, strict=True))
            ax.fill_between(STEPS, list(map(min, by_step)), list(map(max, by_step)),
                            color=color, alpha=.12, lw=0)
            ax.plot(STEPS, list(map(fmean, by_step)), color=color, linestyle=style, lw=1.5,
                    marker=marker, markersize=3.4, mfc="white", markevery=[0, 1, 2, 4, 8, 16, 20, 28])
        ax.set_xscale("symlog", base=2, linthresh=8, linscale=.65)
        ticks = [0, 8, 16, 32, 64, 128, 256, 512]
        ax.set_xticks(ticks, labels=ticks)
        ax.set_yticks(range(0, 101, 25))
        ax.tick_params(length=2, pad=4, labelsize=8)
        ax.set_xlim(-.65, 548)
        ax.set_ylim(-4, 105)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#CCCCCC", lw=.45)
        ax.set_title(arm.capitalize(), fontweight="bold", fontsize=10, pad=7)
    axes[0].set_ylabel("Validation accuracy (%)", labelpad=5)
    fig.text(.52, .098, "Training update  ·  step count doubles after 8", ha="center")
    fig.text(.52, .025, "Lines show five-seed means. Shading spans the observed range.",
             fontsize=8, ha="center")
    fig.legend([Line2D([], [], color=accent, marker="o", mfc="white", markersize=4),
                Line2D([], [], color=ink, ls="--", marker="s", mfc="white", markersize=4)],
               ["Visible cue", "Masked Shared"], ncol=2, frameon=False, loc="upper center",
               bbox_to_anchor=(.52, 1.005))
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None,
                                "Title": "Study B · Final-position accuracy over 29 symbols"})
    plt.close(fig)


def report(src, dest):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cells, controls, raw, fit, replay = validate(src)
    results = summarize(cells)
    dest.mkdir(exist_ok=True, parents=True)
    names = ["controls.json", "summary.json", "cells.jsonl", "raw.json.gz", "accuracy.pdf"]
    require(all(not (dest / f).exists() for f in [*names, "manifest.json"]),
            "choose a clean evidence directory")
    write(dest / names[0], controls)
    write(dest / names[1], results)
    with (dest / names[2]).open("x") as f:
        for cell in CELLS:
            print(dump(cells[cell]), file=f)
    with (dest / names[3]).open("xb") as f:
        f.write(gzip.compress(dump(raw).encode(), mtime=0))
    plot(cells, dest / names[4])
    import matplotlib
    write(dest / "manifest.json", dict(
        fit=fit, replay=replay, matplotlib=matplotlib.__version__,
        analysis=digest(Path(__file__)), artifacts={n: digest(dest / n) for n in names}))
    print("Study B verified", controls)
    print("Shared minus masked, 29 symbols", results["contrasts"]["shared_minus_masked"]["accuracy29"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Study folder containing fit and replay")
    p.add_argument("dest", type=Path, help="Evidence folder with no previous outputs")
    args = p.parse_args()
    os.environ.setdefault("MPLCONFIGDIR", str(args.source.resolve() / "matplotlib"))
    report(args.source, args.dest)
