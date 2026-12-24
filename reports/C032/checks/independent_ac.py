"""Check A and C from the saved weights using the ordinary Chapter 11 decoder.

From the repository root, run this script with moefs and redirect stdout to a
fresh JSON file. It expects the 240 original .npz states under build/c032/A.
No fitter, intervention helper or analysis code is imported.
"""
import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from dataclasses import replace
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
import platform
from random import Random
from statistics import fmean, stdev
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve()
EVIDENCE = HERE.parents[1]
ROOT = EVIDENCE.parents[1]
STATES = ROOT / "build/c032/A/states"
sys.path.insert(0, str(ROOT / "book/saim/ch11/01_main-chapter-code"))
from torch_engine import build
from step_01_plan import ARMS

ABC = " .\nabcdefghijklmnopqrstuvwxyz"
NAMES = "ada ben cal dia".split()
VERBS = "sees gets buys uses".split()
NOUNS = "fox dog cat hen".split()
SEEDS = (17, 29, 43, 61, 83, 97, 109, 127, 149, 167, 181, 199)
TOL = 1e-12


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def index(path):
    records = {}
    with gzip.open(path) as stream:
        for row in map(json.loads, stream):
            key = row["fold"], row["seed"], row["arm"]
            require(key not in records, "duplicate cell")
            records[key] = row
    return records


def verify_design():
    splits = json.loads((EVIDENCE / "A/splits.json").read_text())
    valid = {}
    gap = 0.
    for fold in range(4):
        split = splits[str(fold)]
        for label in ("train", "valid"):
            sentences = [
                f"{NAMES[i]} {VERBS[j]} {NOUNS[k]}."
                for i, j, k in product(range(4), repeat=3)
                if ((i+j+fold) % 4 == k) == (label == "valid")]
            require([[ABC.index(c) for c in s] for s in sentences] == split[label],
                    "fold assignment")
        for epoch in range(4):
            order = list(range(48))
            Random(101+epoch).shuffle(order)
            require(order == split["orders"][epoch], "shuffle")
        for n in range(3):
            # Brute-force training matches for each held-out query.
            losses = []
            for t in range(12):
                context = slice(max(0, t+1-n), t+1)
                for row in split["valid"]:
                    group = [s[t+1] for s in split["train"] if s[context] == row[context]]
                    losses.append(-math.log(
                        (.01+group.count(row[t+1]))/(len(group)+29*.01)))
            require(len(losses) == 192, "count baseline denominator")
            gap = max(gap, abs(fmean(losses)-split["counts"][n]["nll"]))
        valid[fold] = torch.tensor(split["valid"])
    require(gap < TOL, "count reference")
    return valid, gap


def estimate(effects, target):
    require(set(effects) == set(product(range(4), SEEDS)), "incomplete effects")
    values = [fmean(effects[f, s] for f in range(4)) for s in SEEDS]
    rng = Random(301)
    boot = [fmean(rng.choices(values, k=12)) for _ in range(10_000)]
    interval = np.percentile(boot, [2.5, 97.5]).tolist()
    result = dict(mean=fmean(values), sd=stdev(values), interval=interval, seeds=values,
                  folds=[fmean(effects[f, s] for s in SEEDS) for f in range(4)])
    for key, v in result.items():
        require(np.max(np.abs(np.asarray(v)-target[key])) < TOL, f"paired {key}")
    return result


def nll(logits, targets):
    return torch.nn.functional.cross_entropy(
        logits.transpose(1, 2), targets, reduction="none")


@torch.inference_mode()
def verify():
    a = index(EVIDENCE / "A/observations.jsonl.gz")
    c = index(EVIDENCE / "C/interventions.jsonl.gz")
    require(set(a) == set(product(range(4), SEEDS, ("dense", "shared", "bias", "aux", "both"))),
            "A grid")
    require(set(c) == set(product(range(4), SEEDS, ("shared", "bias"))), "C grid")
    models = {arm.name: arm for arm in ARMS}
    models["both"] = replace(models["shared"], name="both", mode="both")
    data, count_gap = verify_design()
    a_max = c_max = strata_max = 0.
    a_num = c_num = 0
    losses, pooled = {}, {}
    for (fold, seed, arm), row in a.items():
        model = build(models[arm], seed).eval()
        x, y = data[fold][:, :-1], data[fold][:, 1:]
        with np.load(STATES / f"{fold}-{seed}-{arm}.npz", allow_pickle=False) as saved:
            model.load_state_dict({k: torch.tensor(v) for k, v in saved.items()})
        require(set(row["scores"]) == ({"6"} if arm == "dense" else {"3", "6", "9", "12"}),
                "quota coverage")
        for cap, score in row["scores"].items():
            if arm != "dense":
                model.blocks[1].ffn.c = int(cap)
            out = model(x)
            base = nll(out, y)
            mass = out.softmax(-1)[:, 8, [ABC.index(w[0]) for w in NOUNS]].sum(1)
            require(base.numel() == 192 and base.isfinite().all() and (mass > 0).all(),
                    "score denominator")
            a_num += 1
            a_max = max(a_max, abs(base.mean().item()-score["nll"]),
                        np.max(np.abs(mass.numpy()-score["noun_mass"])),
                        np.max(np.abs((base[:, 8]+mass.log()).numpy()-score["conditional_nll"])),
                        np.max(np.abs(-mass.log().numpy()-score["support_nll"])))
            if (fold, seed, arm) not in c or cap not in ("6", "12"):
                continue
            ref = c[fold, seed, arm]["capacities"][0 if cap == "6" else 1]
            require(ref["cap"] == int(cap) and
                    [tuple(v["pair"]) for v in ref["swaps"]] == list(combinations(range(4), 2)),
                    "swap grid")
            if cap == "6":
                losses[fold, seed, arm] = base.mean().item()
            bank = model.blocks[-1].ffn.bank
            effects = []
            for swap in ref["swaps"]:
                # Move modules in memory and rerun the full decoder.
                i, j = swap["pair"]
                bank[i], bank[j] = bank[j], bank[i]
                delta = nll(model(x), y)-base
                bank[i], bank[j] = bank[j], bank[i]
                require(delta.isfinite().all(), "swap loss")
                c_num += 1
                effects.append(delta.mean().item())
                c_max = max(c_max, abs(effects[-1]-swap["delta"]))
                for idx, word in enumerate(VERBS):
                    selected = [u for u, example in enumerate(x)
                                if "".join(ABC[ch] for ch in example[4:8]) == word]
                    require(len(selected) == 4, "verb stratum")
                    gap = delta[selected].mean(0).numpy()-swap["verb_position"][idx]
                    strata_max = max(strata_max, np.max(np.abs(gap)))
            if cap == "6" and arm == "bias":
                pooled[fold, seed] = fmean(effects)
    require(a_num == 816 and c_num == 1152 and max(a_max, c_max, strata_max) < TOL,
            "independent validation")
    paired = {(f, s): losses[f, s, "bias"]-losses[f, s, "shared"]
              for f, s in product(range(4), SEEDS)}
    a_ref = json.loads((EVIDENCE / "A/summary.json").read_text())["primary"]["nll"]
    c_ref = json.loads((EVIDENCE / "C/summary.json").read_text())["pooled"]["bias_6"]
    inputs = [HERE] + [EVIDENCE / p for p in (
        "A/observations.jsonl.gz", "A/splits.json", "A/summary.json",
        "C/interventions.jsonl.gz", "C/summary.json")]
    return dict(
        passed=True, tolerance=TOL, seed_order=SEEDS,
        python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
        threads=torch.get_num_threads(), dtype="float64", device="cpu",
        sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in inputs},
        A=dict(states=len(a), terminal_scores=a_num, max_nll_or_noun_gap=float(a_max),
               count_baselines=12, max_count_gap=count_gap, primary=estimate(paired, a_ref)),
        C=dict(states=len(c), full_decoder_swaps=c_num, max_delta_gap=c_max,
               max_verb_position_gap=float(strata_max), primary=estimate(pooled, c_ref)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps(verify(), indent=2, allow_nan=False))
