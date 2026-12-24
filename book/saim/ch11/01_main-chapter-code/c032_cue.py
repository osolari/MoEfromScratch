"""Study B. Fit all four cue conditions and replay one cell in a fresh process."""
import os

THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
for thread_var in THREADS:
    os.environ[thread_var] = "1"

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
from random import Random
import resource
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import torch
import torch.nn.functional as F

from step_01_plan import ARMS, SEEDS
from step_02_data import ABC
from torch_engine import build
from step_01_config import RouterBiasState, update_router_bias

ROOT = Path(__file__).resolve().parents[4]
PROTOCOL = ROOT / "reports/C032/B/PROTOCOL.md"
CONDITIONS = ("dense", "shared", "bias", "masked")
CELLS = [(seed, arm) for seed in SEEDS for arm in CONDITIONS]
REPEAT = Random(307).choice(CELLS)
ADAMW = dict(lr=.003, betas=(.9, .999), eps=1e-8, weight_decay=.01,
             foreach=False, fused=False)
STEPS = [*range(0, 129, 8), *range(160, 513, 32)]
FIRST = ABC.index("a")
MASK = ABC.index("m")
BATCH = 32


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def dump(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def write(path, obj):
    with path.open("x") as f:
        print(dump(obj), file=f)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def identity(value):
    """Hash decoded tensor data and metadata independently of storage names."""
    def encode(v):
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous()
            return [str(t.dtype), list(t.shape), sha256(t.numpy().tobytes()).hexdigest()]
        if isinstance(v, dict):
            return {str(k): encode(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [encode(x) for x in v]
        return v
    return sha256(dump(encode(value)).encode()).hexdigest()


def dataset():
    r = Random(302)
    fillers = {}
    draws = 0
    while len(fillers) < 640:
        draws += 1
        fillers["".join(r.choice("efghijkl") for _ in range(11))] = None
    strings = list(fillers)
    splits = {"train": strings[:512], "valid": strings[512:576], "test": strings[576:]}
    data = {}
    for split, group in splits.items():
        rows = [[ABC.index(c) for c in cue + filler + cue]
                for filler in group for cue in "abcd"]
        t = torch.tensor(rows, dtype=torch.long)
        x, y = t[:, :12].clone(), t[:, 12].clone()
        require(len(rows) == (2048 if split == "train" else 256), "split size")
        require(torch.equal(x[:, 0], y) and
                y.tolist() == list(range(FIRST, FIRST+4))*len(group), "target order")
        require(((x[:, 1:] > FIRST+3) & (x[:, 1:] < MASK)).all(), "filler leakage")
        require(torch.equal(x[:, 1:], x[::4, 1:].repeat_interleave(4, 0)),
                "unpaired filler")
        data[split] = x, y
    actual = torch.cat([x[::4, 1:] for x, _ in data.values()])
    require(actual.unique(dim=0).size(0) == 640, "cross-split or within-split repeat")
    order = []
    for epoch in range(8):
        ids = list(range(2048))
        Random(400+epoch).shuffle(ids)
        require(sorted(ids) == list(range(2048)), "epoch membership")
        order.append(ids)
    return data, dict(fillers=splits, draws=draws, alphabet=ABC, orders=order,
                      split_ids={k: identity(v) for k, v in data.items()})


def present(pair, arm, rotate=False):
    x, y = pair
    shown = x.clone()
    if rotate:
        shown[:, 0] = FIRST + (x[:, 0] - FIRST + 1) % 4
    if arm == "masked":
        shown[:, 0] = MASK
    expected = [MASK]*4 if arm == "masked" else (
        [4, 5, 6, 3] if rotate else [3, 4, 5, 6])
    require(shown[:, 0].tolist() == expected*(len(y)//4) and
            torch.equal(shown[:, 1:], x[:, 1:]) and torch.equal(y, x[:, 0]),
            "input intervention or label changed")
    return shown, y


def decoder(arm, seed):
    name = "shared" if arm == "masked" else arm
    model = build(next(a for a in ARMS if a.name == name), seed)
    c = model.cfg
    require((c.vocab, c.context, c.width, c.heads, c.layers, c.hidden) ==
            (29, 12, 16, 2, 2, 64) and c.prefix == (2 if arm == "dense" else 1),
            "decoder dimensions")
    require(c.alpha == 0 and c.gamma == (.01 if arm == "bias" else 0) and
            c.balance == ("bias" if arm == "bias" else "none"), "coefficients")
    if arm != "dense":
        require((c.experts, c.k, c.routed, c.shared, c.shared_width, c.capacity) ==
                (4, 2, 16, 1, 32, 6) and model.blocks[-1].ffn.c == 6, "router")
    require(not any(isinstance(m, torch.nn.Dropout) for m in model.modules()) and
            all(p.device.type == "cpu" and p.dtype == torch.double
                for p in model.parameters()), "dtype, device or dropout")
    return model


def predict(model, x):
    """Observe the actual routed IDs and admissions, with no second decoder pass."""
    layer = model.blocks[-1].ffn
    seen, raw, paths = [], [], []
    with ExitStack() as hooks:
        hooks.enter_context(model.embed.register_forward_pre_hook(
            lambda module, args: seen.append(args[0])))
        if model.blocks[-1].sparse:
            original = layer.parts

            def measure(z):
                parts = original(z)
                paths.append((parts.ids.detach(), parts.keep.detach()))
                return parts

            hooks.enter_context(patch.object(layer, "parts", measure))
            hooks.enter_context(layer.router.register_forward_hook(
                lambda module, args, out: raw.append(out.detach())))
        logits = model(x)[:, 11]
    require(len(seen) == 1 and torch.equal(seen[0], x) and x.shape[1] == 12,
            "embedding inputs")
    require(logits.shape == (len(x), 29) and logits.isfinite().all(), "logits")
    if not model.blocks[-1].sparse:
        return logits, None, None
    ((ids, keep),) = paths
    expected = (raw[0].sigmoid()+layer.bias).argsort(dim=1, descending=True,
                                                    stable=True)[:, :2]
    require(torch.equal(ids, expected), "requested IDs")
    requests = ids.reshape(len(x), 12, 2)
    ranks = F.one_hot(requests, 4).sum(dim=2).cumsum(dim=1).gather(2, requests)
    require(torch.equal(keep.view_as(ranks), ranks <= 6), "chronological admissions")
    return logits, ids, keep


@torch.no_grad()
def evaluate(model, pair, arm, rotate=False):
    x, y = present(pair, arm, rotate)
    model.eval()
    frozen = identity(model.state_dict())
    logits, ids, keep = predict(model, x)
    require(frozen == identity(model.state_dict()), "evaluation changed model")
    nll = F.cross_entropy(logits, y, reduction="none")
    pred = logits.argmax(1)
    cue_pred = FIRST + logits[:, FIRST:FIRST+4].argmax(1)
    record = dict(n=len(y), nll=nll.mean().item(), correct29=(pred == y).sum().item(),
                  correct4=(cue_pred == y).sum().item(),
                  next_cue29=(pred == FIRST+(y-FIRST+1) % 4).sum().item(),
                  requests11=0, dropped11=None, empty11=None)
    detail = dict(ids_sha256=identity((x, y)), logits_sha256=identity(logits),
                  targets=y.tolist(), nll=nll.tolist(), pred29=pred.tolist(),
                  pred4=cue_pred.tolist())
    if ids is not None:
        final = keep.reshape(len(y), 12, 2)[:, 11]
        record.update(requests11=final.numel(), dropped11=(~final).sum().item(),
                      empty11=(~final.any(1)).sum().item())
        detail.update(routes_sha256=identity((ids, keep)),
                      ids11=ids.reshape(len(y), 12, 2)[:, 11].tolist(),
                      keep11=final.tolist())
    if arm == "masked":
        require(torch.equal(logits, logits[::4].repeat_interleave(4, 0)) and
                record["correct4"] == 64 and record["correct29"] <= 64 and
                record["nll"] >= math.log(4)-1e-12, "masked leakage")
    return record, detail


def fit(folder, seed, arm, data, orders):
    folder.mkdir()
    torch.manual_seed(seed)
    model = decoder(arm, seed)
    opt = torch.optim.AdamW(model.parameters(), **ADAMW)
    require(len(opt.param_groups) == 1 and
            all(opt.param_groups[0][k] == v for k, v in ADAMW.items()), "AdamW config")
    initial = model.state_dict()
    info = dict(seed=seed, arm=arm, config=asdict(model.cfg),
                parameters=sum(p.numel() for p in model.parameters()),
                initial=identity(initial), common=identity({
                    k: v for k, v in initial.items() if not k.startswith("blocks.1.ffn.")}))
    x, y = present(data["train"], arm)
    batches = torch.tensor(orders).reshape(-1, BATCH)
    seen = []
    layer = model.blocks[-1].ffn
    valid = [dict(step=0, **evaluate(model, data["valid"], arm)[0])]
    feedback = 0
    with (folder / "steps.jsonl").open("x") as log:
        for step, rows in enumerate(batches, start=1):
            model.train()
            opt.zero_grad(set_to_none=True)
            inputs, labels = x[rows], y[rows]
            seen.append(torch.cat([inputs, labels[:, None]], 1))
            logits, ids, keep = predict(model, inputs)
            loss = F.cross_entropy(logits, labels)
            require(loss.isfinite(), "nonfinite loss")
            loss.backward()
            record = dict(step=step, loss=loss.item(), batch=identity(seen[-1]))
            if step == 1:
                expected = [p.detach()*(1-.003*.01) - .003*p.grad/(p.grad.abs()+1e-8)
                            for p in model.parameters()]
            opt.step()
            if step == 1:
                error = max((p.detach()-q).abs().max().item()
                            for p, q in zip(model.parameters(), expected, strict=True))
                require(error <= 1e-12, "first AdamW update")
                info["first_update_max_error"] = error
            if ids is not None:
                counts = ids.flatten().bincount(minlength=4)
                before = layer.bias.clone()
                if arm == "bias":
                    update_router_bias(RouterBiasState(layer), counts, .01)
                    feedback += 1
                wanted = before + model.cfg.gamma * (192-counts).sign().double()
                require(counts.sum() == 768 and torch.equal(layer.bias, wanted),
                        "feedback from requested counts")
                record.update(routes=identity((ids, keep)), counts=counts.tolist(),
                              dropped=(~keep).sum().item(), bias=layer.bias.tolist())
            print(dump(record), file=log)
            if step in STEPS:
                valid.append(dict(step=step, **evaluate(model, data["valid"], arm)[0]))
    require(step == 512 and len(valid) == len(STEPS) and
            feedback == (512 if arm == "bias" else 0), "training schedule")
    actual = torch.cat(seen)
    indices = batches.flatten()
    require(torch.equal(actual[:, 1:12], data["train"][0][indices, 1:]) and
            torch.equal(actual[:, -1], data["train"][1][indices]), "pairing")
    require(len(opt.state) == len(list(model.parameters())) and
            all(s["step"].item() == step and s["exp_avg"].isfinite().all() and
                s["exp_avg_sq"].isfinite().all() for s in opt.state.values()),
            "optimizer steps")
    checkpoint = dict(seed=seed, arm=arm, step=step, config=info["config"],
                      model=model.state_dict(), optimizer=opt.state_dict())
    path = folder / "last.pt"
    torch.save(checkpoint, path)
    saved = torch.load(path, weights_only=True)
    require(identity(saved) == identity(checkpoint), "checkpoint round trip")
    final = decoder(arm, seed)
    final.load_state_dict(saved["model"], strict=True)
    info.update(steps=step, feedback=feedback, positions=len(actual)*12,
                train_ids=identity(actual), paired_ids=identity(actual[:, 1:]),
                checkpoint=identity(saved), trace=digest(folder / "steps.jsonl"),
                valid=valid)
    details = {}
    for tag in ("original", "rotated"):
        info[tag], details[tag] = evaluate(final, data["test"], arm, tag == "rotated")
    if arm == "masked":
        require(details["original"] == details["rotated"], "masked rotation")
    write(folder / "test.json", details)
    info["test_rows"] = digest(folder / "test.json")
    write(folder / "cell.json", info)
    return digest(folder / "cell.json")


def environment():
    sources = {Path(module.__file__).resolve() for module in tuple(sys.modules.values())
               if getattr(module, "__file__", None) and module.__file__.endswith(".py")}
    return dict(revision=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                sources={str(p.relative_to(ROOT)): digest(p)
                         for p in sources if p.is_relative_to(ROOT / "book/saim")},
                protocol=digest(PROTOCOL), python=platform.python_version(),
                platform=platform.platform(), torch=torch.__version__,
                numpy=__import__("numpy").__version__, dtype="float64", device="cpu",
                threads={key: os.environ[key] for key in THREADS},
                intraop=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                deterministic=torch.are_deterministic_algorithms_enabled())


def train(folder, repeat=False):
    folder.mkdir(parents=True)
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    grid = [REPEAT] if repeat else CELLS
    data, design = dataset()
    write(folder / "data.json", design)
    manifest = dict(env=environment(), data=digest(folder / "data.json"),
                    grid=grid, repeat=REPEAT, adamw=ADAMW, batch=BATCH,
                    started=datetime.now(timezone.utc).isoformat(), cells={})
    write(folder / "start.json", manifest)
    for seed, arm in grid:
        key = f"{seed}-{arm}"
        require(key not in manifest["cells"], "duplicate cell")
        print(f"Starting {key}", flush=True)
        manifest["cells"][key] = fit(folder / key, seed, arm, data, design["orders"])
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        manifest["peak_bytes"] = rss if sys.platform == "darwin" else rss*1024
        require(manifest["peak_bytes"] < 2_000_000_000, "peak RSS exceeded 2 GB")
        print(f"Complete {key} after {time.perf_counter()-start:.2f}s", flush=True)
    require(manifest["env"] == environment(), "sources or environment changed")
    manifest.update(elapsed_seconds=time.perf_counter()-start, failed=[])
    write(folder / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New folder under build/c032/B")
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    require(not out.exists() and out.is_relative_to(ROOT / "build/c032/B"),
            "output must be a new folder under build/c032/B")
    try:
        train(out, args.repeat)
    except BaseException:
        if out.is_dir():
            (out / "failure.txt").write_text(traceback.format_exc())
        raise
