"""C032 D. Run the frozen last-FFN equivalence gate, pilot and timed launches."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import json
from hashlib import sha256
import os
from pathlib import Path
import platform
from random import Random
import resource
import subprocess
import sys
from time import perf_counter_ns

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
if __name__ == "__main__":
    for key in THREAD_VARS:
        os.environ[key] = "1"

import torch
from positions import load
from step_01_plan import ARMS, D, E, H, T
from step_02_data import split, shift
from step_05_probe import REF, select
from torch_engine import build, choose, plan

BOOK = Path(__file__).resolve().parents[2]
PROTOCOL = BOOK.parents[1]/"reports/C032/D/protocol.md"
SHAPES = ARMS[:5]
CELLS = [(arm.name, b, c) for arm in SHAPES for b in (1, 4, 16)
         for c in ((3, 6, 12) if arm.k else (0,))]
SEEDS = (304, 305, 306)
MODES = ("inference", "forward_backward")
METHODS = ("padded", "grouped", "all")
FIELDS = ("arm", "batch", "quota", "mode", "method", "block", "order", "elapsed_ns")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def methods(arm):
    return METHODS if arm != "dense" else ("dense",)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def tensor_hash(x):
    return sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()


def identity():
    files = {Path(m.__file__).resolve() for m in tuple(sys.modules.values())
             if getattr(m, "__file__", None) and str(m.__file__).startswith(str(BOOK)+"/")}
    data = [REF/p for p in ("manifest.json", "probes.jsonl", "train.bin", "valid.bin")]
    data.extend(REF/f"states/17_{a.name}.json.gz" for a in SHAPES)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BOOK, text=True)
    return dict(git_head=head.strip(), protocol_sha256=digest(PROTOCOL),
                sources={str(p.relative_to(BOOK)): digest(p) for p in sorted(files)},
                inputs={str(p.relative_to(BOOK)): digest(p) for p in data})


def environment():
    return dict(python=platform.python_version(), platform=platform.platform(),
                machine=platform.machine(), torch=str(torch.__version__),
                torch_build=torch.__config__.show(), dtype="float64", device="cpu",
                threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                thread_environment={k: os.environ[k] for k in THREAD_VARS})


@torch.no_grad()
def inputs():
    train, valid = split()
    require((len(train), len(valid), len(set(train+valid))) == (48, 16, 64), "Split")
    for rows, name in ((train, "train"), (valid, "valid")):
        require(b"".join(rows) == (REF/f"{name}.bin").read_bytes(), name)
    ids = torch.tensor([list(x) for x in shift(valid)[0]])
    probes = list(map(json.loads, (REF/"probes.jsonl").read_text().splitlines()))
    cases = {}
    for arm in SHAPES:
        model = build(arm, 17).eval()
        w, b = load(REF, 17, arm)
        state = {name: torch.tensor(w[name], dtype=torch.double).reshape_as(value)
                 for name, value in model.named_parameters()}
        require(len(w) == len(state), "Parameter names")
        for index, row in b.items():
            state[f"blocks.{index}.ffn.bias"] = torch.tensor(row, dtype=torch.double)
        model.load_state_dict(state, strict=True)
        h = model.blocks[0](model.embed(ids))[0]
        last = model.blocks[-1]
        z = last.norm2(h + last.attn(last.norm1(h)))
        require(z.shape == (16, T, D) and z.dtype == torch.double, "Last FFN inputs")
        probe = select(probes, 17, 48, arm.name) if arm.k else None
        for name, batch, cap in CELLS:
            if name != arm.name:
                continue
            x = z[:batch].detach()
            g = torch.randn(x.shape, dtype=x.dtype, generator=torch.Generator().manual_seed(303))
            cases[name, batch, cap] = (arm, last.ffn, x, g, probe)
    require(len(cases) == len(set(CELLS)) == len(CELLS) == 39, "Study D design")
    return cases, [list(row) for row in valid]


def run(layer, z, method):
    """Return output and route trace. The measured paths include routing and combine."""
    if method == "dense":
        return layer(z), None
    if method == "padded":
        p = layer.parts(z)
        return p.shared + p.routed, (p.ids, p.gates, p.keep)

    x = z.flatten(0, 1)
    ids, gates = choose(layer.router(x), layer.bias, layer.cfg.k)
    if not gates.isfinite().all():  # same gate guard as Chapter 6 dispatch
        raise ValueError("Nonfinite gates")
    p = plan(ids, len(z), E, layer.c)
    rows = p.r // layer.cfg.k
    experts = ids.flatten()[p.r]
    scales = gates.flatten()[p.r, None]
    out = torch.zeros_like(x)
    if method == "grouped":
        for e, expert in enumerate(layer.bank):
            where = (experts == e).nonzero().flatten()
            if where.numel():
                idx = rows.index_select(0, where)
                y = expert(x.index_select(0, idx))
                out.index_add_(0, idx, scales.index_select(0, where) * y)
    elif method == "all":
        values = torch.stack([expert(x) for expert in layer.bank])
        out.index_add_(0, rows, scales * values[experts, rows])
    else:
        raise ValueError(method)
    return layer.shared(z) + out.reshape_as(z), (ids, gates, p.keep)


def max_error(got, expected):
    require(got.shape == expected.shape and got.dtype == expected.dtype == torch.double,
            "Different shape or precision")
    error = float((got.detach() - expected.detach()).abs().max())
    require(error <= 1e-10, f"Numerical mismatch {error}")
    return error


def check_trace(trace, probe, cap, batch):
    if probe is None:
        require(trace is None, "Unexpected router")
        return [], 0.
    ids, gates, mask = trace
    n = batch*T
    require(ids.tolist() == probe["ids"][:n], "Ordered expert IDs")
    error = max_error(gates, gates.new_tensor(probe["gates"][:n]))
    accepted = [0]*E
    for i, (pair, flags) in enumerate(zip(ids.tolist(), mask.tolist(), strict=True)):
        if i % T == 0:
            used = [0]*E
        admitted = []
        for e, keep in zip(pair, flags, strict=True):
            require(keep == (used[e] < cap), "Quota violation")
            if keep:
                used[e] += 1
                accepted[e] += 1
                admitted.append(e)
        if cap == 6:
            require(admitted == probe["served"][i], "Scalar admissions")
    require(len(ids) == n and (cap != T or mask.all()), "Missing requests")
    return accepted, error


def costs(arm, batch, cap, method, accepted, layer):
    n = batch*T
    common = n * (D*E + 3*D*arm.s if arm.k else 3*D*H)
    one = 3*D*arm.r
    kept = sum(accepted)
    issued = {"dense": 0, "padded": batch*E*cap, "grouped": kept, "all": n*E}[method]
    stored, _, router = arm.costs()
    require(sum(w.numel() for w in layer.parameters()) == stored + router, "Weight count")
    skipped = accepted.count(0) if method == "grouped" else 0
    return dict(requests=n*arm.k, accepted=kept, issued_rows=issued,
                accepted_mac=common+kept*one, issued_mac=common+issued*one,
                cold_weight_bytes=8*(stored+router-skipped*one),
                packed_activation_bytes=8*issued*D*(1 if method == "all" else 2))


def snapshot(layer, x, g, method, probe, cap):
    layer.zero_grad(set_to_none=True)
    z = x.detach().requires_grad_()
    layer.train()
    if method == "reference":
        # Compare with the unchanged reader model, including its padded dispatch.
        y = layer(z)
        trace = None
        if probe is not None:
            with torch.no_grad():
                p = layer.parts(z)
                trace = (p.ids, p.gates, p.keep)
        forward = 0.
    else:
        y, trace = run(layer, z, method)
        layer.eval()
        with torch.no_grad():
            prediction, decisions = run(layer, x, method)
            check_trace(decisions, probe, cap, len(x))
            forward = max_error(y, prediction)
    accepted, gate = check_trace(trace, probe, cap, len(x))
    y.backward(g)
    require(z.grad is not None, "Missing input gradient")
    grads = {}
    missing = []
    for name, param in layer.named_parameters():
        if param.grad is None:
            require(name.startswith("bank.") and accepted[int(name.split(".")[1])] == 0,
                    f"Missing used gradient {name}")
            missing.append(name)
            grads[name] = torch.zeros_like(param)
        else:
            grads[name] = param.grad
    return y.detach(), z.grad, grads, accepted, gate, forward, missing


def check(cases):
    checks = []
    for cell, (arm, layer, x, g, probe) in cases.items():
        name, batch, cap = cell
        if arm.k:
            layer.c = cap
        y0, dx0, params0, rows0, *_ = snapshot(layer, x, g, "reference", probe, cap)
        for method in methods(name):
            y, dx, params, rows, gate, forward, missing = snapshot(layer, x, g, method, probe, cap)
            require(rows == rows0 and params.keys() == params0.keys(), "Reference mismatch")
            err = max(max_error(params[p], params0[p]) for p in params)
            checks.append(dict(arm=name, batch=batch, quota=cap, method=method,
                accepted_by_expert=rows, parameters=len(params), unused_gradients=missing,
                input_sha256=tensor_hash(x), upstream_sha256=tensor_hash(g),
                output_sha256=tensor_hash(y), gate_error=gate, inference_error=forward,
                output_error=max_error(y, y0), input_error=max_error(dx, dx0),
                parameter_error=err, **costs(arm, batch, cap, method, rows, layer)))
    require(len(checks) == 111, "Missing check")
    return checks


def schedule(seed):
    rng = Random(seed)
    pairs = [(cell, mode) for cell in CELLS for mode in MODES]
    rng.shuffle(pairs)
    for cell, mode in pairs:
        for block in (range(-2, 3) if seed == 300 else range(-10, 51)):
            order = list(methods(cell[0]))
            rng.shuffle(order)
            for place, method in enumerate(order):
                yield (*cell, mode, method, block, place)


def timings(cases, seed):
    rows = []
    for name, batch, cap, mode, method, block, order in schedule(seed):
        arm, layer, x, g, _ = cases[name, batch, cap]
        if arm.k:
            layer.c = cap
        backward = mode == MODES[1]
        layer.train(backward)
        layer.zero_grad(set_to_none=True)
        z = x.detach().requires_grad_(backward)
        with torch.set_grad_enabled(backward):
            start = perf_counter_ns()
            y, trace = run(layer, z, method)
            if backward:
                y.backward(g)
            elapsed = perf_counter_ns() - start
        require(elapsed > 0, "Nonpositive time")
        rows.append((name, batch, cap, mode, method, block, order, elapsed))
        del y, trace, z
    return rows


def save(path, data):
    with path.open("x") as out:
        json.dump(data, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


def stage(folder, action):
    started = datetime.now(timezone.utc).isoformat()
    start = perf_counter_ns()
    seed = {"check": None, "pilot": 300}.get(action)
    if action.isdigit():
        seed = int(action)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    cases, valid = inputs()
    snapshot_id = dict(identity=identity(), environment=environment(), valid=valid,
                       checkpoints=[asdict(a) for a in SHAPES], seed=17, step=48,
                       upstream_seed=303, audit_cell=list(Random(307).choice(CELLS)),
                       effective_alpha=0., effective_gamma=0.)
    if action != "check":
        previous = json.loads((folder/"manifest.json").read_text())
        require(previous == snapshot_id, "Environment or source changed since checks")
    checks = check(cases)
    if action == "check":
        save(folder/"manifest.json", snapshot_id)
        save(folder/"checks.json", checks)
    else:
        require(checks == json.loads((folder/"checks.json").read_text()),
                "Independent check differs")
        previous = "check" if seed == 300 else "pilot" if seed == SEEDS[0] else str(seed-1)
        meta = json.loads((folder/f"{previous}.json").read_text())
        require(meta["success"] and meta["checks_sha256"] == digest(folder/"checks.json")
                and meta["manifest_sha256"] == digest(folder/"manifest.json"), "Previous stage")
        rows = timings(cases, seed)
        with gzip.open(folder/f"{action}.csv.gz", "xt") as out:
            writer = csv.writer(out)
            writer.writerow(FIELDS)
            writer.writerows(rows)
        require(len(rows) == 222*(5 if seed == 300 else 61), "Missing calls")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        rss *= 1024
    require(rss < 2_000_000_000, "Peak RSS exceeds target")
    record = dict(success=True, start_utc=started, order_seed=seed, pid=os.getpid(),
                  peak_rss_bytes=rss, elapsed_s=(perf_counter_ns()-start)*1e-9,
                  manifest_sha256=digest(folder/"manifest.json"),
                  checks_sha256=digest(folder/"checks.json"), passed=len(checks),
                  command=[Path(sys.argv[0]).name, *sys.argv[1:]])
    if seed is not None:
        record.update(calls=len(rows), timing_sha256=digest(folder/f"{action}.csv.gz"))
    save(folder/f"{action}.json", record)
    print(action, record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("action", choices=("check", "pilot", *map(str, SEEDS)))
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    require(not (args.folder/f"{args.action}.json").exists(), "Choose a new output")
    try:
        stage(args.folder, args.action)
    except Exception as exc:
        with (args.folder/"failures.jsonl").open("a") as log:
            print(json.dumps(dict(stage=args.action, reason=repr(exc))), file=log)
        raise

