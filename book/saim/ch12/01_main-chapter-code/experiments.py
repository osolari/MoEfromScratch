"""Regenerate Chapter 12. All deterministic comparisons precede the timers."""
import argparse
from collections import Counter
from copy import deepcopy
from itertools import combinations
import json
import os
from pathlib import Path
import platform
import sys
from source import (ABC, ARMS, BIAS, D, E, REF12, SEEDS, T, Trial, Scalar,
                    batches, checkpoint, prompts, shift, split)
from decoder import Decoder
from step_01_generate import Cache, generate
from step_02_batch import loads, profile
from step_03_cost import counts, macs, memory
from step_04_traffic import exchange, simulate
from step_05_compare import MODELS, ledger
from step_06_benchmark import measure, summarize, verify


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=1, sort_keys=True)
        f.write("\n")


def decode(texts):
    return [[ABC.index(t) for t in text[-T:]] for text in texts]


def prefix_check(seed):
    state = checkpoint(seed)
    before = deepcopy(state)
    model = Decoder(state)
    left, right = verify(model, 16, 6)
    texts = prompts(16)
    comparisons, largest = 0, 0.
    for r in right:
        ref = Trial(BIAS, *state).run(decode(texts))
        n, metrics = r["n"], ref.metrics[1]
        for i, row in enumerate(r["routes"]):
            j = (i+1)*n-1
            for field in ("ids", "served"):
                assert metrics[field][j] == row[field]
            assert [metrics["gates"][j][e] for e in row["ids"]] == row["gates"]
            assert [sum(e in v for v in metrics["served"][i*n:j+1])
                    for e in range(E)] == row["used"]
            for x, y in zip(ref.logits[j],r["logits"][i],strict=True):
                largest = max(largest,abs(x-y))
                comparisons += 1
            assert ref.logits[j].index(max(ref.logits[j])) == r["chosen"][i]
            texts[i] += ABC[r["chosen"][i]]
    assert state == before and largest < 1e-12
    return dict(seed=seed, logits=comparisons, max_error=largest,
                routes=16*len(right), texts=texts)


def fault_checks(state):
    """Feed the correct characters to the broken path so that a changed
    choice cannot contaminate subsequent comparisons with a different text."""
    model = Decoder(state)
    events = profile(model,16,6)
    cache = Cache(16)
    for col in zip(*prompts(16)):
        model.push([ABC.index(c) for c in col], cache)
    result = []
    for step in range(1,5):
        fault = deepcopy(cache)
        x = events[step-1]["chosen"]
        if step < 4:
            fault.used = [[0]*E for _ in x]
            reason = "reset"
            model.push(x, cache)
        else:
            # A deliberately faulty eviction. Retained entries still encode old positions.
            for block in fault.kv:
                for seq in block:
                    seq.pop(0)
            fault.n -= 1
            reason = "evict"
        y, r = model.push(x, fault)
        true = events[step]
        gap = [max(abs(u-v) for u,v in zip(a,b,strict=True))
               for a,b in zip(y,true["logits"],strict=True)]
        different = lambda k: sum(a[k]!=b[k] for a,b in zip(r,true["routes"],strict=True))
        result.append(dict(fault=reason,step=step,changed_ids=different("ids"),
                      changed_served=different("served"),changed_logits=sum(x>1e-12 for x in gap),
                      max_error=max(gap),first_error=gap[0],
                      changed_predictions=sum(a.index(max(a))!=b for a,b in zip(y,true["chosen"]))))
    return result


def verify_endpoint(actual, saved):
    """Allow scalar libm roundoff, keeping shapes and selection offsets exact."""
    weights, bias = actual
    target, offsets = saved
    if bias != offsets or weights.keys() != target.keys():
        raise ValueError("Training replay changed the offsets or parameter names")
    largest = 0.
    for name, matrix in weights.items():
        for row, expected in zip(matrix, target[name], strict=True):
            for x, y in zip(row, expected, strict=True):
                delta = abs(x-y)
                if not delta < 1e-12:  # Also rejects non-finite values.
                    raise ValueError(f"Training replay changed {name} by {delta:.3e}")
                largest = max(largest, delta)
    return largest


def train(endpoint_report=None):
    """Repeat all 48 steps once, with no reads of the saved state until the comparison."""
    model = Scalar(BIAS,17)
    n = 0
    for epoch in range(4):
        for rows in batches(split()[0],epoch):
            model.update(model.forward(*shift(rows),train=True))
            n += 1
    assert n == 48
    gap = verify_endpoint(model.state(), checkpoint())
    if endpoint_report is not None:
        write(endpoint_report, dict(seed=17, steps=n, max_abs_weight_error=gap,
                                    bias_exact=True, absolute_tolerance=1e-12))
    text, = generate(Decoder(model.state()),prompts(1),4)
    return dict(train_steps=n,weights_match=True,bias_match=True,text=text)


def study():
    state = checkpoint()
    model = Decoder(state)
    traces = profile(model,16,6)
    profiles = []
    for b in (1,4,16):
        events = profile(model,b)
        for r, z in zip(events,traces[:4],strict=True):
            assert all(r[k]==z[k][:b] for k in ("logits","routes","chosen"))
        hist = Counter(v for r in events for v in loads(r))
        profiles.append(dict(batch=b,served=[loads(r) for r in events],
                             histogram=[hist[i] for i in range(b+1)]))
    traffic = []
    for a in combinations(range(E),2):
        sim = Decoder(state,dispatch=simulate(a))
        assert profile(sim,16,6) == traces
        small, large = profile(sim,4), profile(sim,16)
        assert small == profile(model,4)
        for name,events in (("four",small[2:3]),("sixteen",large)):
            matrix,work,volume = exchange(events,a)
            traffic.append(dict(case=name,local=list(a),matrix=matrix,work=work,
                                bytes=volume, peak=max(work)))
    # Save only the frontier rows that predict a new character.
    return dict(seed=17, prompts=prompts(16), bias=state[1], events=traces,
                faults=fault_checks(state), profiles=profiles,
                weights=[dict(m=m, counts=counts(m), macs=macs(11,m)) for m in range(3)],
                memory=[dict(batch=b, bytes=memory(b,T)) for b in range(1,33)],
                placements=traffic, designs={k:ledger(c) for k,c in MODELS.items()})


def benchmark():
    model = Decoder(checkpoint())
    cases = []
    for steps in (4,6):
        for b in (1,4,16):
            rows = measure(model,prompts(b),steps)
            cases.append(dict(batch=b, steps=steps, pairs=rows,
                              summary=summarize(rows,b,steps)))
    return dict(python=platform.python_version(),machine=platform.machine(),
                system=platform.system(), runtime=sys.implementation.name,
                clock="perf_counter_ns", warmups=2, repeats=11,
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
                cases=cases)


def summary(folder):
    data=json.loads((folder/"study.json").read_text())
    check=json.loads((folder/"replay.json").read_text())
    rows=check["crosscheck"]
    print("Logits",sum(r["logits"] for r in rows),
          "max error",f'{max(r["max_error"] for r in rows):.2e}')
    print("Decisions",sum(r["routes"] for r in rows))
    for r in data["faults"]:
        print(r["fault"],r["step"],r["changed_served"],r["changed_predictions"],
              f'{r["max_error"]:.4e}')
    print("Retrained",check["train"]["train_steps"],repr(check["train"]["text"]))


if __name__=="__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--output",type=Path)
    args.add_argument("--endpoint-report",type=Path,help="Separate training replay errors (JSON)")
    args.add_argument("--skip-timing",action="store_true")
    args.add_argument("--c032", action="store_true", help="Full calls, frontier work and greedy texts")
    args.add_argument("--repeat-cell", action="store_true", help="Check a saved C032 cell")
    q=args.parse_args()
    if q.c032:
        if not q.output or q.endpoint_report or q.skip_timing:
            args.error("--c032 requires --output and runs separately from the original experiment")
        from c032_calls import run
        run(q.output, q.repeat_cell)
        sys.exit(0)
    if q.repeat_cell:
        args.error("--repeat-cell requires --c032")
    if q.endpoint_report and not q.output:
        args.error("--endpoint-report requires --output")
    if q.output:
        q.output.mkdir(exist_ok=False,parents=True)
        write(q.output/"study.json",study())
        write(q.output/"replay.json",dict(crosscheck=[prefix_check(s) for s in SEEDS],
                                          train=train(q.endpoint_report)))
        if not q.skip_timing:
            write(q.output/"timings.json",benchmark())
    summary(q.output or REF12)
