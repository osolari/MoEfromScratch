"""Chapter 12 exercise checks. All tests use only the standard library."""
from copy import deepcopy
from dataclasses import replace
from itertools import combinations
import json
from math import isclose
from statistics import median

from decoder import Decoder
from source import ABC, C, D, REF12, checkpoint, prompts
from step_01_generate import Cache, generate
from step_02_batch import group, loads, profile
from step_03_cost import macs, memory
from step_04_traffic import exchange
from step_05_compare import MODELS, ledger
from step_06_benchmark import summarize


def observed():
    return json.loads((REF12 / "study.json").read_text())


def test_12_01_window():
    steps = []
    model = Decoder(checkpoint())
    text, = generate(model, prompts(1), 5, trace=steps)
    assert text == "ada sees dog.."
    assert [r["n"] for r in steps] == [9, 10, 11, 12, 12]
    assert sum(r["work"] for r in steps) == 24
    assert sum(r["n"] for r in steps) == 54
    final = []
    assert generate(model, [text[-13:-1]], 1, trace=final)[0] == text[-13:]
    assert final[0]["logits"] == steps[4]["logits"]


def test_12_02_rank():
    # Recover the actual affinities before the selection routine sees them.
    import decoder
    from unittest.mock import patch
    from source import sig

    with patch.object(decoder, "group", wraps=group) as calls:
        step, = profile(Decoder(checkpoint()), 1, 1)
        raw, bias, _ = calls.call_args.args
        s = list(map(sig, raw[0]))
    q = step["routes"][0]
    assert 0 < s[2]-s[3] < .01 and s[2]+bias[2] < s[3]+bias[3]
    assert q["ids"] == [3, 2] and q["gates"][0] < .5
    assert isclose(q["gates"][0], s[3]/(s[3]+s[2]))


def test_12_03_places():
    state = Cache(1)
    model = Decoder(checkpoint())
    for letter in prompts(1)[0]:
        model.push([ABC.index(letter)], state)
    assert state.used == [[5, 6, 4, 3]]
    rows = [model.push([ABC.index(c)], state)[1][0] for c in "dog"]
    assert [r["served"] for r in rows] == [[3, 0], [2], [3]]
    assert state.used == [[C, C, 5, 5]]


def test_12_04_swap():
    model = Decoder(checkpoint())
    state = Cache(2)
    for column in zip(*(s+"d" for s in prompts(2))):
        model.push([ABC.index(c) for c in column], state)
    # Both sequences receive the same next input, but their cached states differ.
    broken = deepcopy(state)
    for block in broken.kv:
        block.reverse()
    x = [ABC.index("o")]*2
    _, good = model.push(x, state)
    _, bad = model.push(x, broken)
    assert [r["ids"] for r in good] == [r["ids"] for r in reversed(bad)]
    assert [r["served"] for r in good] == [[2], [2, 0]]
    assert [r["served"] for r in reversed(bad)] == [[2, 0], [2]]
    assert loads(dict(routes=good)) == loads(dict(routes=bad))


def test_12_05_groups():
    sizes = [x for r in profile(Decoder(checkpoint()), 4) for x in loads(r)]
    assert [sizes.count(i) for i in range(5)] == [7, 1, 2, 1, 5]
    assert sum(sizes) == 28 and len([x for x in sizes if x]) == 9


def test_12_06_marginal_cost():
    assert (macs(11, 2), macs(12, 1)) == (9424, 8720)
    assert macs(12, 1)-macs(11, 1) == 64
    assert macs(11, 2)-macs(11, 1) == 768


def test_12_07_threshold():
    for n, target in ((9, 20), (12, 15)):
        crossing = next(i for i in range(1, 33) if memory(i, n)[1] > memory(i, n)[0])
        assert crossing == target and memory(target, n) == (22144, 23040)


def test_12_08_batch_macs():
    frame = observed()["events"][2]
    m = [len(r["served"]) for r in frame["routes"][:4]]
    assert frame["n"] == 11 and m == [1, 2, 1, 2]
    always = 8*16**2 + 48*96 + 16*(4+29) + 4*16*11
    assert 4*always + sum(m)*768 == 36160
    assert 4*macs(11, 2) == 37696


def test_12_09_directions():
    r = observed()["events"][2]["routes"][:4]
    outward = [(i%2, e//2) for i, row in enumerate(r) for e in row["served"] if i%2 != e//2]
    assert outward.count((0, 1))*2*D == 64
    assert outward.count((1, 0))*2*D == 32
    total = outward + [(j, i) for i, j in outward]
    assert total.count((0, 1)) == total.count((1, 0)) == 3


def test_12_10_budget():
    step = profile(Decoder(checkpoint()), 4)[2]
    feasible = {}
    for a in combinations(range(4), 2):
        _, work, size = exchange([step], a)
        assert sum(work) == 6
        if size <= 192:
            feasible[a] = (work, size)
    assert {a for a,(w,_) in feasible.items() if w == [3, 3]} == {(0, 3), (1, 2)}
    assert [a for a,(w,b) in feasible.items() if b <= 128] == [(1, 3)]
    assert feasible[(1, 3)][0] == [2, 4]


def test_12_11_total_peak():
    events = observed()["events"][:4]
    result = []
    for a in combinations(range(4), 2):
        jobs = [(i%2, int(e not in a)) for event in events
                for i, r in enumerate(event["routes"]) for e in r["served"]]
        loads_by_device = [sum(dest == j for _,dest in jobs) for j in range(2)]
        if max(loads_by_device) <= 56:
            result.append((a, loads_by_device, 64*sum(i != j for i,j in jobs)))
    assert result == [((0, 2), [47, 56], 3264), ((1, 3), [56, 47], 3328)]


def test_12_12_bank():
    x = MODELS["16x2"]
    assert ledger(x) == (89868288, 34818048)
    assert ledger(replace(x, experts=20)) == (105607168, 34828288)


def test_12_13_more_choices():
    x = MODELS["16x2"]
    y = replace(x, choices=4, routed=256)
    assert y.routed*y.choices == x.routed*x.choices
    assert ledger(y) == (58411008, 34818048)
    assert (x.layers-1)*x.experts*3*x.d*(x.routed-y.routed) == 31457280


def test_12_14_counter_reset():
    model = Decoder(checkpoint())
    events = observed()["events"]
    state = Cache(16)
    for col in zip(*prompts(16)):
        model.push([ABC.index(c) for c in col], state)
    for step in (0, 1):
        model.push(events[step]["chosen"], state)
    state.used = [[0]*4 for _ in range(16)]
    logits, routes = model.push(events[2]["chosen"], state)
    ref = events[3]
    assert [r.index(max(r)) for r in logits] == ref["chosen"]
    assert sum(a["served"] != b["served"] for a,b in zip(routes, ref["routes"])) == 11
    assert sum(max(abs(x-y) for x,y in zip(a,b)) > 1e-12
               for a,b in zip(logits, ref["logits"])) == 11


def test_12_15_paired_statistic():
    a, b = (6, 10, 120), (2, 10, 20)
    rows = [{"replay": x*10**6, "cache": y*10**6} for x,y in zip(a,b)]
    old, new, ratio, _ = summarize(rows, 1, 1)
    assert old/new == median(a)/median(b) == 1
    assert ratio == median(x/y for x,y in zip(a,b)) == 3
