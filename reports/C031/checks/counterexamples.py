"""Run one edition and chapter at a time to isolate chapter-local imports.

Use the moefs interpreter. Pass the repository or an unpacked git archive,
followed by one of 1, 8, 10, 12. The program writes JSON to standard output.
"""
from io import BytesIO
import json
import math
from pathlib import Path
import sys

import torch

torch.set_num_threads(1)
chapter = int(sys.argv[2])
sys.path.insert(0, str(Path(sys.argv[1]).resolve() / "book" / "saim" /
                        f"ch{chapter:02}" / "01_main-chapter-code"))
results = {}
if chapter == 1:
    import step_04_trace as reader
    import chapter_contract as independent
    x, _ = reader.story_inputs()
    x = x[:, :1]
    experts = reader.story_experts()
    for gap in (0., 1e-9):
        s = x.new_tensor([[.5, .5-gap, .2, .1]])
        trace = reader.trace_moe(x, s, experts, 1)
        ids = 1-trace.ids
        alternate = trace._replace(ids=ids, branch=reader.weighted_mix(
            x, experts, ids, trace.gates))
        accepted = {}
        for lib in (reader, independent):
            try:
                lib.check_trace(x, s, alternate, 1)
                accepted[lib.__name__] = True
            except AssertionError:
                accepted[lib.__name__] = False
        results[str(gap)] = accepted
elif chapter == 8:
    from step_03_layer import choose
    for dt, level in [(torch.float32, -88.), (torch.float64, -709.)]:
        x = torch.full((1, 4), level, dtype=dt, requires_grad=True)
        ids, w = choose(x, x.new_tensor([0., 0., .2, .1]), 2)
        g, = torch.autograd.grad(10*w[0, 0], x)
        results[str(dt)] = dict(ids=ids[0].tolist(), gates=w[0].tolist(),
            gradient=[v if math.isfinite(v) else str(v) for v in g[0].tolist()])
    for tag, scores, dt in [('one_zero', [-88.,-89.,-90.], torch.float32),
                            ('saturated', [40.,41.,42.,43.], torch.float64),
                            ('all_zero', [-1e3]*3, torch.float64)]:
        x = torch.tensor([scores], dtype=dt)
        try:
            ids, w = choose(x, x.new_zeros(len(scores)), 2)
            results[tag] = dict(ids=ids[0].tolist(), gates=w[0].tolist())
        except ValueError as e:
            results[tag] = str(e)
elif chapter == 10:
    from step_04_train import initialize, restore, sample, save, smoke
    model = initialize(smoke())
    for t in (0., 1e-310):
        try:
            results[str(t)] = sample(model, temp=t)
        except (ValueError, RuntimeError) as e:
            results[str(t)] = str(e)
    from unittest.mock import patch
    observed = []
    def capture(prob, *args, **kwargs):
        observed.append(prob[0].tolist())
        return prob.argmax(-1, keepdim=True)
    logits = torch.tensor([[[-1e308, 1e308]]], dtype=torch.float64)
    with patch.object(model, "forward", return_value=logits), patch.object(
            torch, "multinomial", side_effect=capture):
        sample(model, count=1, temp=1e308)
    results["large_spread"] = observed[0]
    next(b for b in model.blocks if b.sparse).ffn.c = 1
    stream = BytesIO()
    try:
        save(model, 3, stream)
        stream.seek(0)
        restored, _ = restore(stream)
        results["live_1_restored_as"] = next(
            b for b in restored.blocks if b.sparse).ffn.c
    except ValueError as e:
        results["live_1_rejected"] = str(e)
elif chapter == 12:
    from step_04_traffic import placement
    results["list"] = placement([0, 1])
    results["iterator"] = placement(iter([0, 1]))
else:
    raise ValueError(chapter)
print(json.dumps(results, allow_nan=False))
