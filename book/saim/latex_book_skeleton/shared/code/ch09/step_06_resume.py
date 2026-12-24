from io import BytesIO
import torch
from torch.testing import assert_close
from step_01_cost import batches, sci
from step_02_state import build
from step_03_ranking import contribution
from step_05_compare import walk


def checkpoint(model, step):
    stream = BytesIO()
    layer = model.blocks[-1].ffn
    torch.save(dict(step=step, capacity=layer.c,
                    weights=model.state_dict()), stream)
    stream.seek(0)
    return stream


def restore(stream):
    saved = torch.load(stream, map_location="cpu",
                       weights_only=True)
    model = build()
    model.load_state_dict(saved["weights"], strict=True)
    model.blocks[-1].ffn.c = saved["capacity"]
    return model, saved["step"]


@torch.no_grad()
def predict(model, valid):
    model.eval()
    bias = model.blocks[-1].ffn.bias
    before = bias.clone()
    predictions = model(valid[:, :-1])
    assert torch.equal(bias, before)
    return predictions


@torch.no_grad()
def decisions(model, rows):
    h = model.blocks[0](model.embed(rows[:, :-1]))
    block = model.blocks[1]
    u = h + block.attn(block.norm1(h))
    p = block.ffn.parts(block.norm2(u))
    return p.ids, p.gates, p.keep


def resume():
    train, valid = batches()
    full, first = build(), build()
    baseline = walk(full, "bias", train, valid)
    left = walk(first, "bias", train, valid, stop=10)
    saved = checkpoint(first, 10)
    last, step = restore(saved)
    original = decisions(first.train(), train)
    restored = decisions(last.train(), train)
    assert_close(restored, original, rtol=0, atol=0)
    right = walk(last, "bias", train, valid, start=step)
    assert left[:-2] + right == baseline

    for key, value in full.state_dict().items():
        assert torch.equal(value, last.state_dict()[key])
    y = predict(last, valid)
    assert_close(y, predict(full, valid), rtol=0, atol=0)
    last.blocks[-1].ffn.bias.zero_()
    reset = predict(last, valid)
    assert not torch.equal(y, reset)
    return (y-reset).abs().max()


if __name__ == "__main__":
    r = contribution()
    u = r.new_tensor([[2., 3.]])
    s = r.new_tensor([[1., -1.]])
    y = u + (s + r)
    assert_close(y, r.new_tensor([[7., 7.]]))
    print("Output", sci(y, 2))
    print("Reset max logit change", sci(resume(), 5))
