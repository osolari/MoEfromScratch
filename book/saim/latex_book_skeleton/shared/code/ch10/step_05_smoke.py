from io import BytesIO
import torch
from torch.testing import assert_close
from step_04_train import example, train, smoke, restore, sample


@torch.no_grad()
def causal_check(model):
    model.eval()
    x, y = example()
    logits = model(x)
    altered = x.clone()
    altered[:, 4:] = (x[:, 4:] + 1) % model.cfg.vocab
    prefix = model(altered)[:, :4]
    assert_close(prefix, logits[:, :4], atol=1e-10, rtol=0)
    alone = torch.cat([model(row) for row in x.split(1)])
    assert_close(alone, logits, atol=1e-10, rtol=0)
    reverse = model(x.flip(0)).flip(0)
    assert_close(reverse, logits, atol=1e-10, rtol=0)

    out = model(x, y)
    assert_close(out["logits"], logits, atol=1e-10, rtol=0)
    row = out["router_metrics"][1]
    assert row["counts"].sum() == 32
    assert 0 <= row["dropped"] <= 16
    return row


def smoke_test():
    stream = BytesIO()
    model = train(smoke(), stream)
    stream.seek(0)
    other, step = restore(stream)
    assert model.cfg == other.cfg and step == 2
    x, _ = example()
    assert torch.equal(model(x), other(x))
    row = causal_check(other)
    assert sample(other) == sample(model)
    for key, p in model.state_dict().items():
        assert torch.equal(p, other.state_dict()[key])
    return row


if __name__ == "__main__":
    torch.set_num_threads(1)
    row = smoke_test()
    print("Requests", row["counts"].tolist())
    print("Rejected", row["dropped"])
    print("Passed two updates, reload and causal checks")
