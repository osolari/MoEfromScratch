from dataclasses import asdict
from io import BytesIO
from math import isfinite
import torch
from step_01_config import MiniDeepSeekMoEConfig, replace
from step_01_config import MiniDeepSeekMoESmokeConfig
from step_01_config import RouterBiasState, update_router_bias
from step_01_config import update, encode, decode, sci
from step_03_decoder import MiniDeepSeekMoE, initialize, example


def smoke():
    return replace(MiniDeepSeekMoESmokeConfig(), capacity=4)


def train_step(model, opt, out):
    if not model.training:
        raise RuntimeError("Expected training mode")
    update(out, opt)
    if model.cfg.balance == "bias":
        for i, row in out["router_metrics"].items():
            state = RouterBiasState(model.blocks[i].ffn)
            update_router_bias(state, row["counts"], .01)


def save(model, step, stream):
    torch.save(dict(version=1, config=asdict(model.cfg),
                    weights=model.state_dict(), step=step),
               stream)


def restore(stream):
    data = torch.load(stream, map_location="cpu",
                      weights_only=True)
    if data["version"] != 1:
        raise ValueError("Unknown checkpoint format")
    cfg = MiniDeepSeekMoEConfig(**data["config"])
    model = MiniDeepSeekMoE(cfg).double()
    model.load_state_dict(data["weights"], strict=True)
    return model.eval(), data["step"]


@torch.no_grad()
def sample(model, prompt="ada ", count=4, temp=0., seed=17):
    if not prompt or count < 0 or temp < 0 or not isfinite(temp):
        raise ValueError("Check prompt, count and temperature")
    rng = torch.Generator().manual_seed(seed)
    ids = encode(prompt)[None, :]
    was_training = model.training
    model.eval()
    try:
        for _ in range(count):
            window = ids[:, -model.cfg.context:]
            last = model(window)[:, -1]
            if temp == 0:
                token = last.argmax(dim=-1, keepdim=True)
            else:
                prob = (last/temp).softmax(dim=-1)
                token = torch.multinomial(prob, 1, generator=rng)
            ids = torch.cat([ids, token], dim=1)
        return decode(ids[0])
    finally:
        model.train(was_training)


def train(cfg, stream, steps=2):
    if type(steps) is not int or steps < 1:
        raise ValueError("Expected a positive step count")
    model = initialize(cfg)
    opt = torch.optim.SGD(model.parameters(), lr=.02)
    x, y = example()
    for i in range(steps):
        out = model(x, y)
        print(i, "LM", sci(out["lm_loss"], 6))
        train_step(model, opt, out)
    save(model, steps, stream)
    return model.eval()


if __name__ == "__main__":
    torch.set_num_threads(1)
    stream = BytesIO()
    model = train(smoke(), stream)
    stream.seek(0)
    other, step = restore(stream)
    x, _ = example()
    assert step == 2 and torch.equal(model(x), other(x))
    print("Greedy", repr(sample(other)))
