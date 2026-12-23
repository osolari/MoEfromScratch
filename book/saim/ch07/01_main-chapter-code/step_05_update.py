import math
import torch
from step_01_demand import sci
from step_03_objective import batches, build
from step_04_zloss import objective


@torch.no_grad()
def snapshot(result):
    logits = result["logits"]
    p = logits.softmax(dim=1)
    entropy = torch.special.entr(p).sum(dim=1).mean()
    row = {k: result[k+"_loss"].item()
           for k in ("lm", "aux", "z", "total")}
    row.update(result["router_metrics"])
    row["entropy"] = entropy.item()
    row["max_abs"] = logits.abs().max().item()
    if not all(math.isfinite(v) for v in row.values()):
        raise ValueError("Nonfinite training record")
    return row


def optimizer(model):
    weight = model.blocks[-1].ffn.layer.router.proj.weight
    return torch.optim.SGD([weight], lr=0.1)


def update(result, opt):
    opt.zero_grad(set_to_none=True)
    result["total_loss"].backward()
    for group in opt.param_groups:
        for param in group["params"]:
            grad = param.grad
            if grad is None or not grad.isfinite().all():
                raise ValueError("Missing or nonfinite gradient")
    opt.step()


if __name__ == "__main__":
    model = build().train()
    opt = optimizer(model)
    train, _ = batches()
    weight = model.blocks[-1].ffn.layer.router.proj.weight
    before = weight.detach().clone()
    for step in (0, 1):
        report = objective(model, train, alpha=0.1, beta=0.01)
        print("Step", step)
        for key, value in snapshot(report).items():
            print(key, sci(value, 6))
        if step == 0:
            update(report, opt)
    delta = weight.detach() - before
    print("Router change", sci(delta.norm(), 5))
    torch.testing.assert_close(delta, -0.1*weight.grad)
