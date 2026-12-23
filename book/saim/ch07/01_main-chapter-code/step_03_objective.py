import math
import torch
from torch.nn import functional as F
from step_01_demand import converted, load_dense, sci, summarize
from step_01_demand import documents, windows
from step_02_auxiliary import auxiliary


def batches():
    indices = [11*i for i in range(8)]
    train, valid = documents(seed=17)
    left = windows(train, 16)[indices]
    right = windows(valid, 16)[indices]
    return left, right


@torch.no_grad()
def build():
    model = converted(load_dense(), c=8)
    layer = model.blocks[-1].ffn.layer
    model.requires_grad_(False)
    scales = (0.5, 1., 1.5, 2.)
    for expert, scale in zip(layer.experts, scales, strict=True):
        expert.down.weight.mul_(scale)
    layer.router.proj.weight.requires_grad_()
    return model


def capture(model, x):
    branch = model.blocks[-1].ffn
    if branch.record is not None:
        raise RuntimeError("Branch already has a recorder")
    raw, routes = [], []

    def save(module, inputs, output):
        raw.append(output)

    proj = branch.layer.router.proj
    handle = proj.register_forward_hook(save)
    branch.record = routes.append
    try:
        predictions = model(x)
    finally:
        branch.record = None
        handle.remove()
    logits, = raw
    (ids, gates, keep), = routes
    return predictions, logits, ids, keep


def coefficient(value):
    if (type(value) not in (int, float)
            or not math.isfinite(value)):
        raise ValueError("Expected a finite coefficient")
    if value < 0:
        raise ValueError("Negative penalty weight")
    return value


def forward(model, rows, alpha):
    if rows.ndim != 2 or not len(rows) or rows.size(1) < 2:
        raise ValueError("Need at least one target per row")
    predictions, logits, ids, keep = capture(model, rows[:, :-1])
    targets = rows[:, 1:].reshape(-1)
    lm = F.cross_entropy(predictions.flatten(0, 1), targets)
    aux = auxiliary(logits, ids)
    stats = summarize(ids, keep, logits.size(1))
    return dict(lm_loss=lm, aux_loss=aux, logits=logits,
                total_loss=lm + coefficient(alpha)*aux,
                router_metrics=stats)


if __name__ == "__main__":
    model = build().train()
    train, valid = batches()
    result = forward(model, train, alpha=0.1)
    print("Trainable parameters",
          sum(p.numel() for p in model.parameters()
              if p.requires_grad))
    for key in ("lm_loss", "aux_loss", "total_loss"):
        print(key, sci(result[key], 6))
    result["total_loss"].backward()
    grad = model.blocks[-1].ffn.layer.router.proj.weight.grad
    print("Gradient norm", sci(grad.norm(), 5))
