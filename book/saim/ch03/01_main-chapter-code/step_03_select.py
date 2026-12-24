from typing import NamedTuple
import torch
from moefs_display import sci
from step_02_router import example_scores


class Route(NamedTuple):
    ids: torch.Tensor
    values: torch.Tensor
    gates: torch.Tensor


def select(scores, k, *, logits=None):
    if scores.ndim != 2 or not scores.numel():
        raise ValueError("Expected nonempty (N,E)")
    if type(k) is not int or not 1 <= k <= scores.size(1):
        raise ValueError("Require an integer 1 <= K <= E")
    if not scores.is_floating_point() or not (
        torch.isfinite(scores) & (scores >= 0) & (scores <= 1)
    ).all():
        raise ValueError("Expected finite scores in [0,1]")

    order = scores.argsort(dim=1, descending=True, stable=True)
    ids = order[:, :k]
    values = scores.gather(1, ids)
    total = values.sum(1, keepdim=True)
    if not (torch.isfinite(total) & (total > 0)).all():
        raise ValueError("Invalid sum of selected scores")
    limit = torch.finfo(scores.dtype).tiny ** 0.5
    small = (values < limit).any(dim=1)
    if not small.any():
        return Route(ids, values, values / total)

    if logits is None:
        if scores.requires_grad and (total < limit).any():
            raise ValueError("Tiny sum needs router logits")
        return Route(ids, values, values / total)
    if not (logits.isfinite().all() and
            torch.equal(scores, logits.sigmoid())):
        raise ValueError("Check original router logits")
    chosen = logits[small].gather(1, ids[small])
    logs = torch.nn.functional.logsigmoid(chosen)
    gates = values / total.masked_fill(small[:, None], 1)
    gates[small] = logs.softmax(dim=1)
    return Route(ids, values, gates)


if __name__ == "__main__":
    _, s = example_scores()
    route = select(s, 2)
    assert route.ids.tolist() == [[0, 2], [1, 2], [2, 0], [1, 2]]
    best = torch.topk(s, 2, dim=1)
    torch.testing.assert_close(best.values, route.values)
    torch.testing.assert_close(route.gates.sum(1), s.new_ones(4))
    p = s[0, 0] / (s[0, 0] + s[0, 2])
    torch.testing.assert_close(route.gates[0, 0], p)
    print("Row  IDs      Normalized gates")
    for n, ids in enumerate(route.ids):
        print(f" {n}   {ids.tolist()}   {sci(route.gates[n])}")
