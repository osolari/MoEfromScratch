from typing import NamedTuple
import torch
from moefs_display import sci
from step_02_router import example_scores


class Route(NamedTuple):
    ids: torch.Tensor
    values: torch.Tensor
    gates: torch.Tensor


def select(scores, k):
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
    return Route(ids, values, values / total)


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
