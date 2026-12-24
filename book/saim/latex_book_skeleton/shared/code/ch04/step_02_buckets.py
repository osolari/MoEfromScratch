import torch
from torch.nn.functional import one_hot
from step_01_top1 import example


def buckets(ids, experts):
    if type(experts) is not int or experts < 1:
        raise ValueError("Expected a positive expert count")
    if ids.ndim != 1 or not ids.numel() or ids.dtype != torch.long:
        raise ValueError("Expected a nonempty vector of long IDs")
    if ((ids < 0) | (ids >= experts)).any():
        raise ValueError("ID outside the bank")
    mask = one_hot(ids, num_classes=experts).bool()
    groups = tuple(col.nonzero().flatten() for col in mask.T)
    return mask, groups


def packing(groups, ids):
    if ids.ndim != 1 or not groups:
        raise ValueError("Expected row IDs and expert buckets")
    if any(g.ndim != 1 or g.dtype != torch.long for g in groups):
        raise ValueError("Expected vectors of row indices")
    order = torch.cat(groups)
    rows = torch.arange(ids.numel(), device=ids.device)
    if not torch.equal(order.sort().values, rows):
        raise ValueError("Expected one copy of each row")
    for e, members in enumerate(groups):
        if not (ids[members] == e).all():
            raise ValueError("A row is in the wrong expert bucket")
    return order, order.argsort()


if __name__ == "__main__":
    route = example()
    mask, groups = buckets(route.ids, route.probs.size(1))
    assert (mask.sum(1) == 1).all()
    assert mask.sum(0).tolist() == [2, 3, 1, 0]
    order, inverse = packing(groups, route.ids)
    for e, rows in enumerate(groups):
        print(f"Expert {e}  rows {rows.tolist()}")
    assert torch.equal(order[inverse], torch.arange(order.numel()))
    print("Packed:", order.tolist())
    print("Inverse:", inverse.tolist())
