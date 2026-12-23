from pathlib import Path
import sys
import torch
from moefs_display import sci

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / ch / "01_main-chapter-code")
                for ch in ("ch06", "ch05")]
try:
    from step_01_requests import requests, documents, windows
    from step_03_pack import plan
    from step_05_stable import from_logits
    from step_06_vectorized import converted, load_dense
finally:
    del sys.path[:2]


def example(balanced=False):
    row = torch.tensor([4, 2, 1, 1], dtype=torch.float64).log()
    if balanced:
        return torch.stack([row.roll(i) for i in range(4)])
    return row.repeat(4, 1)


def demand(ids, experts):
    # One group per expert across the entire batch.
    groups = requests(ids, 1, experts)
    return groups.bincount(minlength=experts)


def summarize(ids, keep, experts):
    if keep.shape != ids.shape or keep.dtype != torch.bool:
        raise ValueError("Expected a Boolean mask per request")
    counts = demand(ids, experts).tolist()
    mean = ids.numel() / experts
    return dict(peak=max(counts) / mean, empty=counts.count(0),
                dropped=(~keep).sum().item(),
                **{f"m{e}": m for e, m in enumerate(counts)})


if __name__ == "__main__":
    for balanced in (False, True):
        logits = example(balanced)
        ids, w = from_logits(logits)
        keep = plan(ids, 1, 4, 2).keep
        stats = summarize(ids, keep, 4)
        print("Requests", demand(ids, 4).tolist())
        served = ids[keep].bincount(minlength=4)
        assert served.sum().item() + stats["dropped"] == 8
        print("Admitted", served.tolist())
        print("Peak", sci(stats["peak"], 1),
              "empty", stats["empty"], "drops", stats["dropped"])
