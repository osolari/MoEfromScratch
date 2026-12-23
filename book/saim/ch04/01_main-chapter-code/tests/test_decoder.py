"""Check the converted decoder with independent quotas and loss accounting."""
import pytest
import torch
from torch.nn import functional as F
from torch.testing import assert_close

from step_06_decoder import converted, evaluate, load_dense


def test_only_the_last_branch_changes():
    dense = load_dense()
    sparse = converted(dense, c=4)
    assert sum(p.numel() for p in dense.parameters()) == 23168
    assert sum(p.numel() for p in sparse.parameters()) == 41728
    assert not any(m.training for m in sparse.modules())
    layer = sparse.blocks[-1].ffn.layer
    assert all(p.dtype == torch.float64 for p in sparse.parameters())
    for name, weight in dense.named_parameters():
        if name.startswith("blocks.1.ffn."):
            continue
        new = sparse.get_parameter(name)
        assert new.data_ptr() != weight.data_ptr()
        assert_close(new, weight, rtol=0, atol=0)
    for name, weight in dense.blocks[-1].ffn.named_parameters():
        copies = [m.get_parameter(name) for m in layer.experts]
        assert len({p.data_ptr() for p in [weight, *copies]}) == 5
        for clone in copies:
            assert_close(clone, weight, rtol=0, atol=0)
    basis = torch.eye(32, dtype=torch.float64)
    expected = torch.stack([basis[0], -basis[0], basis[1], -basis[1]])
    assert_close(layer.router.proj.weight, expected, rtol=0, atol=0)


@pytest.mark.parametrize("batch,length", [(1, 1), (1, 4), (3, 16)])
@torch.no_grad()
def test_unit_without_capacity_preserves_dense_logits(batch, length):
    dense = load_dense()
    sparse = converted(dense, unit=True)
    ids = torch.arange(batch * length).view(batch, length) % dense.cfg.vocab
    assert_close(sparse(ids), dense(ids), atol=1e-10, rtol=0)


def expected_branch(dense_ffn, z, cap):
    """Copied expert outputs coincide. Use that fact without running a router."""
    x, y = z[..., 0], z[..., 1]
    logits = torch.stack((x, -x, y, -y), dim=-1)
    scale = logits.softmax(-1).amax(-1)
    ids = logits.argmax(-1)
    attempted, accepted = [0] * 4, [0] * 4
    for b, row in enumerate(ids.tolist()):
        used = [0] * 4
        for t, expert in enumerate(row):
            attempted[expert] += 1
            if cap is None or used[expert] < cap:
                used[expert] += 1
                accepted[expert] += 1
            else:
                scale[b, t] = 0.
    return dense_ffn(z) * scale.unsqueeze(-1), attempted, accepted


@pytest.mark.parametrize("cap", [None, 1, 4])
@torch.no_grad()
def test_retained_gate_and_residual_at_block_boundary(cap):
    dense = load_dense()
    model = converted(dense, c=cap)
    ids = torch.arange(32).reshape(2, 16) % dense.cfg.vocab
    x = dense.blocks[0](dense.embed(ids))
    block = dense.blocks[-1]
    u = x + block.attn(block.norm1(x))
    z = block.norm2(u)
    branch, _, accepted = expected_branch(block.ffn, z, cap)
    if cap == 1:
        assert sum(accepted) <= 8
    actual = model.blocks[-1]
    assert_close(actual.ffn(z), branch, rtol=0, atol=1e-10)
    assert_close(actual(x), u + branch, rtol=0, atol=1e-10)
    assert_close(model(ids), dense.head(dense.norm(u + branch)), rtol=0, atol=1e-10)


@torch.no_grad()
def test_other_windows_and_future_tokens_do_not_change_prefix():
    model = converted(load_dense(), c=1)
    row = torch.tensor([[3, 6, 3, 0, 15, 8, 12, 11]])
    other = (row + 5) % model.cfg.vocab
    batch = torch.cat([row, other, row])
    expected = model(row)
    assert_close(model(batch)[[0, 2]], expected.expand(2, -1, -1), atol=1e-10, rtol=0)
    changed = row.clone()
    changed[:, 4:] = other[:, 4:]
    assert_close(model(changed)[:, :4], expected[:, :4], atol=1e-10, rtol=0)
    assert_close(model(row[:, :4]), expected[:, :4], atol=1e-10, rtol=0)


@torch.no_grad()
def test_all_targets_and_counts_across_unequal_evaluation_batches():
    # A 64-window batch followed by one deliberately different window.
    dense = load_dense()
    sparse = converted(dense, c=1)
    rows = torch.tensor([[3, 6, 3, 0, 15, 8, 12]] * 64 + [[0, 1, 2, 3, 4, 5, 6]])
    ids, targets = rows[:, :-1], rows[:, 1:]
    result = evaluate(sparse, rows)
    assert result["targets"] == targets.numel() == 390
    first = dense.blocks[0](dense.embed(ids))
    block = dense.blocks[-1]
    u = first + block.attn(block.norm1(first))
    branch, req, adm = expected_branch(block.ffn, block.norm2(u), 1)
    logits = dense.head(dense.norm(u + branch))
    # Dropped positions retain their targets and the residual path.
    direct = F.cross_entropy(logits.flatten(0, 1), targets.flatten()).item()
    assert result["nll"] == pytest.approx(direct, abs=1e-10)
    assert result["attempted"] == req and result["accepted"] == adm
    assert result["dropped"] == sum(req) - sum(adm) >= 2 * len(rows)
    # Calling the evaluator twice must not retain counts from the first run.
    second = evaluate(sparse, rows[-1:])
    assert sum(second["attempted"]) == second["targets"] == 6
    baseline = evaluate(dense, rows)
    assert baseline["targets"] == 390
    assert all(baseline[key] is None for key in ("attempted", "accepted", "dropped"))
    unit = evaluate(converted(dense, unit=True), rows)
    assert unit["nll"] == pytest.approx(baseline["nll"], abs=1e-10)
    assert unit["attempted"] == unit["accepted"] == req and unit["dropped"] == 0


def test_evaluation_stops_on_invalid_windows_and_removes_hooks():
    model = converted(load_dense(), c=1)
    layer = model.blocks[-1].ffn.layer
    for shape in [(0, 5), (1, 1), (2, 5, 1)]:
        with pytest.raises(ValueError):
            evaluate(model, torch.zeros(shape, dtype=torch.long))
    # An input beyond the attention context raises after instrumentation.
    previous = tuple(layer._forward_hooks)
    with pytest.raises(ValueError):
        evaluate(model, torch.zeros(1, 18, dtype=torch.long))
    assert tuple(layer._forward_hooks) == previous
