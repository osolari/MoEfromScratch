"""Check the loss dictionary, gradient paths, controlled updates and CSV records."""
import csv
import math
import pytest
import torch
from torch.testing import assert_close

from step_01_demand import ROOT, documents, windows, from_logits, load_dense
from step_02_auxiliary import fixed_gradient
from step_03_objective import batches, build, capture, coefficient, forward
from step_04_zloss import objective
from step_05_update import optimizer, snapshot, update
from step_06_compare import FIELDS, RUNS, compare, experiment, write


def router(model):
    return model.blocks[-1].ffn.layer.router.proj


def test_fixed_batches_use_their_own_document_pools():
    train, valid = batches()
    source = documents(seed=17)
    assert not set(source[0]) & set(source[1])
    for rows, docs in zip((train, valid), source, strict=True):
        assert rows.shape == (8, 17)
        assert_close(rows, windows(docs, 16)[0:78:11])


def test_reproducible_projection_and_only_router_trainable():
    first, second = build(), build()
    current = router(first).weight
    assert current.shape == (4, 32) and current.dtype == torch.float64
    assert [id(p) for p in first.parameters() if p.requires_grad] == [id(current)]
    assert sum(p.numel() for p in first.parameters()) == 41728
    assert router(first).bias is None
    eye = torch.eye(32, dtype=current.dtype)
    assert_close(current, torch.stack([eye[0], -eye[0], eye[1], -eye[1]]))
    for key, p in first.named_parameters():
        q = second.get_parameter(key)
        assert p.data_ptr() != q.data_ptr()
        assert_close(p, q, atol=0, rtol=0)


def test_scaled_clones_differ_only_in_down_projection():
    dense = load_dense().blocks[-1].ffn
    bank = build().blocks[-1].ffn.layer.experts
    for e, expert in enumerate(bank):
        assert_close(expert.gate.weight, dense.gate.weight, atol=0, rtol=0)
        assert_close(expert.up.weight, dense.up.weight, atol=0, rtol=0)
        assert_close(expert.down.weight, (e+1)/2*dense.down.weight, atol=0, rtol=0)


def test_capture_returns_logits_from_same_projection_once():
    model = build()
    x = batches()[0][:, :-1]
    observed = []
    handle = router(model).register_forward_hook(lambda m, inp, out: observed.append(out))
    try:
        pred, logits, ids, keep = capture(model, x)
    finally:
        handle.remove()
    assert len(observed) == 1 and observed[0] is logits
    assert logits.shape == (128, 4) and logits.requires_grad
    assert ids.shape == keep.shape == (128, 2)
    assert keep.dtype == torch.bool and ids.dtype == torch.long
    assert_close(ids, from_logits(logits)[0])
    assert model.blocks[-1].ffn.record is None
    assert not router(model)._forward_hooks
    plain = model(x)
    assert isinstance(plain, torch.Tensor) and plain.shape == (8, 16, 29)
    assert_close(plain, pred, rtol=0, atol=1e-12)


def test_capture_cleans_up_after_an_exception():
    model = build()
    def fail(*_):
        raise RuntimeError("stop after routing")
    handle = model.head.register_forward_hook(fail)
    x = batches()[0][:, :-1]
    try:
        with pytest.raises(RuntimeError, match="stop after routing"):
            capture(model, x)
    finally:
        handle.remove()
    assert model.blocks[-1].ffn.record is None
    assert not router(model)._forward_hooks
    assert_close(capture(model, x)[0], model(x))


def test_existing_recorder_is_never_silently_discarded():
    model = build()
    branch = model.blocks[-1].ffn
    calls = []
    previous = calls.append
    branch.record = previous
    with pytest.raises(RuntimeError, match="already"):
        capture(model, batches()[0][:, :-1])
    assert branch.record is previous and calls == []
    assert not router(model)._forward_hooks


@pytest.mark.parametrize("quota", [1, 8, 16])
@torch.no_grad()
def test_logits_match_explicit_per_window_counts_and_scaled_answer(quota):
    model, dense = build(), load_dense()
    model.blocks[-1].ffn.c = quota
    train, _ = batches()
    x = train[:, :-1]
    actual, logits, ids, keep = capture(model, x)
    block = dense.blocks[-1]
    base = dense.blocks[0](dense.embed(x))
    residual = base + block.attn(block.norm1(base))
    z = block.norm2(residual)
    feature = z.flatten(0, 1)
    scores = torch.stack([feature[:, 0], -feature[:, 0],
                          feature[:, 1], -feature[:, 1]], dim=1)
    assert_close(logits, scores, rtol=0, atol=1e-12)
    weights = scores.gather(1, ids).sigmoid()
    weights = weights / weights.sum(1, keepdim=True)
    scale = z.new_zeros(len(train), 16, 1)
    for b in range(len(train)):
        counts = [0]*4
        for t in range(16):
            n = 16*b+t
            for j, e in enumerate(ids[n].tolist()):
                admitted = counts[e] < quota
                assert bool(keep[n, j]) == admitted
                if admitted:
                    scale[b, t, 0] += weights[n, j]*(e+1)/2
                counts[e] += 1
    expected = dense.head(dense.norm(residual + scale*block.ffn(z)))
    assert_close(actual, expected, rtol=0, atol=1e-10)
    nll = -expected.log_softmax(-1).gather(-1, train[:, 1:, None]).mean()
    out = forward(model, train, .1)
    assert_close(out["lm_loss"], nll, rtol=0, atol=1e-12)
    assert out["router_metrics"]["dropped"] == int((~keep).sum())
    if quota == 1:
        assert (~keep.any(1)).any()


@pytest.mark.parametrize("alpha,beta", [(0., 0.), (.1, 0.), (.1, .01), (0., .03)])
def test_loss_components_and_separate_router_derivatives(alpha, beta):
    model = build()
    result = objective(model, batches()[0], alpha, beta)
    assert set(result) == {"lm_loss", "aux_loss", "z_loss", "total_loss",
                           "logits", "router_metrics"}
    x, loss = result["logits"], result["total_loss"]
    lm, aux, z = (result[k+"_loss"] for k in ("lm", "aux", "z"))
    assert_close(loss, lm+alpha*aux+beta*z, rtol=0, atol=1e-14)
    ids, _ = from_logits(x)
    task_grad, = torch.autograd.grad(lm, x, retain_graph=True)
    total_grad, = torch.autograd.grad(loss, x, retain_graph=True)
    penalty = 2*x.logsumexp(1, keepdim=True)*x.softmax(1)/len(x)
    predicted = task_grad + alpha*fixed_gradient(x, ids) + beta*penalty
    assert_close(total_grad, predicted, rtol=0, atol=1e-12)
    assert task_grad.abs().max() > 0
    chosen = torch.zeros_like(task_grad, dtype=torch.bool).scatter_(1, ids, True)
    assert task_grad[~chosen].abs().max() == 0
    loss.backward()
    assert router(model).weight.grad.isfinite().all()
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)


@pytest.mark.parametrize("value", [-.01, -float("inf"), float("inf"),
                                   float("nan"), True, None, "0.1"])
def test_coefficient_guard(value):
    with pytest.raises(ValueError):
        coefficient(value)


@pytest.mark.parametrize("shape", [(3,), (0, 3), (2, 1), (2, 3, 1)])
def test_no_missing_prediction_target(shape):
    with pytest.raises(ValueError):
        forward(build(), torch.empty(shape, dtype=torch.long), .1)


def test_snapshot_has_no_graph_and_uses_full_softmax_entropy():
    out = objective(build(), batches()[0], .1, .01)
    row = snapshot(out)
    assert set(row) == set(FIELDS[3:])
    assert all(type(v) in (float, int) for v in row.values())
    x = out["logits"]
    expected = -(x.log_softmax(1)*x.softmax(1)).sum(1).mean()
    assert row["entropy"] == pytest.approx(expected.item(), rel=0, abs=1e-13)
    assert row["max_abs"] == x.abs().max().item()
    assert row["peak"] == max(row[f"m{i}"] for i in range(4))/64
    assert sum(row[f"m{i}"] for i in range(4)) == 256
    assert 0 < row["entropy"] <= math.log(4)
    out["total_loss"].backward()


def test_snapshot_reports_nonfinite_metrics():
    out = objective(build(), batches()[0], .1, .01)
    out["lm_loss"] = torch.tensor(float("nan"))
    with pytest.raises(ValueError, match="Nonfinite"):
        snapshot(out)


def test_sgd_clears_old_gradient_each_time_and_preserves_every_frozen_tensor():
    model = build()
    train, _ = batches()
    opt = optimizer(model)
    w = router(model).weight
    frozen = {k: p.detach().clone() for k, p in model.named_parameters() if not p.requires_grad}
    for _ in range(2):
        result = objective(model, train, .1, .01)
        grad, = torch.autograd.grad(result["total_loss"], w, retain_graph=True)
        before = w.detach().clone()
        w.grad = torch.full_like(w, 10.)
        update(result, opt)
        assert_close(w.grad, grad, atol=1e-12, rtol=0)
        assert_close(w-before, -.1*grad, atol=1e-12, rtol=0)
        assert (w-before).norm() > 0
        for name, old in frozen.items():
            assert_close(old, model.get_parameter(name), atol=0, rtol=0)


@pytest.mark.parametrize("bad", ["missing", "nan"])
def test_bad_gradient_cannot_change_parameters(bad):
    model = build()
    w = router(model).weight
    before = w.detach().clone()
    loss = (w*float("nan")).sum() if bad == "nan" else torch.ones((), requires_grad=True)
    with pytest.raises(ValueError, match="gradient"):
        update({"total_loss": loss}, optimizer(model))
    assert_close(w, before, rtol=0, atol=0)


def test_validation_data_cannot_change_an_update():
    train, valid = batches()
    original = compare("both", train, valid, steps=2)
    changed = compare("both", train, valid.flip(1), steps=2)
    assert original[::2] == changed[::2]
    assert original[1]["lm"] != changed[1]["lm"]


@pytest.mark.parametrize("steps", [-1, 1.5, True])
def test_bad_step_count(steps):
    with pytest.raises(ValueError):
        compare("task", *batches(), steps=steps)


def test_all_126_pytorch_records_agree_with_scalar_history(tmp_path):
    path = ROOT / "reference" / "ch07" / "training.csv"
    with path.open(newline="") as stream:
        reference = list(csv.DictReader(stream))
    expected_keys = [(run, step, split) for run in RUNS for step in range(21)
                     for split in ("train", "valid")]
    result = experiment()
    assert len(result) == len(reference) == len(expected_keys) == 126
    out = tmp_path / "trial.csv"
    write(result, out)
    with pytest.raises(FileExistsError):
        write(result, out)
    with out.open(newline="") as stream:
        written = list(csv.DictReader(stream))
    assert tuple(written[0]) == FIELDS
    for row, ref, tmp, key in zip(result, reference, written, expected_keys, strict=True):
        assert set(row) == set(ref) == set(FIELDS)
        assert (row["run"], row["step"], row["split"]) == key
        assert tmp == {k: str(v) for k,v in row.items()}
        for k in FIELDS:
            if k in ("run", "split"):
                assert row[k] == ref[k]
            elif k in ("step", "dropped", "empty", "m0", "m1", "m2", "m3"):
                assert type(row[k]) is int and row[k] == int(ref[k])
            else:
                assert math.isfinite(row[k])
                assert row[k] == pytest.approx(float(ref[k]), rel=0, abs=1e-9), (key, k)
