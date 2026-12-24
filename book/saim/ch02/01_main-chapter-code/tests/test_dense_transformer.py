import pytest
import torch
from torch.nn import functional as F
from exercise_solutions import CHECKS
from step_01_data import ALPHABET, batch, decode, documents, encode, windows
from step_02_embeddings import Embeddings
from step_03_attention import CausalAttention
from step_04_model import Config, DenseLM
from step_05_train import loss_fn, train, evaluate, generate


@pytest.mark.parametrize("check", CHECKS, ids=[x.__name__ for x in CHECKS])
def test_exercise(check):
    torch.manual_seed(31)
    check()


def test_split():
    tr, va = documents()
    assert len(tr) == 400 and len(va) == 112
    assert len(set(tr + va)) == 512 and set(tr).isdisjoint(va)
    assert (tr, va) == documents()


def test_window_and_batch():
    tr, _ = documents()
    w = windows(tr, 8)
    assert len(w) == sum(len(d) - 8 for d in tr)
    x, y = batch(w, 2, torch.Generator().manual_seed(4))
    assert x.shape == y.shape == (2, 8) and x.dtype == torch.long
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert decode(encode(ALPHABET)) == ALPHABET


def test_bad_context():
    with pytest.raises(ValueError):
        Embeddings(5, 2, 4)(torch.zeros(1, 3, dtype=torch.long))
    with pytest.raises(ValueError):
        CausalAttention(7, 2, 4)
    with pytest.raises(ValueError):
        windows(["ab"], 2)


def test_attention_independent_reference():
    torch.manual_seed(3)
    m = CausalAttention(4, 2, 3).double()
    x = torch.randn(2, 3, 4, dtype=torch.float64)
    q, k, v = m.qkv(x).chunk(3, -1)
    expected = []
    for t in range(3):
        heads = []
        for h in range(2):
            sl = slice(2*h, 2*h+2)
            s = (q[:, t:t+1, sl] * k[:, :t+1, sl]).sum(-1) / 2**.5
            heads.append((s.softmax(-1).unsqueeze(-1)*v[:, :t+1, sl]).sum(1))
        expected.append(torch.cat(heads, -1))
    torch.testing.assert_close(m(x), m.out(torch.stack(expected, 1)))


def test_full_model_causality():
    torch.manual_seed(4)
    m = DenseLM().eval()
    x = torch.tensor([[1, 2, 3, 4]])
    y = torch.tensor([[1, 2, 3, 5]])
    torch.testing.assert_close(m(x)[:, :3], m(y)[:, :3])
    torch.testing.assert_close(m(x)[:, :3], m(x[:, :3]))


def test_loss_and_backward():
    torch.manual_seed(5)
    m = DenseLM()
    x = torch.randint(29, (2, 8))
    y = torch.randint(29, (2, 8))
    z = m(x)
    loss = loss_fn(z, y)
    expected = -z.log_softmax(-1).gather(-1, y.unsqueeze(-1)).mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in m.parameters())


@pytest.mark.parametrize("training", [True, False])
def test_inference_restores_mode_even_on_failure(training, monkeypatch):
    model = DenseLM().train(training)
    rows = encode("ada ").reshape(1, -1)
    rng = torch.Generator().manual_seed(23)
    assert evaluate(model, rows) > 0
    assert model.training is training
    assert generate(model, "ada ", 0, rng) == "ada "
    assert len(generate(model, "ada ", 1, rng)) == 5
    assert model.training is training
    with pytest.raises(KeyError):
        generate(model, "?", 1, rng)
    assert model.training is training

    def fail(ids):
        assert not model.training
        raise RuntimeError("injected forward failure")

    monkeypatch.setattr(model, "forward", fail)
    with pytest.raises(RuntimeError, match="injected"):
        evaluate(model, rows)
    assert model.training is training
    with pytest.raises(RuntimeError, match="injected"):
        generate(model, "ada ", 1, rng)
    assert model.training is training


def test_invalid_sampling_and_empty_evaluation():
    model = DenseLM()
    for prompt, count in [("", 1), ("a", -1), ("a", 0.5), ("a", True)]:
        with pytest.raises(ValueError):
            generate(model, prompt, count, torch.Generator())
    for shape in ((0, 4), (4, 1), (4,)):
        with pytest.raises(ValueError):
            evaluate(model, torch.empty(shape, dtype=torch.long))
    assert model.training


def test_training_smoke():
    _, r = train(steps=10)
    assert r['history'][-1]['valid_nll'] < r['history'][0]['valid_nll']
    assert r['steps'] == 10 and r['update_seconds'] > 0


def test_unmasked_negative_control():
    torch.manual_seed(12)
    attention = CausalAttention(8, 2, 4)
    x = torch.randn(1, 4, 8)
    changed = x.clone()
    changed[:, 3] += 10
    with torch.no_grad():
        attention.allowed.fill_(True)
        a, weights = attention(x, True)
        b = attention(changed)
    assert weights.triu(1).count_nonzero() > 0
    assert not torch.allclose(a[:, :3], b[:, :3])


def test_checkpoint_and_split_fingerprint(tmp_path):
    import json
    from step_06_diagnostics import compare_row
    m, r = train(steps=2)
    torch.save(m.state_dict(), tmp_path / 'weights.pt')
    p = tmp_path / 'metrics.json'
    p.write_text(json.dumps(r))
    row = compare_row(tmp_path)
    assert row['parameters'] == 23168
    assert row['training_tokens'] == 512
    assert row['router_load'] is None and row['dropped_assignments'] is None
    r['split_sha256'] = 'invalid'
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError, match='document split changed'):
        compare_row(tmp_path)
