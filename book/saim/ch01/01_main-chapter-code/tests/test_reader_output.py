"""Exercise the real tensor path and the two new routing illustrations."""

import torch
from moefs_display import sci
from step_03_weighted import main as trace_four_rows


def test_tensor_display_is_local_and_keeps_autograd():
    x = torch.tensor([9 / 17, 8 / 17], dtype=torch.float64, requires_grad=True)
    before = x.detach().clone()
    assert sci(x) == "[5.294e-01, 4.706e-01]"
    assert torch.equal(x, before)
    x.square().sum().backward()
    torch.testing.assert_close(x.grad, 2 * before)


def test_aligned_rows(capsys):
    trace_four_rows()
    rows = capsys.readouterr().out.splitlines()
    assert len(rows) == 6
    assert rows[1] == "[0, 2]   [5.294e-01, 4.706e-01]   [3.882e+00, 1.529e+00]"
    assert rows[-1] == "Wrong broadcast: [4.235e+00, 1.412e+00]"


def test_selection_bias_uses_original_scores():
    s = torch.tensor([.9, .2, .8, .1], dtype=torch.float64)
    b = s.new_tensor([0, .65, -.1, 0])
    original = s.topk(2).indices
    chosen = (s+b).topk(2).indices
    assert original.tolist() == [0, 2] and chosen.tolist() == [0, 1]
    gates = s[chosen] / s[chosen].sum()
    wrong = (s+b)[chosen] / (s+b)[chosen].sum()
    torch.testing.assert_close(gates, s.new_tensor([9/11, 2/11]))
    torch.testing.assert_close(wrong, s.new_tensor([18/35, 17/35]))
    assert not torch.allclose(gates, wrong)


def test_top_one_exercise_checks_trace_and_prints_gate(monkeypatch, capsys):
    import exercise_solutions as solutions
    calls = []
    check = solutions.check_trace

    def record(x, scores, trace, k):
        calls.append(k)
        check(x, scores, trace, k)

    monkeypatch.setattr(solutions, "check_trace", record)
    solutions.main()
    assert calls == [1]
    assert "K=1 ID 0 gate 1.0e+00 first row: [2.0e+00, 2.0e+00]" in capsys.readouterr().out


def test_mixture_slope_away_from_tie():
    s = torch.tensor([.6, .2], dtype=torch.float64, requires_grad=True)
    outputs = s.new_tensor([2., 6.])
    for k, result, slope in [(1, 2., 0.), (2, 3., -1.25)]:
        v, ids = s.topk(k)
        mixture = (v * outputs[ids]).sum() / v.sum()
        grad, = torch.autograd.grad(mixture, s)
        torch.testing.assert_close(mixture, s.new_tensor(result))
        torch.testing.assert_close(grad[0], s.new_tensor(slope))
