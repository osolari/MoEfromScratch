import torch
from torch.testing import assert_close
from step_01_cost import choose, sci


def example(d):
    s = torch.tensor([[.60, .50, .40, .20]], dtype=torch.double)
    bias = s.new_tensor([-d, 0., d, 0.])
    ids, gates = choose(s.logit(), bias, 2)
    return s, bias, ids, gates


def check_gates(scores, ids, gates):
    selected = scores.gather(1, ids)
    expected = selected / selected.sum(1, keepdim=True)
    assert_close(gates, expected, rtol=0., atol=1e-12)


def contribution():
    s, bias, ids, gates = example(.12)
    assert ids.tolist() == [[2, 1]]
    check_gates(s, ids, gates)
    outputs = s.new_tensor([[9., 0.], [0., 9.]])
    return gates @ outputs


if __name__ == "__main__":
    for d in (0., .08, .12, .14):
        s, bias, ids, gates = example(d)
        check_gates(s, ids, gates)
        print("d", sci(d, 2), "IDs", ids.tolist(),
              "gates", sci(gates, 5))

    s, bias, ids, gates = example(.12)
    wrong = (s + bias).gather(1, ids)
    wrong = wrong / wrong.sum(1, keepdim=True)
    assert not torch.allclose(wrong, gates)
    assert_close(example(.14)[3], gates)
    print("Adjusted gates", sci(wrong, 5))
    print("Routed output", sci(contribution(), 2))
