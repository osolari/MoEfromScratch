"""Show how a zero upper triangle can conceal a normalization error."""
import torch


def test_mask_order():
    scores = torch.zeros(4, 4)
    mask = torch.ones_like(scores, dtype=torch.bool).tril()
    correct = scores.masked_fill(~mask, -torch.inf).softmax(-1)
    wrong = scores.softmax(-1).masked_fill(~mask, 0)
    assert not correct.triu(1).any() and not wrong.triu(1).any()
    torch.testing.assert_close(correct.sum(-1), torch.ones(4))
    torch.testing.assert_close(wrong.sum(-1), torch.arange(1, 5) / 4)
    torch.testing.assert_close(correct[2], torch.tensor([1/3, 1/3, 1/3, 0.]))
