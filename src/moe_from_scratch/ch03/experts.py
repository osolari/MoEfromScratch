"""Expert MLPs as named FFNs (Section 3.1).

The dense FFN from Section 2.4 is one ``DenseFFN(d_model, hidden)`` module
that every token visits. The MoE replacement keeps the per-token shape
contract but holds a bank of ``E`` independent FFNs; the router (Section 3.2)
decides which subset of them runs for each token. This module ships the bank.

The concrete ``ExpertMLP`` here is a subclass of the Chapter 1 skeleton, so
``isinstance(expert, moe_from_scratch.ch01.ExpertMLP)`` is true and the
locked constructor signature ``(d_model, hidden)`` from Section 1.6 still
holds. The 'expert' framing is purely organisational: which expert this MLP
represents is determined by its position in ``ExpertBank``, not by any
stored ID inside the module.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_from_scratch.ch01 import ExpertMLP as _ExpertMLPSkeleton


class ExpertMLP(_ExpertMLPSkeleton):
    """One expert FFN; same shape contract as ``DenseFFN``.

    Inherits the Chapter 1 skeleton so the locked ``(d_model, hidden)``
    constructor signature (and the ``isinstance`` relation) survive.
    """

    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__(d_model=d_model, hidden=hidden)
        if min(d_model, hidden) <= 0:
            raise ValueError("d_model and hidden must be positive")
        self.up = nn.Linear(d_model, hidden, bias=False)        # (D, H)
        self.down = nn.Linear(hidden, d_model, bias=False)      # (H, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 2 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"expert input must have last dim {self.d_model}; "
                f"got shape {tuple(x.shape)}"
            )
        return self.down(F.gelu(self.up(x)))


class ExpertBank(nn.Module):
    """A bank of ``n_experts`` independent ``ExpertMLP`` instances.

    Experts are identified by their integer index ``0..n_experts-1``. Section
    3.2's router will produce a ``(N, E)`` score tensor whose columns are
    indexed the same way.
    """

    def __init__(self, n_experts: int, d_model: int, hidden: int) -> None:
        super().__init__()
        if min(n_experts, d_model, hidden) <= 0:
            raise ValueError("n_experts, d_model, hidden must be positive")
        self.n_experts = n_experts
        self.d_model = d_model
        self.hidden = hidden
        self.experts = nn.ModuleList([
            ExpertMLP(d_model=d_model, hidden=hidden) for _ in range(n_experts)
        ])

    def __len__(self) -> int:
        return self.n_experts

    def __getitem__(self, i: int) -> ExpertMLP:
        return self.experts[i]

    def forward_all(self, x: torch.Tensor) -> torch.Tensor:
        """Apply every expert to the same input ``x``.

        Args:
            x: shape ``(*, D)`` -- e.g. ``(B, T, D)`` or ``(N, D)``.

        Returns:
            shape ``(E, *, D)`` -- one slab per expert, concatenated on
            a new leading axis. This is the diagnostic view: every expert
            sees the same input, so the slabs differ only by parameters.
        """
        return torch.stack([expert(x) for expert in self.experts], dim=0)

    @property
    def num_parameters(self) -> int:
        """Total parameters in the bank: ``E * 2 * d_model * hidden``."""
        return self.n_experts * 2 * self.d_model * self.hidden
