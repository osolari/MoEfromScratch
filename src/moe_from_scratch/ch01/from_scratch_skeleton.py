"""Supplementary lab 1.4 explores the shape of a decoder's FFN branch.

The lab package implements an ExpertMLP subclass in ch03. The router,
MoE layer and MiniDeepSeekMoE classes here are stubs. The manuscript
uses separate programs in book/saim/ch03 through book/saim/ch10.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class MoEInterface(nn.Module, ABC):
    """Enforce the lab's branch interface.

    forward maps ``x`` of shape ``(B, T, D)`` to ``y`` of the same shape.
    The base class wraps subclass output in a shape assertion so the
    interface invariant is enforced at runtime, not just in the docstring.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

    @abstractmethod
    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        """Subclasses implement the real computation here."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"expected x of shape (B, T, {self.d_model}); got {tuple(x.shape)}"
            )
        y = self._forward(x)
        if y.shape != x.shape:
            raise RuntimeError(
                f"interface violation: input {tuple(x.shape)} != output {tuple(y.shape)}"
            )
        return y


class Router(nn.Module):
    """Maps tokens to expert scores.

    Input:  ``x`` shape ``(B, T, D)``
    Output: scores shape ``(N, E)`` where ``N = B * T``.
    """

    def __init__(self, d_model: int, n_experts: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: ARG002
        raise NotImplementedError("Router stub. For routing, see book/saim/ch03.")


class ExpertMLP(nn.Module):
    """One expert; same shape as the dense FFN from Section 1.1.

    Input/Output: shape ``(*, D)`` where ``*`` can be ``(N,)`` or ``(B, T)``.
    """

    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.hidden = hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: ARG002
        raise NotImplementedError("Use moe_from_scratch.ch03.ExpertMLP for the lab.")


class MoELayer(MoEInterface):
    """Top-K routed MoE FFN, the drop-in replacement for ``DenseFFN``."""

    def __init__(self, d_model: int, hidden: int, n_experts: int, top_k: int) -> None:
        super().__init__(d_model)
        if top_k > n_experts or top_k <= 0:
            raise ValueError(f"need 1 <= top_k <= n_experts; got K={top_k}, E={n_experts}")
        self.hidden = hidden
        self.n_experts = n_experts
        self.top_k = top_k

    def _forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: ARG002
        raise NotImplementedError("MoELayer stub. For dispatch, see book/saim/ch03.")


class MiniDeepSeekMoE(MoEInterface):
    """Sketch of the expert branch inside the Chapter 10 decoder.

    Layer = sum of shared expert outputs + top-K of routed experts using
    auxiliary-loss-free bias-balanced selection (Chapter 9). The router bias
    affects selection only; final combine weights are unbiased.
    """

    def __init__(
        self,
        d_model: int,
        hidden: int,
        n_experts: int,
        top_k: int,
        n_shared: int,
    ) -> None:
        super().__init__(d_model)
        if n_shared < 0:
            raise ValueError(f"n_shared must be >= 0; got {n_shared}")
        if top_k > n_experts or top_k <= 0:
            raise ValueError(f"need 1 <= top_k <= n_experts; got K={top_k}, E={n_experts}")
        self.hidden = hidden
        self.n_experts = n_experts
        self.top_k = top_k
        self.n_shared = n_shared

    def _forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: ARG002
        raise NotImplementedError("Branch stub. For the decoder, see book/saim/ch10.")
