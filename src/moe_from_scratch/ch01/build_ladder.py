"""MiniDeepSeekMoE build ladder (Section 1.5).

Two configurations and one milestone list. The configurations name the two
model sizes used throughout the book; the milestone list names the chapter
that introduces each diagnostic so a reader can map their progress against
the ladder.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True)
class MiniDeepSeekMoEConfig:
    """Reference-model hyperparameters.

    Decoder interface stays $(B, T, D) \\to (B, T, D)$ regardless of these.
    """

    name: str
    d_model: int          # D, model width
    hidden: int           # H, per-expert FFN hidden width
    n_layers: int         # number of decoder blocks
    n_heads: int          # attention heads (used in Ch. 2)
    n_routed_experts: int # E, routed expert bank size
    top_k: int            # K, routed experts per token
    n_shared_experts: int # S, shared experts (always run)
    vocab_size: int       # tokenizer vocabulary used in Ch. 2/10
    context_length: int   # T_max, training context window

    def __post_init__(self) -> None:
        for f in ("d_model", "hidden", "n_layers", "n_heads",
                  "n_routed_experts", "top_k", "vocab_size", "context_length"):
            if getattr(self, f) <= 0:
                raise ValueError(f"{f} must be positive; got {getattr(self, f)}")
        if self.n_shared_experts < 0:
            raise ValueError(f"n_shared_experts must be >= 0; got {self.n_shared_experts}")
        if self.top_k > self.n_routed_experts:
            raise ValueError(
                f"top_k ({self.top_k}) cannot exceed n_routed_experts "
                f"({self.n_routed_experts})"
            )
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )

    @property
    def active_fraction(self) -> float:
        """K / E — the active fraction from Section 1.2, ignoring shared experts."""
        return self.top_k / self.n_routed_experts

    @property
    def expert_params_one_layer(self) -> int:
        """Per-layer expert bank parameter count: (E + S) * 2 * D * H."""
        per_expert = 2 * self.d_model * self.hidden
        return (self.n_routed_experts + self.n_shared_experts) * per_expert

    @property
    def active_expert_params_per_token(self) -> int:
        """Per-token activated expert parameters: (K + S) * 2 * D * H."""
        per_expert = 2 * self.d_model * self.hidden
        return (self.top_k + self.n_shared_experts) * per_expert


# The smoke configuration: tiny enough to run on a laptop CPU.
# Two layers, four routed experts, one shared expert.
SMOKE_CONFIG = MiniDeepSeekMoEConfig(
    name="MiniDeepSeekMoE-Smoke",
    d_model=64,
    hidden=128,
    n_layers=2,
    n_heads=4,
    n_routed_experts=4,
    top_k=2,
    n_shared_experts=1,
    vocab_size=2048,
    context_length=64,
)


# The full configuration: 16 routed experts, top-2, one shared expert.
# This is the model the book ships in Chapter 10.
MAIN_CONFIG_16X2 = MiniDeepSeekMoEConfig(
    name="MiniDeepSeekMoE-16x2",
    d_model=256,
    hidden=512,
    n_layers=6,
    n_heads=8,
    n_routed_experts=16,
    top_k=2,
    n_shared_experts=1,
    vocab_size=8192,
    context_length=256,
)


@dataclass(frozen=True)
class Milestone:
    """One rung of the build ladder."""
    chapter: int
    title: str
    diagnostic: str


_MILESTONES: tuple[Milestone, ...] = (
    Milestone( 1, "From dense compute to conditional compute",
               "Active fraction K/E matches book equation; shapes pass."),
    Milestone( 2, "A dense Transformer baseline",
               "Generation runs; loss decreases on tiny dataset."),
    Milestone( 3, "Experts, routers, and the first MoE layer",
               "Naive MoE forward matches a hand-built routing-story tensor."),
    Milestone( 4, "Top-1 routing and Switch-style dispatch",
               "Load histogram and dropped-token count are reported."),
    Milestone( 5, "Top-2 routing and weighted combine",
               "Per-token gates sum to 1; top-2 beats top-1 on toy loss."),
    Milestone( 6, "Vectorized dispatch and capacity",
               "Vectorized layer matches naive layer within float tolerance."),
    Milestone( 7, "Router training and load-balancing losses",
               "Aux-loss + z-loss reduce expert-load variance during training."),
    Milestone( 8, "Shared and fine-grained routed experts",
               "Shared-only column ablates against routed-only; both contribute."),
    Milestone( 9, "Auxiliary-loss-free balancing",
               "Bias affects selection only; combine weights stay unbiased."),
    Milestone(10, "Assembling MiniDeepSeekMoE end-to-end",
               "Full forward shape (B,T,D)->(B,T,D); loss-dict keys stable."),
    Milestone(11, "Training, diagnostics, controlled experiments",
               "Ablation matrix produces consistent loss-curve dashboard."),
    Milestone(12, "Inference, performance, and scaling",
               "Active-parameter accounting matches measured FLOPs/token."),
)


def chapter_milestones() -> Sequence[Milestone]:
    """Return the 12 build-ladder milestones in chapter order."""
    return _MILESTONES
