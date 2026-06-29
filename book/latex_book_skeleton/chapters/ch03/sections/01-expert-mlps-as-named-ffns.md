# 3.1 Expert MLPs as named FFNs

Section 2.6 closed the dense baseline as the first row of the comparison table. The MoE rows that the next eight chapters will add to that table differ from the dense row in exactly one place: the FFN sub-layer. This section makes the smallest possible move toward that difference — it clones the dense FFN four times and labels the copies expert 0 through expert 3. No router yet, no selection logic, no dispatch. The point of starting here is to show that an "expert" is not a new kind of object; it is the FFN from Section 2.4, instantiated $E$ times under a list-indexed name.

> **Figure 3.1** — On the left, Chapter 2's single `DenseFFN`. On the right, four `ExpertMLP` instances stacked in an `ExpertBank`, each with its own $W_1^{(i)}$ and $W_2^{(i)}$ but the same shape contract as the dense block. Today every expert sees every token (the faint arrows from $x$ fan out to all four); Section 3.2 will replace those fans with a sparse selection. Rendered via TikZ in the PDF version.

```text
   chapter 2: one DenseFFN                  chapter 3.1: ExpertBank of E
   ──────────────────────                   ─────────────────────────────
                                                       ┌── ExpertMLP_0  W_1^(0), W_2^(0) ──┐
   x (B,T,D) ──► DenseFFN ──► y (B,T,D)     x (B,T,D) ─┤── ExpertMLP_1  W_1^(1), W_2^(1) ──┤
                  W_1 (D,H)                            ├── ExpertMLP_2  W_1^(2), W_2^(2) ──┼──► forward_all(x)
                  W_2 (H,D)                            └── ExpertMLP_3  W_1^(3), W_2^(3) ──┘     (E, B, T, D)
                  2DH params

   today: forward_all(x) runs every expert (E·2DH params total).
   Chapter 3.2: a router will choose K << E of them per token, so active params/token stay ~K·2DH.
```

Take the chapter-3 anchor mini-example: keep the chapter-2 shape constants $B = 2$, $T = 8$, $D = 16$, $H = 64$ and add $E = 4$ experts. The bank stores $E \cdot 2 D H = 4 \cdot 2{,}048 = 8{,}192$ parameters, the four-times-larger version of the $2{,}048$-parameter dense FFN. The *total* column of the comparison table moves; the *active per token* column will catch up only when a router lands.

Name the new objects. We keep $B, T, D, H$ from earlier chapters. The constants $E$ (the number of routed experts, declared in Section 1.2) and $K$ (the top-$K$ choice, declared in the same section) finally enter live code; for this section we use $E = 4$ and have not yet introduced selection, so $K$ does not appear until Section 3.3. One new code object: `ExpertBank`, an `nn.ModuleList` of $E$ `ExpertMLP` instances exposed through `bank[i]` for any expert index $i \in \{0, \dots, E-1\}$ and through `forward_all(x)` as a diagnostic helper that runs every expert on the same input.

**Table 3.1 — Dense FFN versus the chapter-3 expert bank.** The bank stores $E$ copies of the same shape; the router (Section 3.2) will choose which subset of them actually runs per token.

| Concept            | Shape / class                                       | What it is                                                                                                | Anchor number ($E=4$, $D=16$, $H=64$)         |
|--------------------|-----------------------------------------------------|-----------------------------------------------------------------------------------------------------------|-----------------------------------------------|
| Dense FFN          | `DenseFFN` from Section 2.4                          | One module that every token visits in the baseline.                                                       | $2 D H = 2{,}048$ params.                     |
| Single expert      | `ExpertMLP` (subclass of the Chapter-1 skeleton)     | Same constructor signature, same per-token semantics; just $i \in \{0, \dots, E-1\}$ many of them.       | $2 D H = 2{,}048$ params each.                |
| Expert bank        | `ExpertBank.experts : nn.ModuleList[ExpertMLP]`      | A list-indexed collection; expert IDs are list positions, not stored fields.                              | $E \cdot 2 D H = 8{,}192$ params for $E = 4$. |
| `forward_all(x)`   | $(*, D) \to (E, *, D)$                              | Diagnostic helper: stack every expert's output on a new leading axis.                                     | $(E, B, T, D) = (4, 2, 8, 16)$.               |
| Identity to Ch. 1  | `isinstance(expert, ch01.ExpertMLP)`                | Subclasses the locked skeleton; Section 1.6's signature check still passes.                                | True for every expert.                        |
| **Diagnostic**     | —                                                   | *Falsifiable:* `forward_all(x).shape == (E, B, T, D)` AND every expert pair differs on the same input.    | All $\binom{E}{2} = 6$ pairs differ for $E = 4$, seed 0. |

A single expert is identical, line for line, to the dense FFN of Section 2.4.

$$
\mathrm{ExpertMLP}_i(x)
\;=\;
\mathrm{GELU}\bigl(x\, W_1^{(i)}\bigr)\, W_2^{(i)},
\qquad
W_1^{(i)} \in \mathbb{R}^{D \times H},
\;\;
W_2^{(i)} \in \mathbb{R}^{H \times D},
\qquad
i \in \{0, 1, \dots, E-1\}.
$$

The equation is the dense-FFN equation from Section 1.1 with a per-expert superscript on the weights. Nothing else changes. In particular, the constructor signature `ExpertMLP(d_model, hidden)` is the one locked in Section 1.6: `ch03.ExpertMLP` is a subclass of the Chapter 1 skeleton, so `isinstance(expert, ch01.ExpertMLP)` holds and `check_signatures()` from Section 1.6 still passes after Chapter 3 lands. The "expert" framing is purely organisational — which expert this MLP represents is the position of its module in the bank's list, not a field stored inside the module.

```python
from moe_from_scratch.ch01 import ExpertMLP as _ExpertMLPSkeleton  # locked signature

class ExpertMLP(_ExpertMLPSkeleton):
    def __init__(self, d_model, hidden):
        super().__init__(d_model=d_model, hidden=hidden)
        self.up   = nn.Linear(d_model, hidden,  bias=False)        # W1: (D, H)
        self.down = nn.Linear(hidden,  d_model, bias=False)        # W2: (H, D)
    def forward(self, x):                                          # (*, D) -> (*, D)
        return self.down(F.gelu(self.up(x)))

class ExpertBank(nn.Module):
    def __init__(self, n_experts, d_model, hidden):
        super().__init__()
        self.n_experts, self.d_model, self.hidden = n_experts, d_model, hidden
        self.experts = nn.ModuleList([
            ExpertMLP(d_model=d_model, hidden=hidden) for _ in range(n_experts)
        ])
    def forward_all(self, x):                                      # (*, D) -> (E, *, D)
        return torch.stack([expert(x) for expert in self.experts], dim=0)

# Mini-example (chapter anchor E=4, D=16, H=64, B=2, T=8):
bank  = ExpertBank(n_experts=4, d_model=16, hidden=64)
slabs = bank.forward_all(torch.randn(2, 8, 16))                    # (4, 2, 8, 16)
assert slabs.shape == (4, 2, 8, 16)
assert sum(p.numel() for p in bank.parameters()) == 4 * 2 * 16 * 64 == 8192
```

The diagnostic for this section is the strongest possible no-collusion check: run every expert on the same input and verify that (a) each output preserves the $(B, T, D)$ shape, and (b) no two experts produce the same output. Property (b) is what makes the bank useful — if random initialisation collapsed every expert onto the same function, dispatch would be meaningless. With $E = 4$ and seed $0$ all $\binom{4}{2} = 6$ pairs produce distinct outputs on a fresh $(B, T, D)$ batch.

> **Diagnostic.** Run all experts on the same token and compare output shapes. Run `python examples/ch03/section_3_1_expert_mlps_as_named_ffns.py` and verify the printed lines: `E=4  D=16  H=64  T=8  B=2`; `bank parameters: counted = 8192    formula = E * 2 * D * H = 8192`; `ExpertMLP.__init__ signature: ('self', 'd_model', 'hidden')`; `forward_all(x).shape = (4, 2, 8, 16)    expected = (4, 2, 8, 16)`; `distinct expert outputs on x: 6 / 6 pairs differ`. Then `pytest tests/ch03/ -q` should add at least 17 new tests (ch03 17/17) covering the locked Chapter-1 signature, parameter scaling in $E$, the `forward_all` shape contract, independence of expert parameters, and the row-selective gradient pattern when only one expert runs.

Experts need a token-dependent selection mechanism: the router.
