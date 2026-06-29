# 1.4 What from scratch means for this book

Sections 1.2 and 1.3 introduced two new objects — a router and a per-token gate — and the temptation now is to reach for a library that wraps both behind a single call. We will not do that. The point of this book is the opposite: every tensor that crosses an MoE boundary is named, shaped, and assertable, and every line of model code mirrors a listing the reader has already read. A one-line library call hides the failure mode at the centre of MoE engineering (whose gates? which experts? how is the bias used?); a transparent router–dispatch–expert–combine pipeline exposes it. The price is that we write more code; the payoff is that we can debug what we wrote.

> **Figure 1.4** — The build ladder. Each rung is concrete and tested before we climb to the next: hand-built tensors first, vectorized PyTorch next, then training scripts and the assembled reference model. Rendered via TikZ in the PDF version.

```text
  ┌────────────────────────────────────────────────┐
  │ Rung 1  Scalar / by-hand                       │  Section 1.3
  │   4 tokens, 4 experts, top-2 picked by pencil  │
  └───────────────────────┬────────────────────────┘
                          ▲
  ┌───────────────────────┴────────────────────────┐
  │ Rung 2  Vectorized PyTorch                     │  Chapters 3–9
  │   torch.topk, F.softmax, batched dispatch      │
  └───────────────────────┬────────────────────────┘
                          ▲
  ┌───────────────────────┴────────────────────────┐
  │ Rung 3  Training & smoke tests                 │  Chapters 10–12
  │   examples/, tests/, validator, dashboards     │
  └────────────────────────────────────────────────┘
  Contract: every section ships
  .tex + .md + figure + table + equation + listing + code + example + test
  Out of scope: kernels, distributed schedulers, deploy.
```

Figure 1.4 draws the build as a three-rung ladder with a banner naming the contract and a strip naming the explicit out-of-scope. The build proceeds in three rungs. The first is the by-hand example we just finished in Section 1.3: a $(4, 4)$ score matrix, top-$K$ chosen by inspection, gates printed as decimals. The second is vectorized PyTorch: the same logic written with `torch.topk`, `F.softmax`, batched dispatch into expert MLPs, and a weighted combine. The third is the assembled reference model and the things you do with it once it runs: training script, smoke tests, dashboards. We climb the ladder one rung at a time so each rung is testable on its own.

Before declaring any new class, take inventory of what is already named. Sections 1.1–1.3 introduced $B, T, D, H, N$; the constants $E$ (routed experts) and $K$ (top-$K$); and three tensors — router scores $s \in \mathbb{R}^{N \times E}$, the index set $\mathcal{T}_t \subset \{1,\dots,E\}$ of size $K$, and the gate matrix $g \in \mathbb{R}^{N \times K}$. With those names settled, the rest of the book lives inside one promise: the MoE layer keeps the decoder interface intact.

**Table 1.4 — The from-scratch contract for this book.** Left column: what every chapter delivers. Middle: how each deliverable is verified. Right: what we leave to other resources.

| Deliverable     | What "from scratch" means here                                                                                                                       | Verification artifact                                                                                  | Out of scope                                                                            |
|-----------------|------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------|
| Prose pair      | Each section ships a `.tex` (production) and a `.md` (reading copy); both follow problem → figure → shape → math → code → diagnostic.                | Section validator + `checklist_from_index(...).is_complete()`.                                         | Slide decks; survey writing; multi-paper comparisons.                                   |
| Tensor shapes   | Every tensor name and rank is fixed before the listing it appears in. The decoder interface stays $(B, T, D) \to (B, T, D)$.                         | `MoEInterface` wraps subclass `_forward` and raises `RuntimeError` on shape drift.                     | Production attention kernels, fused dispatch ops.                                       |
| Code path       | A real Python module under `src/moe_from_scratch/chXX/` with a matching example under `examples/chXX/` and a pytest under `tests/chXX/`.             | `pytest tests/chXX/ -q` + checklist `code/example/test` fields.                                        | Distributed training, expert-parallel kernels (Ch. 12 conceptual only).                  |
| Diagnostic      | A single concrete check that fails when one line is broken — not just "it ran".                                                                      | `assert` in the example script; matching pytest asserts.                                               | Wall-clock benchmarking, full ablation grids (Ch. 11 covers ablation, but as a chapter). |
| Reference model | `MiniDeepSeekMoE-16x2`: one faithful, runnable model built bottom-up. Router bias affects selection only; combine weights use unbiased scores.       | Skeleton declared here; concrete assembly verified in Ch. 10 smoke tests.                              | A pretrained checkpoint, a tokenizer release, an inference server.                      |

That interface is the only equation Chapter 1 actually pins down — everything else in the book is filling it in.

$$
\mathrm{MoELayer}\colon\;
\mathbb{R}^{B \times T \times D}
\;\longrightarrow\;
\mathbb{R}^{B \times T \times D},
\qquad
\bigl(\mathrm{MoELayer}(x)\bigr).\mathtt{shape} \;=\; x.\mathtt{shape}
\quad\text{for every concrete implementation in Chapters 3--10.}
$$

The equation says exactly two things. First, every `MoELayer` in this book is a drop-in replacement for the dense FFN of Section 1.1: same input shape, same output shape. Second, this is not just a comment in a docstring — the listing below builds it into a base class that wraps subclass implementations with a runtime assertion. A subclass that drops or duplicates tokens raises `RuntimeError` immediately; a caller that hands a wrong-rank tensor raises `ValueError`.

```python
class MoEInterface(nn.Module, ABC):
    # Every MoE block honours (B, T, D) -> (B, T, D).
    def __init__(self, d_model):
        super().__init__(); self.d_model = d_model

    @abstractmethod
    def _forward(self, x): ...

    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"expected (B, T, {self.d_model}); got {tuple(x.shape)}")
        y = self._forward(x)
        if y.shape != x.shape:
            raise RuntimeError(f"interface violation: {tuple(x.shape)} != {tuple(y.shape)}")
        return y

class Router(nn.Module):           # x (B,T,D) -> scores (N, E).   Built in Ch. 3.2.
    def __init__(self, d_model, n_experts): ...
    def forward(self, x): raise NotImplementedError

class ExpertMLP(nn.Module):        # x (*, D) -> y (*, D).         Built in Ch. 3.1.
    def __init__(self, d_model, hidden): ...
    def forward(self, x): raise NotImplementedError

class MoELayer(MoEInterface):      # Top-K routed FFN.             Built in Ch. 3-6.
    def __init__(self, d_model, hidden, n_experts, top_k): ...
    def _forward(self, x): raise NotImplementedError

class MiniDeepSeekMoE(MoEInterface):   # Reference model.          Assembled in Ch. 10.
    def __init__(self, d_model, hidden, n_experts, top_k, n_shared): ...
    def _forward(self, x): raise NotImplementedError
```

The listing declares the four objects every later chapter will fill in: `Router` (Chapter 3.2), `ExpertMLP` (Chapter 3.1), `MoELayer` (Chapters 3–6), and `MiniDeepSeekMoE` (Chapter 10). All four exist in `src/moe_from_scratch/ch01/from_scratch_skeleton.py` today and instantiate cleanly; their `forward` methods raise `NotImplementedError` until the chapter that builds them. The skeleton is what we hand to readers who jump to Chapter 7: they can read the interface without skimming Chapters 3–6.

The diagnostic for this section is meta. Section 1.4 promises that every section in the book ships a fixed set of artifacts; the diagnostic is a function that verifies the promise on a real section. The example script under `examples/ch01/` runs `checklist_from_index` against the section index for Section 1.1 and asserts that all eleven items (section `.tex`, section `.md`, `chapter.tex`, `chapter.md`, figure, table, listing, equation, code, example, test) are present. It then runs the same check on Section 4.1 (the first section of Chapter 4, not yet drafted) and confirms that the checklist correctly reports `md` as missing, so a not-yet-drafted section cannot silently masquerade as done.

> **Diagnostic.** Checklist that every chapter must include shapes, a code path, and a verification artifact. Run `python examples/ch01/section_1_4_from_scratch_contract.py` and verify Section 1.1 reports `OK` for all eleven items while Section 4.1 reports `missing = ['md', 'code', 'example', 'test']`. Then `pytest tests/ch01/ -q` should add at least 20 new tests covering skeleton instantiation, interface assertions, and the checklist's correctness against the live repository.

With the boundary defined, we can plan the exact model we will build.
