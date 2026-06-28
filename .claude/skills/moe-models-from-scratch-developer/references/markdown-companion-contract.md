# Markdown companion contract

Every section produces two files, co-located:

```text
book/latex_book_skeleton/chapters/chXX/sections/NN-section-slug.tex   # production LaTeX
book/latex_book_skeleton/chapters/chXX/sections/NN-section-slug.md    # readable companion
```

Every chapter also has a wrapper pair:

```text
book/latex_book_skeleton/chapters/chXX/chapter.tex   # \chapter title + \ChapterCovers + \input lines
book/latex_book_skeleton/chapters/chXX/chapter.md    # H1 title + chapter-covers list + chapter intro + links to each section .md
```

The `.tex` is the production source; the `.md` is the readable companion so the book is reviewable without a TeX toolchain.

## chapter.md structure

```markdown
# Chapter <N> — <Chapter title>

**This chapter covers**

- <bullet from \ChapterCovers item 1>
- <bullet from \ChapterCovers item 2>
- <bullet from \ChapterCovers item 3>

<Chapter intro line — the one prose line between \ChapterCovers and the first \input.>

## Sections

- [<N>.1 <Section title>](sections/01-...md)
- [<N>.2 <Section title>](sections/02-...md)
- ...
```

Regenerate with `python tools/gen_chapter_md.py` whenever a chapter.tex title, ChapterCovers list, or intro changes.

## What the `.md` must contain

In top-to-bottom order:

1. **H1 title.** `# <chapter>.<section> <Section title>` — e.g. `# 1.1 The dense FFN bottleneck`.
2. **Opening prose.** Mirror the `.tex` opening paragraph(s) verbatim or with minor wording adjustments.
3. **Figure callout.** Do not embed TikZ. Use a quoted callout:
   > **Figure 1.1** — Dense decoder block with the FFN path highlighted as the always-on compute region. Rendered via TikZ in the PDF version.
   Optionally include a simple ASCII / Mermaid sketch when the structure is small.
4. **Tensor / notation block.** Same prose as `.tex`, with symbols typeset using inline math (`$D$`, `$B \times T$`).
5. **Equation.** Use `$$ ... $$` for displayed equations. Mirror the `.tex` equation wrapper exactly.
6. **Listing.** Use fenced code blocks with the language tag (`` ```python ``). The code shown must match the function/class exported from `src/moe_from_scratch/chXX/`.
7. **Table.** Standard GitHub-flavored Markdown table. Mirror the `.tex` table wrapper rows.
8. **Diagnostic.** Quoted callout, mirroring the `.tex` `checkpointbox`:
   > **Diagnostic.** A small cost table proving that increasing H increases every token path.
9. **Bridge.** Final paragraph matches the `.tex` bridge sentence.

## What the `.md` must NOT contain

- No `\begin{figure}`, `\begin{table}`, `\begin{lstlisting}`, `\begin{equation}`, or `\input{...}` directives.
- No raw TikZ.
- No references to compile steps.
- No content that contradicts the `.tex` (drift is a defect; the section is not done if the two diverge).

## Math rendering

GitHub renders inline `$...$` and block `$$...$$` LaTeX math. Use the LaTeX math source straight from the `.tex` equation wrapper. Do not invent alternate notation.

## Tables in Markdown

For the dense-FFN cost example:

```markdown
| Symbol | Meaning           | Shape       |
|--------|-------------------|-------------|
| $B$    | batch size        | scalar      |
| $T$    | sequence length   | scalar      |
| $D$    | model width       | scalar      |
| $H$    | FFN hidden width  | scalar      |
| $x$    | block input       | $(B, T, D)$ |
```

## Listings in Markdown

```python
def dense_ffn(x: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor) -> torch.Tensor:
    # x: (B, T, D); W1: (D, H); W2: (H, D)
    return F.gelu(x @ W1) @ W2
```

The function name and signature must match `src/moe_from_scratch/chXX/...` exactly.

## Parity check

Before considering a section done:

- The `.md` and `.tex` open with the same problem framing.
- The `.md` contains an entry for every `\input{...}` in the `.tex` (figure callout, equation, listing, table, diagnostic).
- The bridge sentence is identical (up to grammar).
- The companion code in `src/moe_from_scratch/chXX/` and the example in `examples/chXX/` match the listings shown in both files.
