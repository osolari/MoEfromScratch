# MoE Models from Scratch — C027 recovery

**23 December 2026 · Approved C027 edition.** Overleaf's `main` branch now
points to `e7a0d0c77b70d104fb76997d3889b1d25949939b`. All 1,282 published
files matched the approved C027 archive, including the 96 transcripts.

## Original upload

The original upload selected `book/latex_book_skeleton/` in the local
`MoEfromScratch` checkout on `main` at
`2ee91ce7506f0f32f822ad7a9b3fee56baf3274b`. The mirror copied all 378
selected files faithfully. The mistake was selecting an earlier scaffold
and treating a structural validator as proof that the book was complete.
That validator requires a section and its four wrapper files. It accepts
placeholder text and code.

[Overleaf](https://www.overleaf.com/project/6b2c3c58323f9be3dbaff176)
advertised `HEAD` on `main` at `f4a4fd92ce68d03f21169f9db104b3c60515a7af`.
The parent, `9260fbfeacad5986343fec179671a4e242bba8bf`, had an empty tree.
The uploaded tree has one document root, `main.tex`, and no second manuscript
nested below it. Its title page says “Phase 5 section-development skeleton”.
The registry marks 13 sections as drafted. There are 59 placeholder listings,
including all six in each of Chapters 11 and 12. Both chapter wrappers are
included. Selecting another main document in that tree cannot restore the
missing SAIM sources. The browser’s main-document setting is not exposed by Git.

The original upload lacked `project.tex`, `saim-book.sty`, the `shared/` tree, the
solution appendix and the bibliography. Compiling its exact files locally
with Tectonic stopped at Figure 1.3 on TikZ's unrecognized
`matrix of nodes` key. That is a separate issue in the older draft.

## Five Git blob fingerprints

The first column of values comes from the supplied C025 comparison.
The original local commit and the first upload matched on all 378 paths.
The recovered C027 hashes match both supplied C027 ZIPs and the local Git index.

| File | C025 | Original local and Overleaf | Recovered C027 |
| --- | --- | --- | --- |
| `main.tex` | `ccc56dcfeb03` | `39203bbd9e39` | `ca146102c467` |
| `project.tex` | `cb386ba3b759` | absent | `9ffe0691c6ca` |
| `chapters/ch11/chapter.tex` | `2d7940fea693` | `2d7940fea693` | `6db07bb18b84` |
| `chapters/ch12/chapter.tex` | `1164e4af9617` | `1164e4af9617` | `e2177f68ca8f` |
| `chapters/90-solutions.tex` | `32f488af2566` | absent | `342c1aad457b` |

The two preliminary chapter fingerprints also occurred in C025. They do
not identify the whole upload as C025. Its root document differs from both
reference editions.

## Recovered material

A recursive read-only search of Downloads covered 13,549 regular files and
2,075 directories, including renamed archives and extracted source trees.
The scan inspected 804 unique ZIP indexes, including nested archives, plus
13 other archive indexes. Four nested entries could not be opened as ZIPs.
It found earlier Phase 7 material, duplicate SAIM templates, two verified
C027 archives, the C027 PDF and the C028 review. No standalone C027 companion
ZIP was necessary. The cumulative archive supplies the programs, input data
and checkpoints. None of the Downloads originals was altered.

| Download | Verified SHA-256 |
| --- | --- |
| `moe_from_scratch_chatgpt_C027.zip` | `d7eb9a061b11733d9f972b0407c83cf7ef1513f26a33272c0e5916447e41dc55` |
| `MoE_Chapters_01_12_C027_SAIM_Overleaf.zip` | `597f95669e3f440f7f9ccaee98bd96511605dac2c7e8037329a1a9261bdd43ec` |
| `MoE_Chapters_01_12_C027_SAIM.pdf` | `e69ee57bad477fd563a7071c8e1f01cbd84656993ba5c2d35735ff0942ba11c5` |
| `C028_REVIEW.md` | `49074a0ec2feac9d3e3581b593f56f3b1c3a9879953ad3e2f947cf0a33ed638e` |

All 1,281 manuscript files in the cumulative archive match the Overleaf ZIP.
The latter adds two authoring documents that match the cumulative root.
The exact clean checkout has Git tree `6377ecfb8181b4af5ca8094d7f8c3201ef2c1ea4`.

The [restored edition](../../book/saim/latex_book_skeleton/main.tex) keeps
the layout required by its [companion](../../book/saim/README_COMPANION_CODE.md).
This preserves the earlier project, all 57 pending draft file edits and the
existing implementation separately. Those edits affect 44 TeX and 13 Markdown
files. None was assumed to be a later SAIM revision. The earlier local sync
commit `83977892038c8a8503e06b8867bea109fe69045f` did not change the
manuscript. The recovery leaves the uncommitted earlier draft edits separate.

## Build and comparison

The clean checkout was byte-checked against all 1,283 original Overleaf files
before and after compilation. TeX Live 2024 used pdfTeX 1.40.26, BibTeX 0.99d
and two more pdfLaTeX passes. The guide took two pdfLaTeX passes. The only
package warning concerned disabled shell execution. There were no unresolved
references, bad boxes or missing glyphs.

- The locally compiled book has 447 pages. All page renderings at 96 dpi,
  text, word positions, page labels, dimensions, 101 bookmarks and 1,316 link
  annotations match the downloaded reference. The PDF files differ at the
  binary level. The standalone reference and archived validation copy also
  agree visually and structurally.
- All 12 chapters and 72 sections occur in the reading edition. Each chapter
  has 15 exercises. All 180 question links and 180 return links target their
  corresponding labels. Chapters 11 and 12 are unconditional inputs, beginning
  on PDF pages 349 and 380 (printed pages 324 and 355). Their solutions begin
  on PDF pages 440 and 443.
- The publisher style matches the SAIM 1.2 template byte for byte. The cover
  names Omid Shams Solari and sAIm Labs. Candidate A uses unfilled geometry,
  ink `#171717`, grid `#B8B8B8` and accent `#A61E3C`. The edition contains
  226 schematics, 29 quantitative plots, 78 tables, 151 numbered equations
  and 13 bibliography entries. The 26-page guide contains 52 figures and
  matches its archived reference on every page.
- All 364 listing excerpts cover 4,347 lines of 72 reader programs. The 84
  mirrored Python files match their chapter originals. All 96 transcript
  inputs were read by the compiler. The source and transcript checks compare
  archived evidence and do not certify a fresh run of every experiment.

## C028 evidence

The [review](../../book/saim/C028_REVIEW.md) is preserved separately.
No C028 manuscript, PDF, companion archive or editorial diff was recovered.
The review describes a 448-page edition, a new introductory figure and table,
changes across all chapters, and revised solutions. Those changes cannot be
recovered verbatim from the notes. No manuscript text was rewritten.

The C027 checkpoint does reproduce two later findings on this Mac. Verification
used CPU PyTorch in `moefs` and the original Chapter 2 weights, with 643
validation windows and 10,288 target occurrences.

| Check | Local result |
| --- | --- |
| Chapter 4, dense / unit gate / retained probability / cap 4 | 0.301959 / 0.301959 / 0.309845 / 0.345692 nats per target |
| Chapter 4, cap 4 versus retained probability | 8,277 unchanged admitted positions. Of 2,011 rejected positions, 1,890 losses rose and 121 fell. |
| Chapter 6, quota 14 to 15 | Five requests restored for expert 1. Mean loss increased by 1.40997748 × 10⁻⁵ nats per target. |
| Chapter 6, largest increase | Window 489, position 14, target `b`, +0.177959 nats. All unaffected predictions had unchanged losses. |

## Published correction

The new local sync target `saim` maps only `book/saim/latex_book_skeleton/`
to the project root. The existing clean mirror was renamed locally to
`.overleaf/saim/`. Its origin and branch are unchanged. The root and nested
Git filters now allow template transcripts and rsync admits them before
excluding ordinary logs and generated output. With the original nested
filter, a normal Git add omitted exactly 96 files. All 96 are now tracked.
The only local difference from the verified Overleaf archive inside the
book source is this nested Git filter.

The approved upload added 904 files and updated 375. Three already matched.
It deleted no files. The local Git ignore file stayed out of the transfer.
After the push, the remote branch matched the local mirror and a second
comparison found zero differences. The verified Overleaf tree is
`15e5ab5fb93b843eebcae21bd5885c38eb44b574`. Use pdfLaTeX and `main.tex`
on Overleaf. The other entry points are the guide and the planning draft.

The local evidence directory is `build/forensics/c027/`. It contains the
source comparison, listing checks, PDF comparison, compiler logs and raw
Chapter 4 and 6 results. The Downloads inventory is one directory above it.
Compiled review copies are in `build/review/`.
