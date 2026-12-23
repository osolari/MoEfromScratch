# Repository changes and provenance

## Before and after

The first column counts tracked files at `9c3d24e`. The second counts files that would be present if all reviewed changes, including new files, were committed. Both exclude ignored local material and the Overleaf clone.

| Location | C027 checkout | C029 working tree | Disposition |
| --- | ---: | ---: | --- |
| Root files | 6 | 7 | README, setup, packaging, ignores, AGENTS, status and changelog |
| `book/overleaf-projects.tsv` | 1 | 1 | Same SAIM project and root |
| `book/saim/latex_book_skeleton/` | 1,283 | 1,281 | Two new wrappers, four dormant items removed |
| `book/saim/ch01…ch12/` | 193 | 193 | Canonical chapter software, tests and guides |
| `book/saim/tools/` | 45 | 48 | Three new standard-library verification programs |
| `book/saim/reference/` | 79 | 92 | Original records intact, 13 raw inputs recovered |
| `book/saim/section_data/` | 0 | 15 | One set of CSV registers |
| Other companion-root files | 7 | 7 | Reviews, guide, requirements, installer and ignores |
| `book/latex_book_skeleton/` | 409 | 0 | Earlier draft preserved in Git and a patch |
| Other old `book/` plans, prompts and briefs | 169 | 0 | Historical |
| Earlier `reference/`, `_archive/` and `.claude/skills/` | 682 | 0 | Historical |
| `src/` and `examples/` | 50 | 31 | Supplemental labs with empty placeholders removed |
| `tests/` | 24 | 16 | Lab tests, publication safeguards and cross-chapter checks |
| `scripts/` | 1 | 28 | Verification, experiment and publishing commands |
| Old `tools/` | 3 | 0 | Retired site generation and deployment |
| `docs/` | 3 | 4 | Current workflows and historical reconciliation |
| `history/` and `reports/` | 0 | 18 | Preservation and review evidence |
| **Total** | **2,955** | **1,741** | **1,214 fewer files** |

The active hierarchy is shown below. The exact file list and changes are in the [file inventory](../../build/review/C029_repository_files.tsv).

```text
MoEfromScratch/
  book/
    overleaf-projects.tsv
    saim/
      latex_book_skeleton/
        main.tex  schematics.tex  project.tex  people.tex  saim-book.sty
        chapters/  equations/  figures/  tables/  listings/  styles/
        shared/  authoring/
      ch01/ … ch12/
        01_main-chapter-code/  (reader steps, studies, exercises, tests)
      tools/  reference/  section_data/
      requirements.txt  requirements-review.txt  setup_env.sh
  scripts/  docs/guides/  reports/C029/  history/
  src/moe_from_scratch/  examples/  tests/
  README.md  AGENTS.md  BOOK_STATUS.md  CHANGELOG.md  setup_env.sh  pyproject.toml
```

## Cumulative distribution

[components.csv](components.csv) contains every manifest path, byte count and SHA-256, its baseline relationship, local mapping and final digest when applicable. All 3,432 unique records passed their byte and digest checks. The cumulative ZIP SHA-256 was `d7eb9a061b11733d9f972b0407c83cf7ef1513f26a33272c0e5916447e41dc55`. The archive served as evidence and as a source of missing support files. The accepted manuscript stayed in place.

The baseline comparison found 1,606 exact mapped records, 204 records with an identical blob elsewhere in Git, one divergent manuscript ignore file and 1,621 records without matching content. The ignore change admits required logs. The counts refer to archive rows, so duplicate mirrors count separately. The C029 disposition is 1,507 unchanged, 157 adapted, four retired and 1,764 historical. Historical entries include 915 prior validation outputs, 740 former plans and authoring mirrors, 61 packaged or visual-development items, 44 earlier notes and four obsolete scripts. Their hashes remain in the inventory. There is no active dependency on the original ZIP.

**Companion completeness.** A standalone companion ZIP was unavailable locally. The user independently verified its 501 files against the cumulative distribution. Mapping the 193 chapter files, 45 tools, 79 reference records, four entry files, 84 code mirrors and 96 transcripts to that distribution gives 501 exact matches at the accepted commit. This establishes that the companion was already present. The two archive READMEs were identical and map to one companion guide. The mapping counts the guide only once and excludes the repository ignore file. C029 leaves 475 of the 501 byte-identical and adapts 26, including chapter links, setup, portable tests and inference replay. All 72 reader programs, the 84 source mirrors, 96 transcripts, 79 reference files and 29 vector plots retain their accepted contents.

**Recovered infrastructure.** Reinstated 12 listing indexes, a compact section map, the checkpoint status ledger and the supplementary schematic register. Removed stale planning-only columns from the active section map. Twelve early raw console records use `.txt` to keep the log inclusion narrow. One routing trace supplies full-precision input. Of 35 cumulative scripts, 31 have local counterparts. Ten excerpt scripts now share one implementation for Chapters 1–12. The old C026 PDF proof, historical render restoration, Phase 7 audit and scaffold validator are historical. The new PDF tests and dependency checks supersede their release roles. The original renderer is checked by pinned digest without a template archive.

**Independent teaching code.** None of the 17 nonempty earlier package sources, 14 chapter test files or 13 lab examples matched a cumulative file by content. Chapter 1 offers alternate cost models and a contract/checklist exercise. Chapter 2 uses a separate repetitive corpus, batching, attention and model diagnostics. Chapter 3 supplies an independent expert bank. They remain importable under `moe_from_scratch` and have 206 tests. The checklist uses the active section register. The companion alone owns book measurements. There was no earlier developed Chapters 4–12 package to merge. The companion’s earlier Chapter 1 regression oracles remain because its tests call them. The original pre-publication work is retained by Git, the [two verified patches](../../history/README.md) and the ignored `history/local-only/` holding 180 preexisting untracked archive and site files.

## Pending edits

The [57-row ledger](pending-edits.csv) records the original and edited SHA-256 for every path and maps the change to a current source. Replaying both patches onto an isolated extraction recovered all 57 modified files and the three previously untracked helpers byte-for-byte.

| Class | Files | Decision |
| --- | ---: | --- |
| 1 · Technical | 2 | The Chapter 1 Markdown and TeX table distinguish stored weights from row-vector projections. Section 1.1 now names the PyTorch weights explicitly and keeps the SAIM convention for transposes. |
| 2 · Editorial | 28 | Seven equation layouts, eight figures, twelve tables and one glossary improved fitting or label clarity. Reviewed their SAIM counterparts under the approved typography and native diagrams. The old dimensions and macros remain in the patch. |
| 3 · Superseded | 19 | Draft excerpts and Markdown changes are covered by complete source-backed listings and the retained labs. |
| 4 · Scaffold-specific | 8 | Old lab contracts, configuration and signature excerpts plus two draft style changes. |
| 5 · Unresolved | 0 | No unclassified file or competing technical correction remains. |

## Git review

The branch is `main` at `9c3d24e45a014f5e439e24775cf236b4dc24da97`, identical to the local `origin/main` tracking reference. The index is unchanged. Relative to HEAD there are 127 modified paths, 1,298 deletions and 84 untracked files. Git’s tracked-only diff reports 1,425 files, 1,053 insertions and 175,735 deletions. The large deletion count includes the old draft, repeated planning packages and archived tooling. The [full status](../../build/review/C029_git_status.txt) and [before/after file inventory](../../build/review/C029_repository_files.tsv) include new files. No commit, reset, remote change or push was performed.

Suggested order after review, keeping functional dependencies together:

1. Preserve the historical patches, retire the old manuscript and scaffolding, and migrate the supplementary lab checklist with the section indexes.
2. Consolidate environment setup, chapter runner fixes, raw records, numerical checks and experiment reproduction.
3. Apply the C029 manuscript, authoring parameters, independent routed examples and cross-chapter tests together.
4. Introduce clean PDF verification, excerpt generation, dependency selection, publication guards and their tests.
5. Record the review evidence, status, changelog and contributor documentation. Leave generated PDFs, mirrors, installation caches and local-only archives out of Git.

After approval, review the complete diff with the new files included. Use separate explicit authorization for GitHub and Overleaf. The [publication file list](publication.tsv) is a proposed change to the C027 mirror.
