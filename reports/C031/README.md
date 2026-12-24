# C031 • Correctness review

**Ready for author review.** C031 corrects the numerical and experimental problems in the [master plan](../C030/C030_10_MASTER_IMPROVEMENT_PLAN.md). The published default results still reproduce. The changes affect what happens when a reader varies the settings, reaches numerical limits or supplies inconsistent data. They support no new claim about language quality.

[Read the 455-page book](../../build/review/MoE_Chapters_01_12_C031_SAIM_local.pdf) · [Compare 11 pairs of pages](../../build/review/C031_proof_comparison.pdf) · [Open the 26-page guide](../../build/review/MoE_Schematics_C031_local.pdf)

The [validation results](C031_VALIDATION_RESULTS.json) include the commands, run logs, versions, tolerances and review file hashes. The PDFs and [source patch](../../build/review/C031_source.patch) are local review artifacts. C029 remains the published baseline. Nothing was staged, committed or pushed.

## What changed in the experiments

The [original Chapter 11 probe](../C030/evidence/chapters/probe-11.json) set the auxiliary coefficient α to 0.2 and the feedback step γ to zero. Both engines still changed the offsets by 0.01, and PyTorch used 0.1 for the penalty. The default values concealed this problem. The scalar engine also allowed a validation result to change the model.

The scalar and PyTorch paths now use the configured rates for the objective and update. Both require a current, unused training result. The verifier rejects duplicate seed rows, inconsistent quota records and incorrect effective settings. The [scalar manifest](checks/default_scalar_manifest.json) and [PyTorch manifest](checks/default_torch_manifest.json) distinguish the original C026 study protocol from the actual repository base, the 75 source file hashes and the two split file hashes. The recorded Git base is C029 because this review has no new commit. The file hashes identify the local code that ran.

### Control results

The two engines used the original split, seed 17, 48 updates and five validation passes per setting. Expert IDs, counts, admissions and feedback agreed at each step. The zero-feedback runs retained zero offsets. The largest absolute differences in loss and gradient were below the required 10⁻¹⁰. The [control records](checks/controls.json) include the trajectories.

| α | γ | Maximum loss difference | Maximum gradient difference | Check |
|---:|---:|---:|---:|---|
| 0 | 0 | 8.88 × 10⁻¹⁶ | 2.80 × 10⁻¹⁵ | Shared endpoint |
| 0.1 | 0 | 8.88 × 10⁻¹⁶ | 3.55 × 10⁻¹⁵ | Aux endpoint |
| 0 | 0.01 | 1.33 × 10⁻¹⁵ | 3.89 × 10⁻¹⁵ | Bias endpoint |
| 0.1 | 0.01 | 8.88 × 10⁻¹⁶ | 4.27 × 10⁻¹⁵ | Both controls active |
| 0.2 | 0 | 8.88 × 10⁻¹⁶ | 1.83 × 10⁻¹⁵ | Original failure case |
| 0.2 | 0.02 | 8.88 × 10⁻¹⁶ | 1.61 × 10⁻¹⁵ | Both rates changed |

The full seven-arm, five-seed comparison reproduced all 35 published runs. Maximum differences were 8.882 × 10⁻¹⁶ for scalar against reference, 4.663 × 10⁻¹⁵ for PyTorch against reference and 5.551 × 10⁻¹⁵ between engines. I also repeated the matrix at α = 0.2 and γ = 0. In each engine all 265 Bias rows matched Shared, as did all five final states. The measured auxiliary multiplier ranged from 0.1999999999999998 to 0.2000000000000002. These extra cases test the settings. The published study and historical output files remain intact.

## Before and after

The [direct checks](checks/counterexamples.py) ran in fresh processes against an unpacked C029 archive and the working tree. See the [measured outputs](checks/counterexamples.json).

| Case | C029 | C031 |
|---|---|---|
| Chapter 1, alternate expert lower by 10⁻⁹ | Both checkers accepted it | Both reject it and still allow a true tie |
| Chapter 8, four identical logits at −88 in float32 or −709 in float64 | Selected derivatives were NaN and −∞ | +2.5 and −2.5, with IDs 2 and 3 and equal weights preserved |
| Chapter 8, logits −88, −89 and −90 in float32 | Weights 1 and 0 | Approximately 0.731059 and 0.268941, same IDs |
| Chapter 10, live quota 1 with configuration 4 | Restored as 4 | Save rejects the mismatch. Reload verifies each recorded quota |
| Chapter 10, temperature 10⁻³¹⁰ | Invalid probabilities | Same text as greedy decoding for this fixture |
| Chapter 12, one-use iterator containing 0 and 1 | Every expert assigned to the second device | Same ownership as the list input |

Ranking uses the original rounded sigmoid scores plus selection bias. Mixing uses only the selected, unbiased affinities. For very small affinities, the gate calculation uses the selected logits in log space. Completely rounded-away mass still raises where a positive mass is required. Saturated ties retain the lower-ID rule. Derivative comparisons stay inside a fixed selection region. Chapter 7 promotes half precision before sensitive operations. Chapter 10 centers before dividing at low temperature and scales first above one. An extra regression test covers opposite-sign logits of magnitude 10³⁰⁸ at temperature 10³⁰⁸.

The remaining repairs cover mode restoration, complete permutations, Chapter 5 output comparisons, pack and unpack dimensions, restart decisions, single-use inputs and solution checks when assertions are disabled. The introduction now allows a discarded zero contribution. Chapter 2 gives the correct launch directory on page 59. Figure 10.14 on page 317 compares each window with its own isolated result in both orders. Exercise 1.14 checks the trace and prints the gate.

The [supplementary labs](checks/labs.json) use a separate model. Their dense example now distinguishes 7,040 stored parameters from 6,640 touched for one token. The timer excludes batch preparation and warmup. The expert bank contains 8,192 weights. All 13 examples ran successfully.

## Validation and proof

| Check | Result |
|---|---|
| Repository, chapter and tool suites | 278 + 883 + 156 passed. Pytest reported five SWIG binding deprecation warnings |
| Numerical programs and [mutation tests](checks/mutations.json) | 20 programs passed and 170 corruptions were rejected |
| [Listing and transcript audit](checks/listings.json) | 364 listings reconstruct all 4,457 lines in 72 reader programs. All 96 producers matched the C031 transcripts byte for byte |
| [Experimental replay](checks/experiments.json) | 65 deterministic files agreed within 8.89 × 10⁻¹⁶. Inference checked 480 decisions and 13,920 logits |
| Plot regeneration | All 29 plots from published records matched at 144 dpi |
| [Two clean builds](checks/proof.json) | Same rendered pages, text positions, links, bookmarks and destinations. No final TeX or bibliography warnings |
| Reading edition | 12 chapters, 72 sections, 180 exercises and 180 linked solutions, 13 references |
| Schematic guide | 26 pages and 52 figures. The C029 comparison found changes only to the edition digits in each footer |

**Fresh measurements.** Training the Chapter 2 baseline again with the current CPU library changed nine rendered pixels in its loss curve. The maximum negative log-likelihood difference was 7.12 × 10⁻⁸ and all five samples agreed. The Chapter 12 timing graph also varied with the host run. Both fresh measurements remain separate from the published records. The other 27 fresh plots matched.

**Page review.** The [chapter page map](proof_changes.csv) explains the move from 452 to 455 pages. Chapters 2, 9 and 10 each gained one page. The [listing map](listing_changes.csv) locates the 36 listings with changed code and 38 with shifted line numbers. The affected pages were inspected for fit, legibility and caption placement. A long Chapter 2 command in the first proofs now fits on a dedicated line. The final temperature change affected only PDF page 339.

**Production items for C034.** The full book contains all 96 transcripts. Seven require straight and curly quotes to be treated alike for PDF text matching. The first chapter's exercise transcript still begins on printed page 395 just before the Chapter 2 answers. Separate excerpt ownership, quote typography and index spacing remain in the planned production pass.

## Source and publication boundary

The [file inventory](changes.csv) gives the reason, before and after hashes and offline publication status for each path. The single source patch covers 242 modifications and seven new files, excluding reports and build products. Applying it to an isolated archive of GitHub base `188f512cbe82d44ce37878a6a14f0907520f2a29` reproduced all 249 files. All [1,256 inputs](checks/inputs.json) matched the reconstructed source and both clean snapshots.

The [offline preview](checks/offline_preview.txt) compared the local Overleaf mirror at `38d34ff52e2eef26795eaaa574f25fab6cac3d45` with the dependency set. It found 119 modifications, zero additions and zero deletions. Only `shared/outputs/ch01/exercise_solutions.log` changed among the transcripts. The preview used a disposable copy. No live remote check or publication was performed. Author review of the corrections and study identity comes before any commit, push or subsequent milestone.
