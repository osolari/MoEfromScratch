# MoE Models from Scratch

## Production standard for C027

Use this guide with the cumulative source archive. The C013 Chapter 1 prototype establishes the teaching approach. C016 is the baseline for the opening chapters. C017 added Chapter 3. C018 is the approved basis for Chapter 3. C019 is approved for Chapter 4. C022 introduced Chapter 7. C023 introduced Chapter 8. C024 refined Chapter 8 and introduced Chapter 9. C025 refined Chapter 9 and added Chapter 10. C026 refined Chapter 10 and added Chapter 11. C027 revises Chapter 11 and completes Chapter 12 for review. The status ledger distinguishes approval of an earlier checkpoint from review of its revision. The author decides when to move to a new chapter. ChatGPT writes, runs and reviews the manuscript and implementation in the same project.

This guide governs the active project. Previous reports, extracted reference material, visual experiments and validation snapshots document earlier decisions. Where an old example conflicts with this guide, use the current LaTeX styles, reader files and registries. Paths below start at the checkpoint root. The project directory is `final_audited_artifacts/` and its manuscript directory is `latex_book_skeleton/`.

### 1. Keep the chapters connected

The 12 chapters contain six numbered sections each. Use each brief as a work unit, then deliver the complete chapter for review. The default PDF contains the Preface, Introduction, visual index, developed chapters, Appendix A with solutions and the bibliography. The separate planning entrypoint retains undeveloped placeholders. Preserve stable section numbers, labels and paths when improving display titles.

| Chapter | What the reader builds or verifies | What carries forward |
|---|---|---|
| 1 | Dense projections, an expert bank, supplied scores and a hand-checked mixture | A numerical reference for IDs, gates and outputs |
| 2 | A small causal decoder that can train and sample on a CPU | The FFN interface, data split, evaluation rule and dense checkpoint |
| 3 | A trainable router and a loop over selected experts | A readable reference for sparse execution |
| 4 | Top-1 dispatch with explicit capacity behavior | A baseline for assignment, overflow and load counts |
| 5 | Top-2 routing with normalized selected weights | A reference for two paths per token |
| 6 | Grouped dispatch and reconstruction of token order | Equivalence tests under matched acceptance rules |
| 7 | Router objectives and diagnostics | Load and stability measurements |
| 8 | Always-on shared experts and narrower routed experts | Separate routed and shared sums |
| 9 | Load-dependent selection bias | An alternative to auxiliary balancing |
| 10 | The integrated causal language model | Versioned configuration, training and sampling entrypoints |
| 11 | Controlled comparisons | Raw records, uncertainty and limits of the results |
| 12 | Inference and scaling | Measured costs and explicitly identified estimates |

At the start of a chapter, identify the last working program, the operation about to change and one observation that would expose an error. Give a short chapter promise and two or three measurable objectives. Close with the result the next chapter can reuse and the question it still leaves open. Keep authoring instructions and review status outside the main text.

For a technical section, start with a concrete question. Draw the relevant mechanism. Define the dimensions before an equation, then work one small example. Connect the equation to the lines of code that implement it. Show how to run the file, the actual output and what to inspect. End with a check, a practice problem or the dependency that motivates the next step. Adjust this sequence if a diagram or a calculation makes the question clearer first.

Use direct English and active verbs. Reserve “we” for shared derivations and use the imperative for actions a reader can perform. Prefer a statement of the operation and its consequence over claims of simplicity or importance. Replace editorial headings such as “handoff” with the operation readers can now verify. Cite original work at the point of attribution. Use the Introduction for common background and each chapter for just the details needed to implement its next step.

### 2. Distinguish the numerical examples

| Example | Fixed settings | Intended use |
|---|---|---|
| Chapter 1 dense | B=1, T=4, D=8, H=32, ReLU, two bias-free matrices | 512 weights, 512 projection MACs per token, 2,048 per batch |
| Chapter 1 bank | E=4 then 16, K=2, same first four experts and assignments | Bank storage changes from 2,048 to 8,192. Selected expert projections stay at 4,096 MACs per batch. Extra negative scores are ranking-only. |
| Chapter 1 weighted | B=1, T=4, D=H=2, E=4, K=2, float64 | First row [2,1], IDs [0,2], gates [9/17,8/17], branch [66/17,26/17], residual [100/17,43/17] |
| Chapter 2 dense | V=29, C=16, D=32, h=4, H=64, L=2. Pre-LayerNorm, learned positions, causal MHA, SwiGLU, untied head | 23,168 parameters. At T=16, 21,408 linear and 23,456 total matrix MACs per token. Includes full score and value products. |
| Chapter 3 worked branch | B=T=D=H=2, E=4, K=2, no bias, capacity or shared path | Trainable sigmoid projection, stable decreasing score order with smaller ID first, no dropped assignments. |
| Chapter 3 decoder test | Replace only the last FFN of the Chapter 2 checkpoint with four independent, identical width-64 experts. Use prompt "ada " including its space. | 41,728 model parameters. Compare all 116 logits in CPU float64 before any optimizer update with absolute tolerance 1e-10. |
| Chapter 4 six-row example | B=1, T=6, D=H=2, E=4, K=1. Use the Chapter 3 projection on four old rows and two new ones. | Retain the winning softmax probability. Cap at two, skip one request and retain all targets. |
| Chapter 4 decoder | Replace just the last FFN. The router reads the first two features and their negatives. | Score all 10,288 labels on 643 windows. Reset across windows. Compare dense, unit, retained and capped outputs. |
| Chapter 5 score table | B=1, T=4, D=H=2, E=4. Compare K=1 and K=2 at c=1 and c=2. | Chapter 3 inputs in one window, supplied scores followed by a trainable projection. Reject an overflowing request without rescaling its partner. |
| Chapter 5 copied bank | Four independent copies of the last FFN, two selections per row, same four directions as in Chapter 4. | Compare full, eight and four places per expert per window on all 10,288 targets. Full acceptance recovers all 298,352 logits. |
| Chapter 6 dispatch | Two length-three windows, width four, four width-four experts, two routes. Capacity one or two per window and expert. | Preserve the original slot through sorting. Compare mask, features and derivatives with the per-window token loop. |
| Chapter 6 frozen audit | The original Chapter 2 weights, one dense baseline and sixteen per-window quotas. | Compare packed and direct arithmetic on all logits at quotas 16, 8 and 4. Treat the separate PyTorch run as a distinct check. |
| Chapter 7 router training | Train 128 router weights in the saved decoder. Use the same eight windows from each pool, 20 repeated SGD updates, and three coefficient pairs. | Compare the request and admission counts with the task and auxiliary losses. Report both panels at all 21 states and isolate the decision change between states 10 and 11. |
| Chapter 8 expert structure | Keep 32 shared channels, four routed networks of width 16, two choices and the original 32-dimensional decoder features. | Check equal-gate reconstruction first. Compare two assignments of functions to the same expert IDs, conditional usage, window effects and all path ablations. |
| Chapter 9 feedback | Reuse the split decoder with eight slots per expert per window. Train only the final router on one fixed batch. | Preserve the selected raw gates. Compare task, auxiliary and bias runs. Record demand, entropy, rejections and restart behavior. |
| Chapter 10 dense control | Two dense blocks, D=128, h=4, C=64, H=512, V=29 | Count 541,184 stored parameters. Use the same pair of input windows as the small routed runs. |
| Chapter 10 Smoke | L=2, D=128, h=4, C=64, one dense block, E=4, K=2, M=1, routed/shared widths 128/256 | 640,000 stored parameters. Test the complete model on two windows of length eight. |
| Chapter 10 MiniDeepSeekMoE-16x2 | L=6, D=512, h=8, C=256, one dense block, E=16, K=2, M=2, widths 512/1,024 | Accounting only. Count 89,868,288 stored weights. One gated MoE branch has 15,736,832 stored projection weights and uses 4,726,784 projection MACs per token with both requests admitted. |
| Chapter 11 controlled study | L=2, D=16, h=2, C=12, one common dense block of width 64 | Seven final-block variants, five paired seeds and 2,304 training targets per run. The four routed experts have a per-window quota of six each. |
| Chapter 12 inference | Bias at step 48, seed 17. Same small decoder and quota as Chapter 11. | Keep the first nine input characters. Collect four outputs inside the context and six across two rebuilds. Compare batches of 1, 4 and 16. |

The small embedding and attention demonstrations in Sections 2.2 and 2.3 deliberately use their own dimensions. Name such changes before showing results. Distinguish a newly initialized instance from a module reloaded with existing weights. Never carry a random initialization across sections by implication.

### 3. Notation and numerical rules

| Symbol | Meaning and exceptions |
|---|---|
| B, T, N, C | Batch size, current sequence length, number of flattened positions BT and maximum context. State whether padding is present. |
| D, H, h, d_h, L | Model width, FFN hidden width, attention heads, width D/h of a head, number of decoder blocks. Use a script L for the loss. |
| E, K, M | Routed experts, number selected per token and always-on shared experts. An embedding table called E in Section 2.2 is local to that lookup. |
| S, I, V, G, U in Chapter 1 | Scores (N,E), IDs (N,K), gathered affinities (N,K), normalized gates (N,K) and stacked outputs (N,K,D). State local meaning before reusing a letter. |
| X, Y, G, V in Chapter 2 | Input and target IDs (B,T), vocabulary logits (B,T,V) and vocabulary size. In attention the triple Q,K,V denotes query, key and value tensors only. |
| R, U, Z, F, R' in Section 2.4 | Block input, state after attention, normalized FFN input, FFN output and block output. Each has shape (B,T,D). |

Chapter 1 uses one-based mathematical row and slot indices with zero-based expert IDs. Chapter 2 aligns positions with zero-based Python. State the transition and keep examples consistent within a calculation. In later code-facing derivations prefer zero-based indices. Use row vectors and PyTorch weight layout (output features, input features) except where a column gradient is explicitly introduced. State axis order for every reshape, gather, masking operation, normalization and sum.

The branch returns F. In a pre-normalized block use U = R + Attn(LN1(R)), Z = LN2(U), then R' = U + F(Z). Add the residual exactly once. For the final architecture, score experts with sigmoid affinities s. Select K distinct IDs by ranking s+b, with b a nontrainable load adjustment. Gather s at those IDs and divide by the positive finite selected sum. Add the ungated sum of all shared experts. The selected set can change with b. The coefficients for fixed IDs cannot depend directly on b. Update b outside backpropagation and specify how evaluation freezes it.

Document any earlier scoring variant, tie behavior, zero denominator, capacity, dropped assignments and post-drop normalization. A selected and renormalized top-1 gate equals one. Holding the selected ID fixed therefore removes the main loss derivative through that coefficient. Test nonzero router gradients with distinguishable expert outputs and a suitable loss. Mark all-expert masking as a mathematical reference. Only sparse calls avoid the other expert computations.

Keep stored weights, active weights per token, distinct weights touched by a batch and actual calls separate. Count one dot product of length d as d MACs, two FLOPs per MAC. State which operations are excluded. Report throughput only with elapsed time, device, dtype, context, batch and timing procedure. Identify the denominator and uncertainty for every empirical comparison.

### Environment and console output

Run `bash setup_env.sh` from the companion root and activate `moefs`. Use PyTorch for the tensor programs. The archived Chapter 11 study and Chapter 12 timings use the standard-library scalar reference. Identify the implementation when reporting a check. The plotting dependencies install into the same environment. When the runtime is unavailable, preserve the PyTorch implementation and identify any unexecuted checks. Never substitute a different training or inference backend for a reader run.

Format floating-point console values in scientific notation at the point of display. Use one decimal for simple gradient counts, two for small error magnitudes, three for ordinary features and gates, four for training progress and five or six for close checkpoint comparisons. Choose more digits when rounded values would hide the distinction being tested. Keep integer IDs, shapes and counts exact and leave tensor values, stored metrics, tolerances and JSON records unchanged. Pair gates and outputs with their corresponding expert IDs or token rows. When a figure illustrates a failure, hold the inputs fixed and label the first operation that differs.

### 4. The dense reference run

Use the recorded CPU run in the project's reference/ch02 directory. The alphabet starts with space, period and newline, then lowercase a through z. Generate 512 distinct documents and shuffle with seed 17. Split 400/112 before extracting all stride-one 17-character spans, with no crossing of document boundaries. Each gives 16 input IDs and 16 targets shifted by one.

Use seeds 21 for initialization, 22 for batch sampling and 23 for each demonstration continuation. Train for 200 AdamW updates with learning rate 0.003, weight decay 0.01 and batch size 16. The budget is 51,200 target occurrences, with replacement. Evaluate every 50 updates including update zero. At evaluation, sum natural-log losses across all targets and divide by the total target count, including the last partial batch. Exponentiate that mean for window perplexity.

The training split has 2,301 windows. The validation split has 643 windows and 10,288 scored target occurrences. Its final mean NLL is 0.301959 nats per target. There are 411 matching occurrences and 239 distinct shared strings. Pool membership does not establish which windows the optimizer drew. The experiment demonstrates a working pipeline on a shared grammar. Reserve claims about transfer or improved language modeling for separately controlled data and comparisons.

### Chapter 3 checks

Use the explicit router and row values in BOOK_PARAMETERS.json. The four small inputs stand in for normalized states. They do not come from the trained model. The main scripts use PyTorch. The console blocks in Chapter 3 are separately executed scalar calculations with their own commands. Preserve that distinction. Evaluate each gradient at a fixed selected set. A difference spanning the tied cutoff need not measure any derivative. The step-size plot uses the recorded 14-row CSV, separately from the decoder test. The identical-FFN control tests wiring. Verify gate alignment and nonzero derivatives with distinct expert outputs.

Use asymmetric entries to test square products and compare the gate sums for individual rows. Show both the discrete changes of assignment and a continuous change in output when membership stays fixed. Section 3.5 updates the small router alone by one unit gradient descent step on a single coordinate. This is separate from the saved decoder. Reproduce the row-2 jump and the isolated step via check_math.py. Seed the wider router immediately before conversion. The two-row gradient example uses invented signed contributions, distinct from the real cross-entropy test in test_decoder.py. Every Chapter 3 exercise has both a scalar check and a PyTorch test in tests/test_practice.py. Confirm the two kinds of evidence separately.

### Chapter 4 checks

Use the Chapter 4 values in BOOK_PARAMETERS.json. Select by logit with lowest ID on ties, then gather the full-softmax probability. Reuse the Chapter 3 example weights and extend the inputs with two scaled rows. Distinguish requests, row evaluations and module calls. Keep the first c requests in increasing token order. A rejection means zero FFN contribution, with residual and target retained. Hold c fixed in prefix tests and reset it for each evaluation window.

The four synthetic load panels use logits 2 and 0, distinct from the two-feature scores. The independent uniform-winner experiment in occupancy.py enumerates 4,096 assignments for each capacity, with a binomial check. Separate these arithmetic records from any PyTorch evaluation. The fixed decoder comparison holds the checkpoint, validation windows and 10,288 target occurrences fixed. No training or generalization claim follows from it. Chapter 5 must distinguish adding contributions to a row from overwriting the result, and state the gate denominator and treatment of overflow explicitly.

### Chapter 5 checks

Keep the selected ID and the gate paired. Rank by the unrounded available logits when using sigmoid affinities, then use log-sigmoid and a softmax over the selected slots only. Scores passed directly to the example must be nonnegative and have a positive selected sum. Control the tie rule, the order of admission and the choice of denominator separately. Both supplied-score controls normalize over their selected set, including the top-1 unit control.

For the fixed four rows, verify the swap test on distinguishable experts, all 24 arrival orders at each quota and the 97-point shift sweep. Keep request rejection, empty-token fraction and discarded mass distinct. Use the repeated-window control to catch a leaking capacity counter. An all-admitted identical-copy run can establish the decoder wiring, while unequal copies are needed to detect exchanged gates. Keep all 15 exercise checks and their PyTorch counterparts. Chapter 6 must preserve the small reference loop's outputs and gradients with the same masks and ordering before comparing dispatch strategies. Record execution status separately for every backend and never infer timing from operation counts.

### Chapter 6 checks

Use stable grouping by (window, expert). Rank by position inside that window. Filter rejected requests before gathering input rows and do not rescale the remaining gates. Count real and padded expert projections separately. Check all 46,656 pairs of windows with independent unordered expert pairs. For gradients, distinguish independent gate entries from normalized scores. Record disconnected parameters separately from zero derivatives if the comparison includes an optimizer step.

The standard-library checkpoint audit uses the exact saved weights, all 643 windows, 10,288 targets and double precision. Confirm the dense baseline, check two independent calculations at the three reported quotas and reproduce the saved CSVs. Only the live reader model can verify the PyTorch kernels and autograd. Preserve both modes of evidence.

### Chapter 7 checks

Use a quota of eight per window, with two selected requests per token. Compute the hard fractions across the whole panel before admission. The auxiliary proxy uses a full softmax. Preserve normalized selected sigmoid gates for dispatch. Freeze every tensor except the last router matrix. Run the three coefficient pairs from identical initial weights. Evaluate both batches at each state before taking the next step on the training batch.

Retain all 126 records and check the mean of squared log partitions, hard counts, changes in admitted paths and numerical gradients at the initial state. A standard-library check evaluates the loss through fixed scaled copies and explicitly differentiates the router. Keep its reports separate from live PyTorch runs. Use the mixed calculation with old IDs and mask at new logits to interpret the training jump. Report the restricted data overlap and do not generalize from the small diagnostic.

### Chapter 8 checks

Preserve separate gate and up rows and the corresponding down columns. Scale the routed down matrices by two. In the eight validation windows, the initial router selects one copy of each half. Check this condition explicitly. At the equilibrium of equal weights, compare the branch and vocabulary logits to the saved dense model, then evaluate the actual gates. Exchange the functions behind the same IDs, verify all 128 records and measure the effect of omitting each window. Compare usage with 999 fixed-seed shuffles of input labels within windows, retaining ordered pairs. Keep functional and routing diagnostics distinct.

Use the smoke and default sizes for branch interface and parameter checks. Chapter 10 fixes the integration model and vocabulary. Chapter 11 specifies a smaller model for the controlled study. The Chapter 9 bias update targets the registered adjustment vector. Gather and normalize the original selected affinities exactly as in Chapter 8.

### Chapter 9 checks

Count all pre-quota requests. Keep the bias fixed during all forward passes, including validation. Execute one sign update per training batch after the gradient step using the original training counts. Compare all 126 records. Include separate training and validation panels, an explicit derivative check and a restart at state 10. Use the validation windows for a controlled comparison only. Seven of the eight strings occur in the dense training pool.

For Table 9.7, pair the saved and reset losses at the final router matrix. Group the targets by whether the requested and admitted sets change. Divide every signed group sum by 128. Check against `python scripts/compare_reset_losses.py` from the cumulative root.

### Chapter 10 checks

Use the Chapter 2 alphabet of 29 characters, learned positions, affine pre-LayerNorm with epsilon 1e-5, final LayerNorm and an untied output head. Use bias-free causal attention and gated SiLU feedforward projections without dropout. The dense prefix uses hidden width 512 for the small models and 3,072 for the larger preset. Keep the tiny integration test separate from the Chapter 11 training study.

Use 32 places per expert per window in the two routed presets and four in the short integration run. Keep the earlier positions first. Normalize selected sigmoid affinities before applying the admission mask. A routed block owns its bias and reports its original request counts. Keep reports keyed by block index. For auxiliary balancing, average the penalties only over routed blocks. For feedback, update each buffer once after the weight step. Freeze all routing state for prediction.

Check all nine records from two complete SGD updates on two eight-position windows. Test strict reload, greedy continuation and a suffix perturbation in both windows. Compare the correct implementation with two faulty controls. Check the full model and individual tensor derivatives with `python scripts/check_decoder_gradients.py`. Separate stored parameters, active budgets with full embedding tables, distinct weights touched by one token, and padded work.

Reconstruct the admissions in Table 10.7 from the two eight-position windows. Capping pooled demand loses the local order and capacity constraints. Check the counts of tokens keeping two, one and zero routes before summing over windows.

### Chapter 11 checks

Match each pair by initialization seed and minibatch order. Hold out one complete sentence for each name–verb pair, using noun index (i + j) mod 4. Each split uses the Chapter 2 alphabet. Train on 48 sentences and evaluate the same 16 held-out sentences at steps 0, 12, 24, 36 and 48. Keep the 192 validation targets distinct from the 48 training targets per update. Use four passes of 12 batches, reshuffling from the original order with seeds 101 through 104. Use SGD at 0.05 without dropout or weight decay.

Keep the dense prefix. Change the final block according to the seven configurations in BOOK_PARAMETERS.json. Each routed expert admits up to six requests per window in position order. Keep the original gate weights on admitted routes. Use auxiliary weight 0.1 for Aux and a sign step of 0.01 for Bias. Keep all evaluation state fixed. For each of five seeds, subtract Shared from Bias at the same endpoint. Report language loss in nats per target separately from the training objective. Count rejected requests, tokens with no routed contribution and lost gate mass separately.

Check all 35 states, 1,855 records, 60 probe traces and 20 frozen quota evaluations. Inspect positions 8 and 9 before assigning a preference to an expert. Compare overlap against 13,824 within-verb alignments. Use the same final Bias weights for quotas 3, 6, 9 and 12. Keep the results specific to this corpus and budget. Trace plots to the study records and record the runtime coverage in the checkpoint review.

To check the two factors in Table 11.6, use `scripts/check_study_offsets.py` to evaluate the final Shared and Bias weights under both zero and saved Bias offsets. Pair by seed. Keep the original expert IDs within a seed and the same 192 validation targets. Compare the immediate effect of changing offsets with the change in weights at fixed offsets.

### Chapter 12 checks

Start with the final Bias state from Chapter 11, seed 17. Preserve the space at the end of `"ada sees "` and use the same nine-character prefix length for every validation row. Greedy decoding breaks ties by the lower ID. The last prompt input predicts the first output. Reuse the per-block keys and values as well as the per-sequence, per-expert occupancy. Keep the learned positions aligned. Whenever a new input would exceed twelve positions, rebuild the latest twelve with fresh positions and counters. Check the outputs against full-prefix recomputation across the five saved seeds.

Apply quotas before grouping admitted expert requests. Pair the returned row with the source sequence and its original gate. Count the 11,072 stored, 9,536 active and 8,912 distinct touched entries at full acceptance using the conventions of Chapter 10. Keep matrix MACs, memory estimates and runtime measurements separate. The two-byte example describes compact arrays. The scalar model uses ordinary Python floats. For communication, enumerate the six placements of two of the four experts on device A, with the remainder on B. Charge 32 bytes per direction per remote assignment under the stated payload model. Label these results as simulated.

Before timing, test an intentionally broken cache and the first crop. For each batch size of 1, 4 and 16, compare four and six greedy outputs with the same input order. Use two warm-ups and eleven timed pairs with alternating order. Preserve all repetitions and the machine description. Derive plot and table values from those records. Repeated benchmarks can differ while deterministic outputs must agree. Keep the work estimates specific to this model and label which features of the cited larger architectures are absent.

### 5. Typesetting and illustration specifications

| Item | Specification |
|---|---|
| Renderer | SAIM v1.2, pdfLaTeX and BibTeX, 11 pt book class, one-sided A4, openany |
| Geometry | 210 × 297 mm paper. Inner/outer margins 22/39 mm, top/bottom 23/25 mm. Text area 149 × 249 mm. Margin notes 29 mm with 5 mm separation. Header height 21 pt. |
| Type | Computer Modern Sans text, Computer Modern Typewriter code, Computer Modern and AMS mathematics. Body stretch 1.06, no paragraph indent, paragraph gap 0.56 em with template flexibility. |
| Headings | SAIM 25/30 pt chapter titles, native section hierarchy and objectives. Use a short optional title to keep forced line breaks out of navigation. Roman front matter, Arabic body, single page number and checkpoint in footer. |
| Brand | Preserve SAIM indigo #32127A, dark #1A0A40, body ink #17131F and secondary blue #2E5C8A. The diagram palette is separate. |
| Diagram ink | MoEInk #171717 for text and paths. Nodes and cells unfilled. Outlines 0.90 pt, 0.9 pt corner radius. |
| Diagram hierarchy | MoESecondary #595959 for notes and 0.55 pt residual paths. MoEHairline #B8B8B8 for 0.45 pt cell grids and separators. |
| Focal operation | MoEAccent #A61E3C for a 1.05 pt outline or 0.95 pt active path. Reinforce with a label, position, symbol or line pattern. |
| Connectors | Main arrows 0.70 pt. Control paths 0.65 pt, dashed. Latex tips 1.65 × 1.15 mm, end clearance 0.55 pt. Use named anchors and positive terminal segments. |
| Labels | Native small labels (10 pt) and footnotesize notes (9 pt). At final size aim for 9 pt or larger, avoid anything below 8 pt. Reflow first. The width cap is a safeguard. |
| Tables | Caption above, short index title, booktabs rules, no vertical lines. Numeric columns align right. Include units and denominators. Base row stretch 1.24 and column padding 5.2 pt. Explicitly label unmeasured and inapplicable fields. |
| Listings | Source line numbers, caption above, 10 pt monospace by default. Use 9 pt for long lines when essential. Keep contiguous logical blocks. Output follows the run command at 9 pt without line numbers. |

Use styles/visual-a.tex for mechanism diagrams and styles/moe-integration.tex for book-specific adaptations. Keep the renderer, shared brand files and author registry separate. Use a sequence of schematics where each serves a distinct purpose. Start with location in the model, then the tensor operation and one small example or error. Show true dimensions for a small matrix. Label omitted rows or columns explicitly. Route arrows around nodes. Attach them to the correct boundary and use a dot only for a real branch. Do not turn a control dependency into a feature path. Distinguish permutations from arithmetic.

Use native TikZ for mechanisms. Generate measured charts as vector PDFs with a script and saved data. Use separate markers and line patterns, small open markers, units on axes and the measured checkpoints. If curves nearly coincide, plot their difference with an explicit sign and zero line. The wrapper alone owns the graphic inclusion and caption. Give each diagram a short index title and a sentence explaining what to notice. Read it in grayscale at actual page width.

### 6. Files and checks

Every figure, table, displayed equation, code listing, output and setup block belongs in a separate .tex file. Use one input command per artifact. Figure and table wrappers use [H], a caption and a stable label after the caption. Place a FloatBarrier at each section end. Use the section path registry and supplemental schematic index. Keep primary IDs even when titles change. Keep line ranges in section_data/chXX_listing_index.csv. For each reader file, cover every source line exactly once and in order with lstinputlisting. Never edit the typesetting copy alone.

Place the canonical scripts under chXX/01_main-chapter-code. Later examples can import previous files. Keep independent checks outside the reader dependency chain. Show real console output after the command. Capture logs under shared/outputs/chXX and retain the evidence that produced them. Mark prior runs, new runs and unexecuted checks separately. Include a hand calculation, a failure case and a boundary condition. Give every exercise a link to its worked solution and a return link. Include executable checks for numeric tasks.

Use BOOK_PARAMETERS.json for explicit values and the standard-library check in scripts/check_book.py for structure, parameters, color definitions, source coverage, copies, logs and exercise links. Run the chapter runner for each available chapter. Rebuild the PDF and inspect page breaks, headers, all arrows, cells, code wrapping and links. Check for unresolved references, clipped material, substituted glyphs and accidental placeholders. Validate the clean archives, record the evidence and update BOOK_STATUS.md. Use HOWTOEDIT.md for commands and the review sequence. Do not move on until the author approves the current chapter-sized delivery.
