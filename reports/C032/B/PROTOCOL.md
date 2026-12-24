# Study B · Retrieving a distant cue

Declared before training on 24 December 2026 UTC, following [report 06](../../C030/C030_06_EXPERIMENTAL_REVIEW_AND_PLAN.md) and the [master plan](../../C030/C030_10_MASTER_IMPROVEMENT_PLAN.md).

## Primary comparison

Use the last checkpoint after 512 updates. Compare the fraction of correct test predictions across all 29 symbols for Shared minus Shared with its cue masked, pairing within each of the five seeds. Report the paired values, mean, sample standard deviation and a percentile interval from 10,000 resamples of five paired seeds with replacement using Python Random(305), at 2.5% and 97.5% with linear interpolation. This describes variability over initializations on a single fixed split and schedule. Apply the same summaries descriptively to the other paired contrasts. Do not tune on test or select checkpoints.

## Task and split

Draw eleven independent uniform characters with Python Random(302).choice from efghijkl, rejecting repeated strings until 640 distinct fillers have been accepted. Take the first 512 for training, next 64 for validation, last 64 for test. In each split, expand each filler into four rows in a, b, c, d order. The input is the cue followed by eleven filler characters. Only the output at position 11 predicts a target, the original cue at position 12. Mask by substituting m for the cue in the input only, in every split of the masked Shared arm. On a second evaluation of test, rotate the raw cue a → b → c → d → a before applying the arm's mask. Keep targets fixed. Check each input, target, order and split. Refuse overlap at filler level, label leakage, missing or repeated cells, nonfinite values and masked predictions that distinguish identical contexts.

## Training

Use CPU PyTorch float64, one thread, Chapter 11 named initialization, seeds 17, 29, 43, 61, 83. Fit Dense, Shared, Bias and masked Shared per seed. Keep context 12, vocabulary 29, width 16, two heads, two layers and dense hidden width 64. Routed models replace the second feedforward layer with four width-16 experts, top two, one width-32 shared path and a quota of six per expert per sequence. No auxiliary loss or dropout. In Bias alone, adjust offsets by 0.01 after each training batch from pre-admission request counts, never during evaluation. Use AdamW with learning rate 0.003, betas 0.9 and 0.999, epsilon 1e-8 and weight decay 0.01 on all trainable parameters. Each epoch starts in original row order, shuffled with Random(400 + epoch) for epoch 0 through 7. Train on 32 rows per batch with mean final-position cross-entropy over the 29 symbols. The 20 fits consume 3,932,160 input positions, plus evaluations and a separate replay.

## Checks and secondary outcomes

Record validation accuracy at step 0, every 8 steps through 128 and every 32 thereafter. For both test conditions record mean negative log likelihood in nats over the full vocabulary, accuracy over all 29 symbols and restricted to the four cues, and dropped requests at t = 11 out of 512 per routed cell. Report changes as rotated minus original. Also measure agreement with the rotated cue. Masked four-way accuracy must be 25%, full accuracy at most 25%, and loss at least log(4) up to numerical tolerance. The uniform four-cue baseline has loss log(4) and accuracy 25%. Copying the first symbol exactly has zero loss and 100% accuracy when the cue is visible and unrotated. A saturated result is an integration check only. No inference to natural language follows.

Check actual IDs, chronological admissions, optimizer settings, first-step arithmetic, update counts, initialization pairing and frozen evaluation state. Refit one complete cell in a fresh process selected by Random(307).choice on the seed-major grid above. Require identical training trace, decoded model and optimizer state, validation curve and paired test records.
