# Chapter 8 · Reading the split decoder measurements

These CSV files come from the standard-library calculation in `ch08/01_main-chapter-code/experiments.py`. The [chapter guide](../../ch08/README.md) gives the commands for replaying the arithmetic, running PyTorch and generating the three figures. Keep the two implementations’ outputs in separate directories.

## What is held fixed?

The saved Chapter 2 decoder supplies all weights. Take windows 0, 11, 22, 33, 44, 55, 66 and 77 of the seed-17 validation split, in that order. Each window contains 17 character IDs. The first 16 are inputs and the last 16 are the targets one step ahead. Each of the 128 target occurrences receives equal weight. The panel is the one used in Chapter 7. Seven of its windows also occur in the larger dense training pool.

Use the initial router with logits `[z0, −z0, z1, −z1]` from the normalized input to the last feedforward network. This experiment uses no SGD updates. Rank sigmoid affinities, with ties broken by lower expert ID. The adjustment vector is zero. Normalize the two selected affinities per position. Each expert has 16 places per window, so all 256 requests fit.

Split the original 64 hidden channels by taking matching rows of the gate and up projections and columns of the down projection. The first 32 channels give the shared vector S. Channels 32–47 give A and 48–63 give B. Experts 0 and 1 each return 2A, while experts 2 and 3 each return 2B. They have independent parameter storage even when two functions initially agree.

Each observed pair contains exactly one ID in each half. Let g be the weight on the ID from the first half. Then the normal branch is S + 2gA + 2(1 − g)B. At g = 1/2 this equals the original dense output S + A + B. The two scaled functions must cover distinct pieces for this identity to hold. The midpoint of the ordinary and exchanged branch vectors also equals the dense vector. The final normalization, vocabulary projection and log loss are applied after adding the residual, so the midpoint identity for branch vectors need not hold for the two losses.

## Read `decoder.csv`

| Field | Meaning |
|---|---|
| `window` and `position` | Zero-based panel index from 0 to 7 and input position from 0 to 15. The original validation window index is 11 times the panel index. |
| `category` | Class of the input ID. Space is 0, a vowel in “aeiou” is 1 and every other character is 2. |
| `first`, `second`, `gate` | IDs in ranking order and weight on `first`. When `first` is 2 or 3, g is one minus the recorded value. |
| `baseline` | Dense per-target negative log likelihood in nats. The next six fields use the same target and units. |
| `equal` | Both routed gates are forced to one half. |
| `both` | Shared and routed outputs with the actual gates. |
| `shared`, `routed`, `neither` | Keep only the named output or remove both. The attention-updated residual always remains. |
| `swapped` | Exchange the A and B expert functions at fixed IDs, affinities and gates. |

At window 0, position 0, the pair is [1, 2]. The first gate and g are both about 0.58170. At position 2 the pair is [2, 1]. The first gate is about 0.54255, so g is about 0.45745. Replacing g everywhere by the first gate changes the experiment.

The comparator checks the category and both IDs exactly, and every floating field to absolute tolerance `1e-9`. It also checks reconstruction within `1e-10` on each row. The mean of `both` minus `swapped` is approximately +2.10607e−03 nats per target. Removing window 6 changes this gap to −6.04050e−04. The ordering depends on the panel. Use this comparison to check a mechanism on frozen weights. It cannot establish which arrangement would train better.

## Read `sweep.csv`

The 17 settings of t go from −1 to 1 by eighths. Replace g by 1/2 + t(g − 1/2), keep the other gate complementary and recompute the full prediction loss. Each `nll` is a mean over the same 128 targets. The values at −1, 0 and 1 reproduce `swapped`, `equal` and `both` respectively.

## Read `shuffle.csv`

Count both requests per position. The 27 spaces, 39 vowels and 62 remaining inputs yield 54, 78 and 124 requests respectively. Divide each row of counts by its request total to obtain conditional shares. For each category, compute half the sum of absolute differences from the four overall expert shares. Average these distances with weights 27/128, 39/128 and 62/128.

Row 0 gives the observed weighted total variation. Rows 1–999 use a single pseudorandom stream with seed 23. Each repetition shuffles the 16 category labels within each window while keeping the ordered expert pairs fixed. This preserves each window’s class counts and expert loads. The observed value is about 0.17102, compared with a shuffled median of about 0.04565. No shuffled value reaches the observed one. This statistic measures association with input categories. Even identical expert copies can have different conditional request frequencies. Overlapping windows further limit interpretation of the shuffle as an inferential test.
