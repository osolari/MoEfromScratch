# Study B · Retrieving a distant cue

**All three visible-cue models learned to copy the first character across eleven fillers.** On the held-out test set, rotating the cue while keeping the target fixed changed every visible-cue model’s prediction to the new cue. Masked Shared stayed at 25%. The task saturated and serves as an integration check. It provides no basis for ranking architectures or predicting natural-language quality.

## Last checkpoint at update 512

Each arm scores 256 test targets for each of five initializations. NLL is mean negative log likelihood in nats over the 29 symbols. Four-way accuracy restricts the choice to a–d. Drops count rejected requests at the final input position, two per routed row. Dense has no router.

| Arm | NLL | Four-way | 29-way | Drops at t = 11 | Rotated NLL | Δ NLL | Rotated four-way / 29-way |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 0.002839 | 100% | 100% | — | 7.804742 | +7.801903 | 0% / 0% |
| Shared | 0.002821 | 100% | 100% | 2,247 / 2,560 | 7.780546 | +7.777725 | 0% / 0% |
| Bias | 0.002823 | 100% | 100% | 2,167 / 2,560 | 7.782935 | +7.780112 | 0% / 0% |
| Masked Shared | 1.397426 | 25% | 25% | 2,560 / 2,560 | 1.397426 | 0 | 25% / 25% |

The [declared primary comparison](PROTOCOL.md) was Shared minus masked Shared in 29-way test accuracy. Each of seeds 17, 29, 43, 61 and 83 gave **+75 percentage points**. The sample SD was zero. Both ends of the paired bootstrap interval were +75 points because all five differences were identical. This interval covers initialization variation conditional on one split and training order. The [validation curves](accuracy.pdf) first show perfect accuracy in all 15 visible-cue fits at update 32. All subsequent measurements remained perfect.

The masked inputs repeat four times with one target per cue. Any deterministic choice among those four labels therefore scores 25%. The uniform predictor achieves log(4) ≈ 1.386294 nats. Exact copying with a visible unrotated cue achieves zero. Rotation permutes test inputs within each filler, so aggregate drops stay identical even when individual rows change. Bias minus Shared averaged −3.125 percentage points in rejection, with a paired interval from −14.10 to +7.85 points. Two of five seeds showed more rejections under Bias. Complete rejection at the last position occurred on 1,045 of 1,280 Shared observations and 887 of 1,280 Bias observations. Earlier positions and other parts of the decoder were still active. This experiment does not isolate the mechanism that carried the cue.

## Evidence and checks

The [manifest](manifest.json) records the C031 base revision, source hashes, protocol hash, runtime settings and file digests. [Per-seed records](cells.jsonl) include 29 validation measurements per fit and both test conditions. [Contrasts](summary.json) retain all paired differences and resampling intervals. [Compressed records](raw.json.gz) contain the fillers, row orders, training losses, demand, drops, per-row test predictions, losses and final routes. Cue and label IDs 3 through 6 correspond to a through d. [Controls](controls.json) record split identities, label balance, denominators and replay hashes.

All 20 fits completed, with 3,932,160 training inputs and 327,680 scored targets. Peak process memory was 366 MB. No failed fits occurred. Checks covered disjoint fillers, matched initialization and batch order, actual input IDs, pre-admission feedback, chronological quotas, frozen evaluation state, AdamW settings and all 512 optimizer steps. The largest first-step arithmetic discrepancy was 1.12 × 10⁻¹⁶ or smaller. Reloading all 20 last checkpoints reproduced their final validation and test scores. A fresh process repeated Dense seed 83, selected by Random(307). Its checkpoint including optimizer, training trace, test rows and summary matched byte for byte. Regenerating the six analysis outputs also matched byte for byte.

## Reproduction

From the repository root in the moefs environment, use a fresh destination for each run. The original fits and replay are under `build/c032/B/{fit,replay}`. Checkpoints stay local.

```sh
export PYTHONDONTWRITEBYTECODE=1
code=book/saim/ch11/01_main-chapter-code
out=build/c032/B/reproduction
python "$code/c032_cue.py" "$out/fit"
python "$code/c032_cue.py" "$out/replay" --repeat
python "$code/c032_cue_report.py" "$out" "$out/evidence"
```

Compare the regenerated cells, summary, controls, raw records and plot with this folder. Timing, run dates, memory and the checked-out base revision in a new manifest can differ.
