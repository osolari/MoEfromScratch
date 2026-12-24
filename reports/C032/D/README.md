# Study D · When did skipping calls save time?

**Grouping saved about 1.2% in the predeclared comparison.** With the Shared checkpoint, four sequences and a quota of six, routing admitted 79 of 96 requests. Grouping those 79 rows reduced issued projection work by 8.7% relative to padding. The median paired inference time ratio was 0.9882. Two of the three within-launch 10th–90th percentile ranges crossed one.

[See the three plots](timing.pdf) · [Read the protocol frozen before timing](protocol.md) · [Inspect the numerical checks](checks.json) · [Open the summary](summary.json)

## Inference at Shared, B = 4, quota = 6

Within each timed block, divide grouped time by padded time. The primary result takes the median within each launch, then the median of those three values. A value below one favors grouping. The middle 80% of observed ratios describes repeat-call variation on this CPU.

| Order seed | 10th percentile | Median ratio | 90th percentile | Grouped faster |
|---|---:|---:|---:|---:|
| 304 | 0.9594 | 0.9882 | 1.0292 | 31 / 51 |
| 305 | 0.9709 | 0.9836 | 0.9996 | 46 / 51 |
| 306 | 0.9733 | 0.9886 | 1.0130 | 39 / 51 |

The table below reports raw time medians across the three launch medians. Dividing two entries gives a different statistic from pairing the times first. MACs count forward projections only, including the router and shared path. Dense uses its own checkpoint and normalized inputs, so it supplies a separate timing reference.

| Method | Routed rows computed | Useful MACs | Issued MACs | Cold weights, bytes | Packed activations, bytes | Inference, µs | Forward + backward, µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Padded | 96 | 137,472 | 150,528 | 37,376 | 24,576 | 206.292 | 533.791 |
| Grouped | 79 | 137,472 | 137,472 | 37,376 | 20,224 | 203.917 | 493.167 |
| All then mask | 192 | 137,472 | 224,256 | 37,376 | 24,576 | 180.000 | 429.166 |
| Dense | — | 147,456 | 147,456 | 24,576 | 0 | 19.541 | 77.917 |

All then mask evaluated the most routed rows and took the least time among the three sparse implementations in this cell. The implementation ran each expert on the full input and gathered the admitted results. The packed byte count covers explicit routed input and output payloads. All then mask reused its input, so only its output stack contributes. These counts omit intermediates, temporary allocations and backward buffers. They cannot establish memory traffic.

## Scope and counterexamples

Each batch size contributes 12 sparse conditions from four shapes and three quotas. By the same paired statistic, grouping beat padding during inference in **2 of 12** conditions at B = 1, **10 of 12** at B = 4 and **12 of 12** at B = 16. With backward included, those counts were 3, 12 and 12. At Thin, B = 1, quota 3, grouping increased forward and backward time by 14.1%.

All then mask beat padding in 35 of 36 inference conditions. The exception was Two, B = 1, quota 3, where its paired time ratio was 1.0131. With backward included it beat padding in 36 of 36. No sparse method had a lower median time than Dense for its batch size and mode. These conditional comparisons describe the last feedforward call in eager PyTorch. They cannot identify which operation caused a difference, predict whole-model training speed or support accelerator and network claims.

## Verification and records

The original [Chapter 11 states](../../../book/saim/reference/ch11/README.md) carry the C026 study protocol and were preserved through C031. The [manifest](manifest.json) records their hashes, the executable source hashes, Git base, ordered row IDs and environment. Tests checked 48 training and 16 disjoint validation documents, all 39 cells and 111 implementations across those cells. Ordered IDs matched the archived scalar traces. Admission masks matched chronological counters and the quota-six traces. All gates agreed within 2.23 × 10⁻¹⁶. Maximum absolute errors were 2.78 × 10⁻¹⁶ for both values and input gradients, 6.22 × 10⁻¹⁵ for parameter gradients. The only absent derivatives were nine matrices across three grouped calls to One at B = 1, where the fourth expert had no admitted input.

A separate equivalence process passed before the two-warmup, three-block pilot. All four subsequent processes repeated the full numerical checks before timing, including the seed-307 audit draw of Shared, B = 1, quota 12. The three main processes ran consecutively after the cue experiment finished. Each used one CPU thread, 10 warmups and 51 timed blocks per cell and mode. Their measured stage durations were 5.87, 5.88 and 5.89 seconds, including checks and excluding interpreter startup. Peak process RSS was 275,480,576 bytes. No runs failed. The report rejected six injected errors covering missing, extra and duplicate observations, zero duration, a wrong denominator and excessive gradient error.

- [Times](times.csv) contains the within-launch 10th, 50th and 90th percentiles for all 666 series. [Ratios](paired.csv) contains all 432 comparisons with padding. [Costs](costs.csv) gives counts per call. A quota of zero denotes Dense only.
- [Pilot](pilot.csv.gz) contains 1,110 calls. [Launch 304](304.csv.gz), [305](305.csv.gz) and [306](306.csv.gz) together contain 33,966 timed calls and 6,660 warmups. Negative block numbers mark warmups. Order starts at zero. Process records with matching filenames and the JSON extension include PID, UTC start, hashes, memory and runtime.
- [Benchmark](../../../book/saim/ch11/01_main-chapter-code/c032_bench.py) and [report generator](../../../book/saim/ch11/01_main-chapter-code/c032_bench_report.py) run in the moefs environment. The original output was build/c032/D. To repeat in fresh directories, run from the repository root.

~~~bash
export PYTHONDONTWRITEBYTECODE=1
code=book/saim/ch11/01_main-chapter-code
trial=build/c032/D-replay
for stage in check pilot 304 305 306
do
    python -B "$code/c032_bench.py" "$trial" "$stage" || exit 1
done
MPLCONFIGDIR="$trial/mpl" python -B "$code/c032_bench_report.py" "$trial" "$trial/tables"
~~~

To regenerate the tables and plots using the saved measurements alone, pass reports/C032/D as the first argument to the report generator and choose a fresh output directory. Repeated timing samples can differ.
