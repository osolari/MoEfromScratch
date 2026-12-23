# Chapter 4 · Data for the load and overflow figures

Both files come from deterministic Python standard-library calculations. See the [chapter guide](../../ch04/README.md) for the generation and plotting commands. Neither file contains measurements of the trained decoder.

## Four fixed routing patterns

`ch04/01_main-chapter-code/check_math.py --csv` produces `loads.csv`. Each case has six token rows, four experts and two slots per expert. The requested expert gets logit 2 and all others receive 0. The `worked` case reuses the example’s winning IDs with these new logits. Its gate values differ from those of the two-feature projection.

| Column | Meaning |
|---|---|
| `case` | One of `balanced`, `worked`, `skewed` and `collapsed`. |
| `expert` | Zero-based expert ID, including experts with no requests. |
| `attempted` | Number of rows for which this expert wins. |
| `accepted` | Smaller of demand and the two available slots. |
| `dropped` | Demand minus admissions. |
| `mean_probability` | Mean of this expert’s softmax probability across all six rows, including rows won by other experts. |

The four cases drop 0, 1, 2 and 4 rows respectively. In `tools/plot_ch04.py` the bar height gives demand and the hatched segment gives rejected requests. The diamond gives six times the mean probability. This is the expected number of requests if each token sampled an expert from its probability vector. The implemented router always chooses the largest logit.

## Uniform assignments

`ch04/01_main-chapter-code/occupancy.py --csv` produces `occupancy.csv`. Each of six winning IDs is an independent uniform draw from four experts. Each ordered list therefore has probability 1/4,096. Taking the maximum of four tied logits instead would always choose expert 0 under the chapter’s tie rule.

| Column | Meaning |
|---|---|
| `capacity` | Equal slots per expert, from 1 through 6. |
| `drops` | Number of rejected requests in a group of six. |
| `sequences` | Number of ordered assignment lists with exactly that many drops at this capacity. |

For each capacity, the counts sum to 4,096. At capacity two, 2,656 lists have at least one rejection, so 64.84% of groups are affected. The expected number of dropped rows per group is 0.84765625, or 14.13% of rows. The enumeration checks its mean against the binomial marginal of each expert’s demand. `tools/plot_occupancy.py` reads the table to plot the distribution at two slots and the probability of any rejection at each capacity.
