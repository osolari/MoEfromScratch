"""Recompute Table 8.6 and the target and window effects behind Figure 8.20."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "book/saim"


def audit():
    with (ROOT / "reference/ch08/decoder.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(int(r["window"]), int(r["position"])) for r in rows] == [
        divmod(n, 16) for n in range(128)
    ]
    cases = ("baseline", "equal", "both", "shared", "routed", "neither", "swapped")
    means = {k: mean(float(r[k]) for r in rows) for k in cases}
    tables = ROOT / "latex_book_skeleton/tables/ch08"
    table = (tables / "tab-chapter-summary-and-handoff.tex").read_text()
    for k, value in means.items():
        line, = [line for line in table.splitlines() if line.startswith(k.title()+" &")]
        assert f"{value:.7f}" in line, k

    delta = [float(r["both"]) - float(r["swapped"]) for r in rows]
    j = max(range(len(rows)), key=lambda i: abs(delta[i]))
    window, position = divmod(j, 16)
    assert (window, position) == (6, 12)
    starts = range(0, len(rows), 16)
    per_window = [mean(delta[i:i+16]) for i in starts]
    omit_window = [mean(delta[:i] + delta[i+16:]) for i in starts]
    omit_one = [mean(delta[:i] + delta[i+1:]) for i in range(len(delta))]
    assert [i for i, d in enumerate(omit_window) if d < 0] == [6]
    assert min(omit_one) > 0
    worse = sum(float(r["swapped"]) > float(r["baseline"]) for r in rows)
    better = sum(float(r["swapped"]) < float(r["baseline"]) for r in rows)
    assert (worse, better) == (82, 46)
    assert all(sum(int(r[k]) <= 1 for k in ("first", "second")) == 1 for r in rows)
    counts = Counter(int(r[k]) for r in rows for k in ("first", "second"))
    assert sorted(counts.items()) == [(0, 41), (1, 87), (2, 77), (3, 51)]
    return dict(
        per_case_mean_nll=means, both_minus_swapped=mean(delta),
        window_means=per_window, omitted_window_means=omit_window,
        largest_absolute_change=dict(
            window=window, position=position, original=float(rows[j]["both"]),
            swapped=float(rows[j]["swapped"]),
            fraction_of_total_signed_difference=delta[j] / sum(delta),
            gap_if_this_target_omitted=omit_one[j],
        ),
        worsened_vs_dense=worse, improved_vs_dense=better,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
