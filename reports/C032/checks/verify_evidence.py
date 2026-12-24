"""Cross-check the saved C032 reports and sources without training or writing files."""
from collections import Counter
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1]
ROOT = REPORT.parents[1]
BOOK = ROOT / "book/saim"
LATEX = BOOK / "latex_book_skeleton"
CODE = BOOK / "ch11/01_main-chapter-code"
BASE = "4e8b4914854a04e77f895587822da2c32d46ab36"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(name):
    return json.loads((REPORT / (name + ".json")).read_text())


def rows(name):
    with (REPORT / (name + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify():
    checked = {}

    def check(path, expected):
        require(path.is_file() and digest(path) == expected, f"Digest mismatch for {path}")
        checked[str(path.relative_to(ROOT))] = expected

    def files(root, hashes):
        for name, expected in hashes.items():
            check(root / name, expected)

    early = read("early/data/manifest")
    a, b, c, d, gen = (read(case + "/manifest") for case in ("A", "B", "C", "D", "inference"))
    require({early["base"], a["source"]["git_head"], b["fit"]["env"]["revision"],
             d["identity"]["git_head"]} == {BASE}, "Mixed base revisions")
    files(ROOT, early["sources"])
    require(set(early["chapters"]) == {"ch02", "ch04", "ch07", "ch08", "ch09"}, "Early panel")
    for chapter, record in early["chapters"].items():
        require(record["all_cells_replayed"], chapter)
        files(REPORT / "early/data" / chapter, record["files"])

    files(BOOK, a["source"]["source_sha256"])
    files(BOOK / "reference/ch11", a["source"]["input_sha256"])
    check(CODE / "c032_folds.py", a["driver"])
    check(REPORT / "A/splits.json", a["splits_sha256"])
    check(REPORT / "A/observations.jsonl.gz", a["observations_sha256"])
    require(a["planned"] == a["completed"] == 240 and a["targets"] == 552960, "Fold coverage")
    require(len(rows("A/nouns")) == 3840 and len(rows("A/counts")) == 12, "Noun panel")
    for case in ("A", "C", "inference"):
        require(read(case + "/replay")["matched"], case + " replay")

    for key, size in (("fit", 20), ("replay", 1)):
        run = b[key]
        files(ROOT, run["env"]["sources"])
        check(REPORT / "B/PROTOCOL.md", run["env"]["protocol"])
        require(len(run["cells"]) == size and not run["failed"], key)
    check(CODE / "c032_cue_report.py", b["analysis"])
    files(REPORT / "B", b["artifacts"])
    controls = read("B/controls")
    require(controls["train_positions"] == 3932160 and controls["validated_last_states"] == 20
            and controls["repeat_identical"] and controls["checkpoint_file_identical"], "Cue controls")
    require(read("B/summary")["contrasts"]["shared_minus_masked"]["accuracy29"]["paired"]
            == [0.75] * 5, "Cue contrast")

    check(CODE / "c032_swaps.py", c["script"])
    check(REPORT / "A/manifest.json", c["source"])
    check(REPORT / "C/interventions.jsonl.gz", c["output"])
    independent = read("checks/independent_ac")
    files(ROOT, independent["sha256"])
    require(independent["passed"] and independent["A"]["states"] == 240
            and independent["A"]["terminal_scores"] == 816 and c["checkpoints"] == 96
            and independent["C"]["full_decoder_swaps"] == 1152, "Independent coverage")
    for case, contrast in (("A", read("A/summary")["primary"]["nll"]),
                           ("C", read("C/summary")["pooled"]["bias_6"])):
        require(len(contrast["seeds"]) == 12, case)
        for x, y in zip(contrast["seeds"], independent[case]["primary"]["seeds"], strict=True):
            require(abs(x - y) < 1e-10, case + " independent estimate")

    timing = read("D/summary")
    files(BOOK, d["identity"]["inputs"])
    files(BOOK, d["identity"]["sources"])
    check(REPORT / "D/protocol.md", d["identity"]["protocol_sha256"])
    check(CODE / "c032_bench_report.py", timing["report_source_sha256"])
    require(not timing["failures"] and timing["measured_calls"] == 33966
            and timing["pilot_calls"] == 1110 and len(timing["rejected_mutations"]) == 6
            and max(timing["maximum_errors"].values()) < 1e-10, "Timing checks")

    files(BOOK, gen["sources"])
    check(REPORT / "inference/calls.jsonl.gz", gen["raw_sha256"])
    grid = set(product((17, 29, 43, 61, 83), (1, 4, 16), (4, 6)))
    require(len(gen["keys"]) == 30 and set(map(tuple, gen["keys"])) == grid, "Inference keys")
    labels = Counter(x["classification"] for x in rows("inference/completions"))
    require(labels == {"held_out": 6, "train": 19, "other": 55}, "Completions")
    traffic = rows("inference/traffic")
    require(len(traffic) == 30 * 3 * 6, "Traffic coverage")
    require(all(int(x["requests"]) == 2 * int(x["positions"])
                and int(x["accepted"]) <= int(x["requests"])
                and int(x["coalesced_bytes"]) <= int(x["roundtrip_bytes"]) for x in traffic),
            "Traffic denominators")

    proof = read("checks/proof")
    deps = read("checks/inputs")
    files(LATEX, deps)
    check(LATEX / "figures/generated/ch11/rotations.pdf", digest(REPORT / "A/rotations.pdf"))
    require(len(deps) == proof["files"] == 1258 and len(proof["chapter_ranges"]) == 12
            and proof["exercise_pairs"] == 180 and proof["sections"] == 72, "Book coverage")
    for key, pages in (("main", 460), ("schematics", 26)):
        pdf = proof[key]
        require(pdf["pages"] == pages and not pdf["typesetting_warnings"]
                and pdf["matched_rendering_and_text"] and pdf["matched_word_positions"]
                and pdf["matched_links_and_bookmarks"] and pdf["matched_destination_tree"], key)
    recheck = read("checks/reproduction")
    require(recheck["passed"] and len(recheck["study"]["endpoints"]) == 35
            and len(recheck["deterministic"]) == 65 and len(recheck["published_figures"]) == 30
            and all(x["identical"] for x in recheck["published_figures"].values()), "Reference replay")
    mutations = read("checks/mutations")["mutations"]
    require(len(mutations) == 170 and set(mutations.values()) == {"rejected"}, "Mutation checks")
    require(all(r["returncode"] == 0 for r in read("checks/numerical").values()), "Arithmetic")
    return len(checked)


if __name__ == "__main__":
    print(f"PASS. Checked {verify()} distinct files against recorded hashes.")
