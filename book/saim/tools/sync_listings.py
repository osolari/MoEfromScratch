"""Check or explicitly refresh complete chapter script mirrors."""
import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "ch01" / "01_main-chapter-code"
LISTINGS = ROOT / "latex_book_skeleton" / "shared" / "code"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true",
                        help="Copy canonical code to the listing mirrors.")
    args = parser.parse_args()
    count = 0
    for chapter in ("ch01", "ch02", "ch03", "ch04", "ch05", "ch06", "ch07", "ch08", "ch09", "ch10", "ch11", "ch12"):
        src = ROOT / chapter / "01_main-chapter-code"
        mirror = LISTINGS / chapter
        helper = src / "moefs_display.py"
        if args.write:
            mirror.mkdir(parents=True, exist_ok=True)
            if src != CODE:
                shutil.copyfile(CODE / helper.name, helper)
        if helper.read_bytes() != (CODE / helper.name).read_bytes():
            raise SystemExit(f"Console formatter differs in {chapter}.")
        scripts = sorted(src.glob("step_*.py"))
        if len(scripts) != 6 or [p.name[:8] for p in scripts] != [
                f"step_{i:02}_" for i in range(1, 7)]:
            raise SystemExit(f"Expected six ordered scripts under {src}.")
        for f in [helper, *scripts]:
            dst = mirror / f.name
            if args.write:
                shutil.copyfile(f, dst)
            if not dst.is_file() or dst.read_bytes() != f.read_bytes():
                raise SystemExit(f"Source/listing mismatch: {f}")
            count += 1
    print(f"Verified {count} source-backed listing files.")


if __name__ == "__main__":
    main()
