#!/usr/bin/env python3
"""Generate chapter.md mirrors for every chapter.tex wrapper.

Reads:
  - book/latex_book_skeleton/chapters/chXX/chapter.tex   (title, ChapterCovers, intro)
  - book/section_data/section_brief_index.csv            (section titles per chapter)

Writes (or overwrites if --overwrite):
  - book/latex_book_skeleton/chapters/chXX/chapter.md
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

# tools/gen_chapter_md.py -> repo root
ROOT = Path(__file__).resolve().parent.parent
INDEX_CSV = ROOT / "book" / "section_data" / "section_brief_index.csv"
CHAPTERS  = ROOT / "book" / "latex_book_skeleton" / "chapters"


def parse_chapter_tex(path: Path):
    text = path.read_text(encoding="utf-8")
    title = re.search(r"\\chapter\{(.+?)\}", text).group(1)
    covers = re.findall(r"\\item\s+(.+)", text)
    # Intro line: the first non-blank line AFTER the \ChapterCovers block (its
    # closing `}` lives on its own line right after \end{itemize}), and BEFORE
    # the first \input.
    intro = ""
    m = re.search(r"\\end\{itemize\}\s*\}\s*\n", text)
    if m:
        after = text[m.end():]
        first_input = after.find("\\input{")
        block = after[:first_input] if first_input != -1 else after
        for line in block.splitlines():
            if line.strip():
                intro = line.strip()
                break
    return title, covers, intro


def chapter_section_rows(chapter_dir_name: str):
    rows = []
    with INDEX_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["chapter"] == chapter_dir_name:
                rows.append(row)
    return rows


def write_chapter_md(chapter_dir: Path, overwrite: bool) -> bool:
    chapter_dir_name = chapter_dir.name             # ch01, ch02, ...
    chapter_num = int(chapter_dir_name[2:])
    tex = chapter_dir / "chapter.tex"
    md  = chapter_dir / "chapter.md"
    if md.exists() and not overwrite:
        return False

    title, covers, intro = parse_chapter_tex(tex)
    sections = chapter_section_rows(chapter_dir_name)

    lines = []
    lines.append(f"# Chapter {chapter_num} — {title}")
    lines.append("")
    lines.append("**This chapter covers**")
    lines.append("")
    for c in covers:
        lines.append(f"- {c}")
    lines.append("")
    if intro:
        lines.append(intro)
        lines.append("")
    lines.append("## Sections")
    lines.append("")
    for row in sections:
        sec = row["section"]            # "1.1"
        title_s = row["section_title"]
        tex_path = row["section_tex"]   # latex_book_skeleton/chapters/ch01/sections/01-...tex
        rel = Path(tex_path).with_suffix(".md").name  # 01-...md
        lines.append(f"- [{sec} {title_s}](sections/{rel})")
    lines.append("")
    md.write_text("\n".join(lines), encoding="utf-8")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    n_written = 0
    n_skipped = 0
    for chapter_dir in sorted(CHAPTERS.iterdir()):
        if not chapter_dir.is_dir():
            continue
        if not chapter_dir.name.startswith("ch"):
            continue
        written = write_chapter_md(chapter_dir, overwrite=args.overwrite)
        if written:
            print(f"  wrote {chapter_dir.name}/chapter.md")
            n_written += 1
        else:
            print(f"  skipped {chapter_dir.name}/chapter.md (exists)")
            n_skipped += 1
    print(f"\n{n_written} written, {n_skipped} skipped")


if __name__ == "__main__":
    main()
