"""Per-section completeness checklist (Section 1.4 diagnostic).

The from-scratch contract says every section ships:
  1. a section `.tex` and a co-located `.md` for prose,
  2. the chapter wrapper `.tex` and its co-located `chapter.md` (one per chapter),
  3. four standalone artifact wrappers (figure, table, listing, equation),
  4. companion code under `src/moe_from_scratch/chXX/`,
  5. at least one runnable example under `examples/chXX/`,
  6. at least one pytest file under `tests/chXX/`.

This module reads `book/section_data/section_brief_index.csv` (the same
index the validator script uses) and reports which of those items exist
for a given section. It is intentionally minimal — file-existence only;
content checks belong in the validator.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


_INDEX_FIELDS = ("section", "chapter", "section_tex", "figure", "table", "listing", "equation")


@dataclass(frozen=True)
class SectionChecklist:
    section: str          # "1.1"
    chapter: str          # "ch01"
    section_tex: Path     # book/.../sections/01-...tex
    section_md: Path      # co-located .md
    chapter_tex: Path     # book/.../chapter.tex (wrapper)
    chapter_md: Path      # co-located chapter.md
    figure: Path
    table: Path
    listing: Path
    equation: Path
    code_dir: Path        # src/moe_from_scratch/chXX
    example_dir: Path     # examples/chXX
    test_dir: Path        # tests/chXX

    def items(self) -> Mapping[str, bool]:
        return {
            "tex":         self.section_tex.is_file(),
            "md":          self.section_md.is_file(),
            "chapter_tex": self.chapter_tex.is_file(),
            "chapter_md":  self.chapter_md.is_file(),
            "figure":      self.figure.is_file(),
            "table":       self.table.is_file(),
            "listing":     self.listing.is_file(),
            "equation":    self.equation.is_file(),
            "code":        _has_real_python(self.code_dir),
            "example":     _has_real_python(self.example_dir),
            "test":        _has_real_python(self.test_dir),
        }

    def missing(self) -> list[str]:
        return [k for k, present in self.items().items() if not present]

    def is_complete(self) -> bool:
        return not self.missing()


def _has_real_python(directory: Path) -> bool:
    """A directory counts as 'has code' iff it contains a non-init, non-hidden .py file."""
    if not directory.is_dir():
        return False
    for p in directory.iterdir():
        if p.suffix != ".py":
            continue
        if p.name.startswith(".") or p.name == "__init__.py":
            continue
        return True
    return False


def checklist_from_index(
    repo_root: Path,
    section_index_csv: Path,
    section: str,
) -> SectionChecklist:
    """Build a checklist for ``section`` (e.g. ``"1.1"``) from the index CSV."""
    repo_root = Path(repo_root).resolve()
    section_index_csv = Path(section_index_csv).resolve()
    with section_index_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["section"] == section:
                break
        else:
            raise KeyError(f"section {section!r} not in {section_index_csv}")

    book_root = section_index_csv.parent.parent  # book/section_data/.. -> book/

    def book_path(rel: str) -> Path:
        return book_root / rel

    chapter = row["chapter"]                       # ch01
    section_tex = book_path(row["section_tex"])
    section_md = section_tex.with_suffix(".md")
    chapter_tex = section_tex.parent.parent / "chapter.tex"   # .../chXX/chapter.tex
    chapter_md = chapter_tex.with_suffix(".md")
    return SectionChecklist(
        section=section,
        chapter=chapter,
        section_tex=section_tex,
        section_md=section_md,
        chapter_tex=chapter_tex,
        chapter_md=chapter_md,
        figure=book_path(row["figure"]),
        table=book_path(row["table"]),
        listing=book_path(row["listing"]),
        equation=book_path(row["equation"]),
        code_dir=repo_root / "src" / "moe_from_scratch" / chapter,
        example_dir=repo_root / "examples" / chapter,
        test_dir=repo_root / "tests" / chapter,
    )
