"""Inspect one SAIM section and its reader program from the supplementary lab.

This is a quick file and linkage diagnostic. Publication checks and the
chapter runners separately compile the manuscript and execute the programs.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class SectionChecklist:
    section: str
    chapter: str
    section_tex: Path
    figure: Path
    table: Path
    code_dir: Path
    step: int

    def items(self) -> dict[str, bool]:
        manuscript = self.section_tex.parents[3]
        chapter = self.section_tex.parent.parent / "chapter.tex"

        def inputs(path: Path) -> set[Path]:
            if not path.is_file():
                return set()
            text = path.read_text(encoding="utf-8")
            return {
                (manuscript / name).with_suffix(".tex")
                for name in re.findall(r"(?m)^\s*\\input\{([^}]+)\}", text)
            }

        wrappers = inputs(self.section_tex)

        def present(category: str) -> bool:
            paths = [p for p in wrappers if p.parent.parent == manuscript / category]
            return bool(paths) and all(p.is_file() for p in paths)

        programs = list(self.code_dir.glob(f"step_{self.step:02}_*.py"))
        program = programs[0] if len(programs) == 1 and programs[0].is_file() else None
        mirror = manuscript / "shared/code" / self.chapter
        outputs = manuscript / "shared/outputs" / self.chapter
        # Chapters 3–12 print the independent arithmetic checks for each step.
        if self.chapter in ("ch01", "ch02") and program:
            log = outputs / program.with_suffix(".log").name
        else:
            log = outputs / f"check_{self.step}.log"
        return {
            "tex": self.section_tex.is_file(),
            "chapter_tex": self.section_tex in inputs(chapter),
            "figure": self.figure in wrappers and present("figures"),
            "table": self.table in wrappers and present("tables"),
            "listing": present("listings"),
            "equation": present("equations"),
            "program": program is not None,
            "mirror": program is not None
            and (mirror / program.name).is_file()
            and (mirror / program.name).read_bytes() == program.read_bytes(),
            "transcript": log.is_file() and log.stat().st_size > 0,
            "test": any(p.is_file() for p in (self.code_dir / "tests").glob("test_*.py")),
        }

    def missing(self) -> list[str]:
        return [name for name, present in self.items().items() if not present]

    def is_complete(self) -> bool:
        return not self.missing()


def checklist_from_index(repo_root: Path, section_index_csv: Path, section: str) -> SectionChecklist:
    """Resolve a section number such as 4.1 using the canonical SAIM index."""
    root = Path(repo_root).resolve() / "book/saim"
    with Path(section_index_csv).open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["section"] == section]
    if not rows:
        raise KeyError(f"Unknown section {section}")
    if len(rows) != 1:
        raise ValueError(f"Duplicate section {section}")
    row = rows[0]
    number, step = int(row["chapter_num"]), int(row["section_num"])
    if f"{number}.{step}" != section:
        raise ValueError(f"Inconsistent chapter or step for {section}")
    chapter = f"ch{number:02}"
    return SectionChecklist(
        section=section,
        chapter=chapter,
        section_tex=root / row["section_tex"],
        figure=root / row["figure"],
        table=root / row["table"],
        code_dir=root / chapter / "01_main-chapter-code",
        step=step,
    )
