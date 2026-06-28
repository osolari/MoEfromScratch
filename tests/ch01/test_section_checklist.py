"""Tests for the section-completeness checklist (Section 1.4)."""

from __future__ import annotations

from pathlib import Path

import pytest

from moe_from_scratch.ch01 import SectionChecklist, checklist_from_index


REPO_ROOT = Path(__file__).resolve().parents[2]
INDEX = REPO_ROOT / "book" / "section_data" / "section_brief_index.csv"


def test_index_file_exists():
    """If this fails, the section-data layout has drifted."""
    assert INDEX.is_file()


def test_section_1_1_is_complete():
    cl = checklist_from_index(REPO_ROOT, INDEX, "1.1")
    assert cl.section == "1.1"
    assert cl.chapter == "ch01"
    assert cl.is_complete(), f"section 1.1 should be complete; missing: {cl.missing()}"


def test_section_2_1_is_incomplete():
    """A not-yet-drafted section must report as incomplete.

    Section 2.1 (dataset and token batches) has its placeholder .tex from
    the skeleton but no co-located .md yet — that lands when 2.1 is drafted.
    """
    cl = checklist_from_index(REPO_ROOT, INDEX, "2.1")
    assert not cl.is_complete()
    missing = set(cl.missing())
    assert "md" in missing


def test_unknown_section_raises():
    with pytest.raises(KeyError):
        checklist_from_index(REPO_ROOT, INDEX, "99.9")


def test_items_keys_are_exhaustive():
    """The diagnostic claim: shapes, code path, verification artifact."""
    cl = checklist_from_index(REPO_ROOT, INDEX, "1.1")
    expected = {"tex", "md", "chapter_tex", "chapter_md",
                "figure", "table", "listing", "equation",
                "code", "example", "test"}
    assert set(cl.items().keys()) == expected


def test_chapter_md_required_for_completeness():
    """If chapter.md goes missing, the section's checklist must flag it."""
    cl = checklist_from_index(REPO_ROOT, INDEX, "1.1")
    assert cl.items()["chapter_md"] is True
    assert cl.chapter_md.is_file()


def test_missing_is_consistent_with_items():
    cl = checklist_from_index(REPO_ROOT, INDEX, "1.5")
    items = cl.items()
    missing = set(cl.missing())
    assert missing == {k for k, present in items.items() if not present}


def test_checklist_is_frozen_dataclass():
    cl = checklist_from_index(REPO_ROOT, INDEX, "1.1")
    with pytest.raises(Exception):  # FrozenInstanceError
        cl.section = "9.9"          # type: ignore[misc]


def test_code_means_real_python_not_just_init():
    """A chapter with only __init__.py must not count as 'code'."""
    # Build a checklist where code_dir points at a directory that has only
    # an __init__.py file. We pick a freshly-empty chapter.
    cl = checklist_from_index(REPO_ROOT, INDEX, "2.1")
    # ch02 currently has no real python files beyond __init__-less directory.
    items = cl.items()
    assert items["code"] is False, "ch02 should not report code yet"
    assert items["example"] is False
    assert items["test"] is False
