"""The section lab reads canonical SAIM material for all twelve chapters."""

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from moe_from_scratch.ch01 import checklist_from_index


REPO_ROOT = Path(__file__).resolve().parents[2]
INDEX = REPO_ROOT / "book/saim/section_data/section_brief_index.csv"


def test_all_72_sections_have_linked_material():
    for chapter in range(1, 13):
        for step in range(1, 7):
            section = f"{chapter}.{step}"
            cl = checklist_from_index(REPO_ROOT, INDEX, section)
            assert cl.chapter == f"ch{chapter:02}"
            assert cl.step == step
            assert cl.is_complete(), (section, cl.missing())


def test_unknown_section_raises():
    with pytest.raises(KeyError):
        checklist_from_index(REPO_ROOT, INDEX, "99.9")


@pytest.mark.parametrize("field", ["figure", "table"])
def test_unrelated_existing_wrapper_rejected(field):
    cl = checklist_from_index(REPO_ROOT, INDEX, "1.1")
    other = checklist_from_index(REPO_ROOT, INDEX, "4.1")
    mismatch = replace(cl, **{field: getattr(other, field)})
    assert mismatch.missing() == [field]


def test_program_must_match_actual_listing(tmp_path):
    cl = checklist_from_index(REPO_ROOT, INDEX, "4.1")
    (tmp_path / "__init__.py").touch()
    fake = replace(cl, code_dir=tmp_path)
    assert set(fake.missing()) == {"program", "mirror", "test"}
    program = next(cl.code_dir.glob("step_01_*.py"))
    (tmp_path / program.name).write_text("print('wrong version')\n")
    assert set(fake.missing()) == {"mirror", "test"}


def test_invalid_index_rejected(tmp_path):
    bad = tmp_path / "index.csv"
    bad.write_text("section,chapter_num,section_num\n1.1,1,2\n")
    with pytest.raises(ValueError, match="Inconsistent"):
        checklist_from_index(REPO_ROOT, bad, "1.1")
    bad.write_text("section\n1.1\n1.1\n")
    with pytest.raises(ValueError, match="Duplicate"):
        checklist_from_index(REPO_ROOT, bad, "1.1")


def test_checklist_is_frozen_dataclass():
    cl = checklist_from_index(REPO_ROOT, INDEX, "1.1")
    with pytest.raises(FrozenInstanceError):
        cl.section = "9.9"
