"""Identify a study's source snapshot even outside a Git checkout."""
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def digests(folder, files):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}


def sources(output):
    # The two engines share a snapshot. Include reader modules imported
    # indirectly through Chapter 10, even when only the scalar engine runs.
    files = []
    for chapter in range(2, 12):
        code = ROOT / f"ch{chapter:02}" / "01_main-chapter-code"
        files.extend(code.glob("step_*.py"))
        files.append(code / "moefs_display.py")
    files.append(ROOT / "ch10/01_main-chapter-code/reference_model.py")
    files.extend(Path(__file__).with_name(name) for name in (
        "experiments.py", "engine.py", "torch_engine.py", "study_sources.py"))
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL,
            text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        head = None
    return dict(git_head=head, source_sha256=digests(ROOT, files),
                input_sha256=digests(output, [output/"train.bin", output/"valid.bin"]))
