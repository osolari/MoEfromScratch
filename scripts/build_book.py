"""Build the reading edition and guide from an isolated, dependency-only copy."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import check_book as book
import check_pdfs as proof

ROOT = book.ROOT
SOURCE = book.L
PROJECT = "6b2c3c58323f9be3dbaff176"
EDITION = "Chapters 1--12 review / C032"
RENDERER = "3e018c783fcfea734e85d8f8d4d970d88f67344274b04457034cc74b4c4b1389"
RESOURCES = {"latexmkrc", "shared/bibliography/references.bib"}
ROOT_FILES = {"main.tex", "schematics.tex", "project.tex", "people.tex", "saim-book.sty"}
require = book.require


def git(path, *args):
    return subprocess.check_output(["git", "-C", path, *args], text=True).strip()


def registered():
    lines = (ROOT / "book/overleaf-projects.tsv").read_text().splitlines()
    records = [s.split() for s in lines if s.strip() and not s.lstrip().startswith("#")]
    require(
        records == [["saim", PROJECT, "latex_book_skeleton"]], "Unrecognized publication mapping"
    )
    require(SOURCE.resolve() == ROOT / "book/saim/latex_book_skeleton", "Noncanonical manuscript")
    require(os.environ.get("OVERLEAF_DOCS_DIR", "book") == "book", "Source override refused")


def eligible(name):
    if name in ROOT_FILES | RESOURCES | {"shared/brand/logos/saim-logo-white.png"}:
        return True
    if name in {"shared/components/boxes.tex", "styles/macros.tex"}:
        return False
    return (
        bool(
            re.fullmatch(
                r"(?:(?:chapters|styles|equations|figures|tables|listings|shared)/[A-Za-z0-9_./-]+\.tex"
                r"|shared/outputs/ch\d{2}/[\w-]+\.log|shared/code/ch\d{2}/step_0[1-6]_\w+\.py"
                r"|figures/generated/ch\d{2}/[\w-]+\.pdf)",
                name,
            )
        )
        and ".." not in Path(name).parts
    )


def inputs(src):
    files = {}
    for file in src.rglob("*"):
        name = file.relative_to(src).as_posix()
        if file.is_file() and eligible(name):
            require(file.resolve() == file, "Symlink in manuscript: " + name)
            files[name] = proof.digest(file)
    return files


def check_spine(src):
    require(proof.digest(src / "saim-book.sty") == RENDERER, "SAIM renderer changed")
    require(
        r"\newcommand{\ProjectVersion}{" + EDITION + "}" in (src / "project.tex").read_text(),
        "Wrong release identity",
    )

    def direct(file):
        text = re.sub(r"(?m)%.*$", "", file.read_text())
        require(
            not re.search(r"\\(?:if\w*|includeonly|endinput)\b", text),
            f"Conditional spine in {file}",
        )
        return [
            s.removesuffix(".tex")
            for s in re.findall(r"(?m)^\\input\{(chapters/[^}]+)\}\s*$", text)
        ]

    expected = [f"chapters/ch{n:02d}/chapter" for n in range(1, 13)]
    require(
        direct(src / "main.tex")
        == [
            "chapters/00-frontmatter",
            "chapters/00-introduction",
            *expected,
            "chapters/90-solutions",
            "chapters/99-references",
        ],
        "Wrong or incomplete reading order",
    )
    rows = book.csv_rows("section_brief_index.csv")
    for n, name in enumerate(expected):
        sections = [
            r["section_tex"].split("/", 1)[1].removesuffix(".tex") for r in rows[6 * n : 6 * n + 6]
        ]
        require(len(sections) == 6 and direct(src / (name + ".tex")) == sections, name)
        for section in sections:
            text = (src / (section + ".tex")).read_text()
            require(
                len(text.split()) >= 300 and r"\section{" in text and r"\input{listings/" in text,
                "Undeveloped section " + section,
            )
    for folder in ("chapters", "listings", "shared/code"):
        for path in (src / folder).rglob("*"):
            if path.suffix in (".py", ".tex"):
                require(
                    not re.search(
                        r"\b(?:TODO|TBD|placeholder|NotImplementedError)\b|"
                        r"^\s*#\s*\.\.\.\s*$",
                        path.read_text(),
                        re.I | re.M,
                    ),
                    path,
                )


def preflight():
    registered()
    check_spine(SOURCE)
    book.check_guides()
    book.style_check()
    report = book.verify_release_sources()
    expected = dict(
        exercises=180,
        solutions=180,
        transcripts=96,
        reader_listings=364,
        references=13,
        equations=151,
        schematics=227,
        plots=30,
        tables=79,
    )
    require(
        report["counts"] == expected
        and report["reader_files"] == report["sections"] == 72
        and report["reader_lines"] == 4457,
        "Unapproved publication totals",
    )
    subprocess.run([sys.executable, book.A / "tools/sync_listings.py"], check=True)
    files = inputs(SOURCE)
    logs = {k for k in files if k.endswith(".log")}
    tracked = set(git(SOURCE, "ls-files", "--", "shared/outputs").splitlines())
    require(len(logs) == 96 and logs == tracked, "Missing or untracked transcripts")
    ignored = subprocess.run(["git", "check-ignore", "--no-index", *sorted(logs)], cwd=SOURCE)
    require(ignored.returncode == 1, "A required log is ignored")
    require(sum(name.endswith(".py") for name in files) == 72, "Unexpected listing inventory")
    require(len(files) == 1258, f"Review dependency changes ({len(files)} files)")
    return files


def snapshot(src, dst, files):
    dst.mkdir(parents=True, exist_ok=True)
    require(not any(dst.iterdir()), f"Expected an empty output directory at {dst}")
    for name, digest in files.items():
        path = dst / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / name, path)
        require(proof.digest(path) == digest, f"Source changed during copy: {name}")


def compile_clean(src, out, files):
    out.mkdir(parents=True)
    env = dict(
        os.environ,
        BIBINPUTS=str(src) + os.pathsep,
        TEXINPUTS="." + os.pathsep,
        SOURCE_DATE_EPOCH="1797984000",
        FORCE_SOURCE_DATE="1",
    )

    def run(args, cwd, log):
        with (out / log).open("w") as stream:
            done = subprocess.run(args, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if done.returncode:
            raise ValueError((out / log).read_text(errors="replace")[-1800:])

    used = set()
    for stem in ("main", "schematics"):
        for n in range(1, 8):
            print(f"{stem} pass {n}", flush=True)
            run(
                [
                    "pdflatex",
                    "-no-shell-escape",
                    "-halt-on-error",
                    "-interaction=nonstopmode",
                    "-file-line-error",
                    "-recorder",
                    "-output-directory=" + str(out),
                    stem + ".tex",
                ],
                src,
                stem + ".stdout",
            )
            if stem == "main" and n == 1:
                run(["bibtex", "main"], out, "bibtex.stdout")
            if n >= (3 if stem == "main" else 2):
                log = (out / (stem + ".log")).read_text(errors="replace")
                if not re.search(r"Rerun (?:to|LaTeX)|Label\(s\) may have changed", log, re.I):
                    break
        proof.check_log(out / (stem + ".log"))
        for line in (out / (stem + ".fls")).read_text().splitlines():
            if line.startswith("INPUT "):
                path = (src / line[6:]).resolve()
                if path.is_relative_to(src):
                    used.add(path.relative_to(src).as_posix())
                elif (
                    path.is_relative_to(ROOT)
                    and not path.is_relative_to(out)
                    and not path.is_relative_to(ROOT / "build")
                ):
                    raise ValueError(f"Undeclared repository input: {path}")
        if stem == "main":
            require(
                sum(p.startswith("shared/outputs/") for p in used) == 96,
                "The book must read every transcript",
            )
    require(
        used | RESOURCES == set(files),
        f"Unconsumed or missing inputs: {(used | RESOURCES) ^ set(files)}",
    )
    require(
        "shared/bibliography/references.bib" in (out / "main.blg").read_text(),
        "Unexpected BibTeX data",
    )


def build(folder, repeat=False):
    started = time.perf_counter()
    files = preflight()
    folder.mkdir(parents=True, exist_ok=True)
    require(not any(folder.iterdir()), "Choose a new build directory")
    for label in ["first", "second"] if repeat else ["first"]:
        src = folder / label / "source"
        snapshot(SOURCE, src, files)
        compile_clean(src, folder / label / "pdf", files)
    result = proof.audit(folder / "first/pdf", folder / "second/pdf" if repeat else None)
    require(inputs(SOURCE) == files, "Sources changed during verification")
    result.update(
        files=len(files),
        seconds=time.perf_counter() - started,
        edition=EDITION,
        compiler=subprocess.check_output(["pdflatex", "--version"], text=True).splitlines()[0],
    )
    proof.save(folder / "verification.json", result)
    proof.save(folder / "dependencies.json", files)
    print("Verified", len(files), "inputs. PDFs in", folder / "first/pdf")
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="compare two independent clean builds"
    )
    parser.add_argument("--output", type=Path, help="new or empty directory under build/")
    args = parser.parse_args()
    folder = (args.output or ROOT / "build" / time.strftime("book-%Y%m%d-%H%M%S")).resolve()
    require(folder.is_relative_to(ROOT / "build"), "Use a destination under build/")
    build(folder, args.verify)
