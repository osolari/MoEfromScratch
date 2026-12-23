"""Prepare a dependency-only Overleaf preview, then check it on a disposable mirror."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import build_book as release
from build_book import PROJECT, ROOT, SOURCE, git, require

MIRROR = ROOT / ".overleaf/saim"
URL = "https://git@git.overleaf.com/" + PROJECT


def check_mirror():
    release.registered()
    require(
        MIRROR.resolve() == MIRROR and (MIRROR / ".git").is_dir(), "Initialize .overleaf/saim first"
    )
    for args in (["--all"], ["--push", "--all"]):
        require(git(MIRROR, "remote", "get-url", *args, "origin") == URL, "Wrong Overleaf remote")
    require(git(MIRROR, "branch", "--show-current") == "main", "Unexpected mirror branch")
    require(
        not git(MIRROR, "status", "--porcelain", "--ignored", "--untracked-files=all"),
        "Preserve local mirror edits before previewing",
    )
    return git(MIRROR, "rev-parse", "HEAD")


def tree(ref):
    files = {}
    for line in git(MIRROR, "ls-tree", "-r", ref).splitlines():
        metadata, name = line.split("\t", 1)
        mode, kind, oid = metadata.split()
        require(mode == "100644" and kind == "blob", f"Review unusual mirror entry: {name}")
        files[name] = oid
    return files


def blob(path):
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def changes(before, after):
    for name in sorted(before.keys() | after.keys()):
        if name not in before:
            yield "A", name
        elif name not in after:
            yield "D", name
        elif after[name] != before[name]:
            yield "M", name


def show(before, after):
    counts = Counter()
    for op, name in changes(before, after):
        counts[op] += 1
        print(op, name, sep="\t")
    print(
        f"{len(after)} files, {counts['A']} additions, {counts['M']} modifications, "
        f"{counts['D']} deletions"
    )


def transfer(src, dst, expected):
    # No extension-based filters. Every file in this isolated tree was checked.
    subprocess.run(
        ["rsync", "-rc", "--delete", "--exclude=/.git", str(src) + "/", str(dst) + "/"], check=True
    )
    copied = {
        path.relative_to(dst).as_posix(): blob(path)
        for path in dst.rglob("*")
        if ".git" not in path.relative_to(dst).parts and path.is_file()
    }
    require(copied == expected, "Publication copy did not exactly match the compiled tree")


def inbound(before, after, source):
    """Select only incoming changes without overwriting local work."""
    selected = []
    for operation, name in changes(before, after):
        require(
            operation != "D" and release.eligible(name),
            f"Review incoming {operation} {name} manually",
        )
        path = source / name
        require(path.resolve() == path, "Unexpected link: " + name)
        local = blob(path) if path.is_file() else None
        if local == after[name]:
            continue
        require(local == before.get(name), f"Preserve local edits to {name} before pulling")
        selected.append(name)
    return selected


def pull(dry):
    head = check_mirror()
    incoming = git(MIRROR, "rev-parse", "origin/main")
    git(MIRROR, "merge-base", "--is-ancestor", head, incoming)
    if head == incoming:
        print("No incoming changes in the last fetch.")
        return
    before, after = tree(head), tree(incoming)
    show(before, after)
    names = inbound(before, after, SOURCE)
    if dry:
        return
    require(
        not git(SOURCE, "status", "--porcelain", "--untracked-files=all", "--", "."),
        "Preserve manuscript edits before pulling",
    )
    # Read and validate all blobs before touching either working directory.
    content = {
        name: subprocess.check_output(["git", "-C", MIRROR, "show", f"{incoming}:{name}"])
        for name in names
    }
    require(
        check_mirror() == head and inbound(before, after, SOURCE) == names,
        "Files changed during inbound review",
    )
    git(MIRROR, "merge", "--ff-only", incoming)
    for name, data in content.items():
        target = SOURCE / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        require(blob(target) == after[name], f"Incoming file mismatch: {name}")
    print("Review changed files and repeat the book checks.")


def preview(message=None, yes=False):
    initial = check_mirror()
    require(git(MIRROR, "rev-parse", "origin/main") == initial, "Review upstream changes first")
    if message:
        require(
            not git(ROOT, "status", "--porcelain", "--untracked-files=all"),
            "Publication requires a clean, reviewed repository commit",
        )
        require(
            git(MIRROR, "ls-remote", "origin", "refs/heads/main").split()[0] == initial,
            "Refresh the Overleaf mirror first",
        )
    before = tree(initial)
    print("Overleaf mirror at", initial, flush=True)
    subprocess.run(
        [sys.executable, ROOT / "scripts/check_book.py"], stdout=subprocess.DEVNULL, check=True
    )
    with tempfile.TemporaryDirectory(prefix="publication-", dir=ROOT / "build") as tmp:
        folder = Path(tmp)
        files = release.build(folder / "build")
        stage = folder / "build/first/source"
        expected = {name: blob(stage / name) for name in files}
        require(
            all(release.proof.digest(stage / k) == h for k, h in files.items()),
            "Source copy changed after compilation",
        )
        clone = folder / "mirror"
        release.snapshot(
            MIRROR, clone, {name: release.proof.digest(MIRROR / name) for name in before}
        )
        transfer(stage, clone, expected)
        show(before, expected)
        if message is None or before == expected:
            print("Checked the proposed transfer on a disposable copy. Mirror unchanged.")
            return
        if not yes and input("Publish this exact file set to Overleaf? [y/N] ").lower() != "y":
            raise SystemExit("Cancelled")
        require(
            initial == check_mirror() == git(MIRROR, "rev-parse", "origin/main"),
            "Mirror changed during verification",
        )
        require(
            release.inputs(SOURCE) == files and not git(ROOT, "status", "--porcelain"),
            "Repository changed during verification",
        )
        transfer(stage, MIRROR, expected)
        git(MIRROR, "add", "-A")
        require(tree(git(MIRROR, "write-tree")) == expected, "Staged file mismatch")
        git(MIRROR, "commit", "-m", message)
        require(tree("HEAD") == expected, "Committed file mismatch")
        subprocess.run(["git", "-C", MIRROR, "push", "origin", "HEAD:refs/heads/main"], check=True)
        require(
            git(MIRROR, "ls-remote", "origin", "refs/heads/main").split()[0] == check_mirror(),
            "Remote HEAD did not match the published commit",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "action", choices=["compare", "preview", "publish", "guard", "incoming", "pull"]
    )
    parser.add_argument("--message")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    if not __debug__ or sys.flags.optimize:
        raise SystemExit("Run publication checks without Python optimization")
    release.registered()
    if args.action == "compare":
        head = check_mirror()
        upstream = git(MIRROR, "rev-parse", "origin/main")
        print("Local mirror", head, "last fetched", upstream)
        show(tree(upstream), {k: blob(SOURCE / k) for k in release.preflight()})
    elif args.action in ("incoming", "pull"):
        pull(args.action == "incoming")
    elif args.action in ("preview", "publish"):
        (ROOT / "build").mkdir(exist_ok=True)
        if args.action == "publish":
            require(args.message and args.message.strip(), "Specify a publication message")
        preview(args.message if args.action == "publish" else None, args.yes)
