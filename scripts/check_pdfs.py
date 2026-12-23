"""Verify rendered SAIM pages, visual index, bookmarks and exercise links."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit

import pymupdf as fitz

LABEL = re.compile(
    r"^\\newlabel\{(ex|sol):([^@{}]+)\}\{\{[^{}]*\}\{(\d+)\}\{.*?\}\{([^{}]+)\}\{\}\}"
)
TROUBLE = re.compile(
    r"warning:|warning--|^\s*!|(?:over|under)full \\[hv]box|missing character:|"
    r"undefined (?:references|citations|control sequence)|rerun (?:to get|latex)|"
    r"there (?:was|were) \d+ error message|error:|fatal error",
    re.I,
)
GALLERY = """I.3 1.13 1.12 1.17 1.14 1.20 2.5 2.16 2.9 2.12 1.8 2.20
3.7 3.9 3.16 3.20 4.1 4.3 4.10 4.12 5.13 5.12 5.15 5.20
6.4 6.17 6.10 6.12 7.3 7.6 7.14 7.20 8.7 8.10 8.17 8.18
9.9 9.10 9.12 9.14 10.3 10.5 10.6 10.8 11.3 11.5 11.7 11.9 12.2 12.3 12.4 12.5""".split()


def require(condition, *details):
    if not condition:
        raise ValueError(" | ".join(map(str, details)))


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normal(text):
    return "".join(c.lower() for c in unicodedata.normalize("NFKC", text) if c.isalnum())


def close(a, b):
    return len(a) == len(b) and all(abs(u - v) < 0.003 for u, v in zip(a, b))


def check_log(path):
    lines = path.read_text(errors="replace").splitlines()
    bad = [
        s
        for s in lines
        if TROUBLE.search(s)
        and s != "Package epstopdf Warning: Shell escape feature is not enabled."
    ]
    require(not bad, path, bad[:12])
    if path.suffix == ".log":
        require(any(s.startswith("Output written on ") for s in lines), "Incomplete TeX log", path)
    return bad


def point(doc, link):
    xy = fitz.Point(link["to"])
    if link["kind"] == fitz.LINK_NAMED:
        xy = xy * doc[link["page"]].transformation_matrix
    return xy


def check_destination(doc, names, link, where):
    kind = link["kind"]
    if kind == fitz.LINK_URI:
        url = urlsplit(link["uri"])
        require(url.scheme == "https" and url.netloc, "Malformed URL", where, link)
        return "external"
    idx = link.get("page", -1)
    require(
        kind in (fitz.LINK_GOTO, fitz.LINK_NAMED) and 0 <= idx < len(doc) and "to" in link,
        "Unresolved target",
        where,
        link,
    )
    if kind == fitz.LINK_NAMED:
        name = link.get("nameddest")
        dest = names.get(name)
        require(
            dest and dest["page"] == idx and close(dest["to"], link["to"]),
            "Name tree mismatch",
            where,
            link,
            dest,
        )
    p = point(doc, link)
    box = doc[idx].rect
    require(
        -0.01 <= p.x <= box.width + 0.01 and -0.01 <= p.y <= box.height + 0.01,
        "Destination outside target page",
        where,
        p,
    )
    return "internal"


def nav_shape(link):
    return {k: v for k, v in link.items() if k not in ("xref", "id")}


def navigation(doc):
    names = doc.resolve_names()
    links = []
    counts = Counter()
    toc = doc.get_toc(simple=False)
    for level, title, num, target in toc:
        require(
            check_destination(doc, names, target, title) == "internal"
            and target["page"] == num - 1,
            "Bookmark points to wrong page",
            title,
        )
        require(
            normal(title.removesuffix(" solutions") if title.startswith("Chapter ") else title)
            in normal(doc[num - 1].get_text()),
            "Bookmark heading missing",
            num,
            title,
        )
    for p in doc:
        here = p.get_links()
        for link in here:
            require(
                not link["from"].is_empty and p.rect.contains(link["from"]),
                "Link rectangle outside page",
                p.number + 1,
                link,
            )
            counts[check_destination(doc, names, link, p.number + 1)] += 1
        links.append(here)
    return dict(
        names=names,
        links=links,
        toc=[(lev, title, page, nav_shape(d)) for lev, title, page, d in toc],
        counts=counts,
    )


def same_page(a, b, clip=None):
    if a.rect != b.rect or a.rotation != b.rotation:
        return "geometry"
    if a.get_label() != b.get_label():
        return "folio"
    x, y = a.get_textpage(clip=clip), b.get_textpage(clip=clip)
    if x.extractText() != y.extractText():
        return "text"
    if x.extractWORDS() != y.extractWORDS():
        return "word placement"
    u, v = a.get_pixmap(clip=clip), b.get_pixmap(clip=clip)
    if (u.width, u.height) != (v.width, v.height) or u.samples != v.samples:
        return "rendering"
    return None


def compare(release, clean, doc, nav):
    print("Comparing", release.name, len(doc), "pages", flush=True)
    for path in (release, clean):
        check_log(path.with_suffix(".log"))
        if path.stem == "main":
            check_log(path.with_suffix(".blg"))
    with fitz.open(clean) as other:
        require(len(doc) == len(other), "Page count", len(doc), len(other))
        require(doc.get_page_labels() == other.get_page_labels(), "Page label rules differ")
        check = navigation(other)
        require(nav["toc"] == check["toc"], "Bookmark mismatch")
        require(nav["names"] == check["names"], "Named destinations changed")
        errors = []
        for i, (p, q) in enumerate(zip(doc, other)):
            text = p.get_text()
            require(
                text.strip() and "??" not in text and "\ufffd" not in text,
                "Empty page, unresolved text or missing glyph",
                i + 1,
            )
            if [nav_shape(a) for a in nav["links"][i]] != [nav_shape(a) for a in check["links"][i]]:
                errors.append((i + 1, "links"))
            diff = same_page(p, q)
            if diff:
                errors.append((i + 1, diff))
        require(not errors, "Independent build differs", errors[:35])
    return dict(
        pages=len(doc),
        matched_rendering_and_text=True,
        matched_word_positions=True,
        matched_links_and_bookmarks=True,
        matched_destination_tree=True,
        render_dpi=72,
        typesetting_warnings=[],
        internal_links=nav["counts"]["internal"],
        external_links=nav["counts"]["external"],
        bookmarks=len(nav["toc"]),
        named_destinations=len(nav["names"]),
        sha256=digest(release),
        clean_sha256=digest(clean),
    )


def read_pairs(path):
    pairs = {}
    for line in path.read_text(errors="replace").splitlines():
        m = LABEL.match(line)
        if not m:
            continue
        side, key, page, anchor = m.groups()
        side = {"ex": "exercise", "sol": "solution"}[side]
        pair = pairs.setdefault(key, {})
        require(side + "_page" not in pair, "Duplicate label", key, side)
        pair[side + "_page"] = page
        pair[side + "_anchor"] = anchor
    return pairs


def check_pairs(doc, nav, pairs, chapters):
    expected = {f"exercise.{n}.{i}" for n in chapters for i in range(1, 16)}
    require(
        len(pairs) == len(expected) and {r["exercise_anchor"] for r in pairs.values()} == expected,
        "Incomplete or repeated exercise labels",
        len(pairs),
        len(expected),
    )
    require(
        len({r["solution_anchor"] for r in pairs.values()}) == len(expected),
        "Solutions share destinations",
    )
    for key, r in pairs.items():
        for side, other in [("exercise", "solution"), ("solution", "exercise")]:
            src = nav["names"][r[side + "_anchor"]]["page"]
            target = r[other + "_anchor"]
            require(doc[src].get_label() == r[side + "_page"], "Label/folio mismatch", key, side)
            found = [l for l in nav["links"][src] if l.get("nameddest") == target]
            require(
                len(found) == 1 and found[0]["page"] == nav["names"][target]["page"],
                "Broken exercise/solution link",
                key,
                side,
                other,
            )
    return len(pairs)


def chapter_map(doc, count):
    toc = doc.get_toc()
    top = [p - 1 for level, title, p in toc if level == 1]
    end = next(p - 1 for level, title, p in toc if title == "Exercise solutions")
    chapters = [n for n in top if n < end and re.match(r"CHAPTER\s+\d+", doc[n].get_text())]
    require(len(chapters) == count, "Chapter count", len(chapters))
    solutions = [
        next(p - 1 for _, t, p in toc if t == f"Chapter {n} solutions") for n in range(1, count + 1)
    ]
    refs = next(p - 1 for _, t, p in toc if t == "References")
    require(
        solutions == sorted(solutions) and end <= solutions[0] < solutions[-1] < refs,
        "Appendix order",
    )
    sections = [(t, p) for level, t, p in toc if level == 2 and p - 1 < end]
    require(len(sections) == count * 6, "Section count", len(sections))
    for i, a in enumerate(chapters):
        require(
            doc[a].get_text().splitlines()[0].strip() == f"CHAPTER {i + 1}",
            "Chapter order",
            i + 1,
            a,
        )
        b = (chapters + [end])[i + 1]
        require(sum(a <= p - 1 < b for _, p in sections) == 6, "Wrong number of sections", i + 1)
    return {
        i + 1: (a, b, c, d)
        for i, (a, b, c, d) in enumerate(
            zip(chapters, chapters[1:] + [end], solutions, solutions[1:] + [refs])
        )
    }


def check_guide(doc):
    require(len(doc) == 26 and len(doc.get_toc()) == 26, "Expected 26 diagram pairs")
    figs = []
    for n, (p, (level, title, page)) in enumerate(zip(doc, doc.get_toc()), 1):
        txt = p.get_text()
        found = re.findall(r"Figure (\S+)\.", txt)
        require(
            len(found) == 2
            and level == 1
            and page == n
            and "C029" in txt
            and f"{n:02d}/26" in "".join(txt.split())
            and "Check your reasoning." in txt,
            "Gallery page",
            n,
            title,
            found,
        )
        figs.extend(found)
    require(figs == GALLERY, "Gallery figure order", figs)
    return len(figs)


def check_index(doc, nav, regions):
    start = next(p - 1 for _, title, p in doc.get_toc() if title == "Figures and tables")
    refs = {
        link.get("nameddest", "") for links in nav["links"][start : regions[1][0]] for link in links
    }
    counts = {}
    for kind, total in (("figure", 256), ("table", 79)):
        expected = {n for n in nav["names"] if n.startswith(kind + ".caption.")}
        require(
            len(expected) == total and expected <= refs,
            "Visual index",
            kind,
            len(expected),
            sorted(expected - refs),
        )
        counts[kind] = len(expected)
    # PDF coordinates start at the bottom, while text boxes start at the top.
    distances = {}
    for _, title, number, item in doc.get_toc(simple=False):
        key = item.get("nameddest", "")
        if not re.fullmatch(r"section\.\d+\.\d+", key):
            continue
        page = doc[number - 1]
        anchor = (fitz.Point(item["to"]) * page.transformation_matrix).y
        hits = page.search_for(title)
        require(hits, "Missing numbered heading", key, title)
        distances[key] = abs(anchor - hits[0].y0)
        require(distances[key] < 20, "Bookmark displaced from heading", key, distances[key])
    require(len(distances) == 72, "Numbered section destinations")
    return dict(
        counts,
        section_1_4_page=nav["names"]["section.1.4"]["page"] + 1,
        anchors_checked=len(distances),
        max_heading_offset_pt=max(distances.values()),
    )


def audit(out: Path, repeat: Path | None = None):
    report = {}
    for stem in ("main", "schematics"):
        file = out / (stem + ".pdf")
        with fitz.open(file) as doc:
            nav = navigation(doc)
            check_log(file.with_suffix(".log"))
            report[stem] = dict(pages=len(doc), sha256=digest(file), links=dict(nav["counts"]))
            if stem == "main":
                check_log(file.with_suffix(".blg"))
                require("C029" in doc[0].get_text(), "Wrong cover edition")
                regions = chapter_map(doc, 12)
                pairs = read_pairs(out / "main.aux")
                report["exercise_pairs"] = check_pairs(doc, nav, pairs, range(1, 13))
                report["index"] = check_index(doc, nav, regions)
                report["sections"] = 72
                report["chapter_ranges"] = {
                    n: [doc[i].get_label() for i in (a, b - 1, c, d - 1)]
                    for n, (a, b, c, d) in regions.items()
                }
                bib = (out / "main.bbl").read_text()
                report["references"] = len(re.findall(r"^\\bibitem", bib, re.M))
                require(report["references"] == 13, "Bibliography")
                if repeat:
                    require(pairs == read_pairs(repeat / "main.aux"), "Exercise anchors changed")
            else:
                report["guide_figures"] = check_guide(doc)
            if repeat:
                require(repeat.resolve() != out.resolve(), "Use independent builds")
                report[stem] = compare(file, repeat / file.name, doc, nav)
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("repeat", nargs="?", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.build, args.repeat), indent=2))
