"""Extract one SAIM chapter with its answers, original folios and navigation.

Run python scripts/chapter_excerpt.py path/to/main.pdf 12. Citations link
directly to the URLs embedded in the book's bibliography. Links to a
different chapter open the original book by relative path. Keep the
original PDF in place when following those links.
"""

import argparse
from collections import Counter
import os
from pathlib import Path

import pymupdf as fitz

from check_pdfs import chapter_map, point, require


def bibliography(doc):
    """Match each printed reference to its URI, including multi-line links."""
    entries = sorted(
        (
            target["page"],
            (fitz.Point(target["to"]) * doc[target["page"]].transformation_matrix).y,
            name,
        )
        for name, target in doc.resolve_names().items()
        if name.startswith("cite.")
    )
    urls = {}
    for (page, y, name), stop in zip(entries, entries[1:] + [(len(doc), 0, "")]):
        links = {
            link["uri"]
            for i in range(page, min(stop[0] + 1, len(doc)))
            for link in doc[i].get_links()
            if link["kind"] == fitz.LINK_URI and (page, y) <= (i, link["from"].y0) < stop[:2]
        }
        require(len(links) == 1, "Ambiguous or missing bibliography URL", name)
        urls[name] = links.pop()
    return urls


def remap(link, doc, pages, urls, original):
    rect = link["from"]
    if link["kind"] == fitz.LINK_URI:
        return {"kind": fitz.LINK_URI, "uri": link["uri"], "from": rect}
    if link.get("nameddest", "").startswith("cite."):
        return {"kind": fitz.LINK_URI, "from": rect, "uri": urls[link["nameddest"]]}
    page = link.get("page", -1)
    require(0 <= page < len(doc), "Unresolved link", link)
    target = point(doc, link)
    if page in pages:
        return {"kind": fitz.LINK_GOTO, "from": rect, "to": target, "page": pages[page]}
    # PyMuPDF transforms local destinations but writes remote XYZ in PDF coordinates.
    pdf_point = target * ~doc[page].transformation_matrix
    return {"kind": fitz.LINK_GOTOR, "from": rect, "file": original, "page": page, "to": pdf_point}


def excerpt(source, chapter, destination):
    relative = os.path.relpath(source, destination.parent)
    with fitz.open(source) as doc, fitz.open() as result:
        require(
            {"Exercise solutions", "References"} <= {title for _, title, _ in doc.get_toc()},
            "Expected a fully compiled SAIM reading edition",
        )
        a, b, c, d = chapter_map(doc, 12)[chapter]
        pages = {old: new for new, old in enumerate([*range(a, b), *range(c, d)])}
        urls = bibliography(doc)
        result.insert_pdf(doc, from_page=a, to_page=b - 1, links=False, final=False)
        result.insert_pdf(doc, from_page=c, to_page=d - 1, links=False)
        result.set_page_labels(
            [
                dict(startpage=pages[i], prefix="", style="D", firstpagenum=int(doc[i].get_label()))
                for i in (a, c)
            ]
        )
        result.set_metadata(
            dict(
                title=f"{doc.metadata['title']} | Chapter {chapter} and solutions",
                author=doc.metadata["author"],
            )
        )
        outline = []
        for level, title, num, target in doc.get_toc(simple=False):
            if num - 1 not in pages or title == "Exercise solutions":
                continue
            if title == f"Chapter {chapter} solutions":
                level = 1
            outline.append(
                [
                    level,
                    title,
                    pages[num - 1] + 1,
                    dict(kind=fitz.LINK_GOTO, page=pages[num - 1], to=point(doc, target)),
                ]
            )
        require(len(outline) == 8, "Expected chapter, six sections and answers")
        result.set_toc(outline)
        expected = {}
        for old, new in pages.items():
            expected[new] = [
                remap(link, doc, pages, urls, relative) for link in doc[old].get_links()
            ]
            for link in expected[new]:
                result[new].insert_link(link)
        data = result.tobytes(garbage=4, deflate=True)
        counts = Counter()
        with fitz.open(stream=data, filetype="pdf") as check:
            require(check.get_toc() == [row[:3] for row in outline], "Bookmark mismatch")
            for old, new in pages.items():
                x, y = doc[old], check[new]
                require(
                    x.get_label() == y.get_label()
                    and x.get_text() == y.get_text()
                    and x.get_pixmap().digest == y.get_pixmap().digest,
                    "Changed page",
                    old + 1,
                )
                for want, got in zip(expected[new], y.get_links(), strict=True):
                    for key in ("kind", "page", "uri", "file"):
                        require(want.get(key) == got.get(key), "Changed link", new + 1, key, got)
                    if got["kind"] == fitz.LINK_GOTO:
                        require(abs(got["to"] - want["to"]) < 0.01, "Changed destination", new + 1)
                    elif got["kind"] == fitz.LINK_GOTOR:
                        # get_links() reports (0, 0) for an external PDF destination.
                        xyz = check.xref_get_key(got["xref"], "A/D")[1].split("/XYZ")[1].split()
                        actual = fitz.Point(float(xyz[0]), float(xyz[1]))
                        require(abs(actual - want["to"]) < 0.01, "Changed remote target", new + 1)
                    counts[got["kind"]] += 1
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as output:
        output.write(data)
    print(
        f"{destination} — {len(pages)} pages, {len(outline)} bookmarks, "
        f"{counts[fitz.LINK_GOTO]} internal links, {counts[fitz.LINK_URI]} web links, "
        f"{counts[fitz.LINK_GOTOR]} to the full PDF"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Compiled 12-chapter main PDF")
    parser.add_argument("chapter", type=int, choices=range(1, 13))
    parser.add_argument("--output", type=Path, help="New PDF path (default: build/excerpts/)")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parents[1] / "build/excerpts"
    dest = args.output or folder / f"{args.source.stem}_ch{args.chapter:02}.pdf"
    if dest.exists() or dest.suffix.lower() != ".pdf":
        parser.error("Choose an unused .pdf destination.")
    excerpt(args.source.resolve(), args.chapter, dest.resolve())
