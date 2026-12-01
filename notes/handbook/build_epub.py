#!/usr/bin/env python3
"""Build notes/handbook/how-a-detector-decides.epub (EPUB 3, reflowable).

Sources (the editable source of truth; this script never modifies them):
  notes/handbook/00-start-here.html … 04-*.html     main text (the handbook chapters)
  notes/handbook/epub/*.html                         book-only material: about, chapter 5,
                                                     appendices A–D, handoff, and two inserts
  notes/handbook/epub/epub.css                       interior style
  notes/handbook/epub/figures/*.svg                  figure sources
  notes/handbook/how-a-detector-decides-cover.svg    cover source

Outputs:
  notes/handbook/how-a-detector-decides.epub
  notes/handbook/how-a-detector-decides-cover.png    standalone cover (1600 x 2560), also embedded

Usage (from anywhere):
  python3 notes/handbook/build_epub.py                 build and run the built-in checks
  python3 notes/handbook/build_epub.py --unpack DIR    also write the expanded book to DIR for preview
  python3 notes/handbook/build_epub.py --epubcheck /path/to/epubcheck.jar

Dependencies: Python 3.9+, lxml, and rsvg-convert (librsvg) for the cover and figure PNGs.
EPUBCheck is optional: put `epubcheck` on PATH, set EPUBCHECK_JAR, or pass --epubcheck (needs Java).
Set SOURCE_DATE_EPOCH for a byte-reproducible archive timestamp.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
import zipfile
from copy import deepcopy
from pathlib import Path

from lxml import etree
from lxml import html as lhtml

HERE = Path(__file__).resolve().parent          # notes/handbook
REPO = HERE.parents[1]                          # repository root
SRC = HERE / "epub"
OUT = HERE / "how-a-detector-decides.epub"
COVER_SVG = HERE / "how-a-detector-decides-cover.svg"
COVER_PNG = HERE / "how-a-detector-decides-cover.png"

TITLE = "How a Detector Decides"
SUBTITLE = "A Practical Guide to Tracing, Testing, and Editing SSDLite"
AUTHOR = "Aryan Sinha"
BUILD_DATE = "2026-11-30"
BOOK_UUID = uuid.uuid5(uuid.NAMESPACE_URL, "wsp-replication/notes/handbook/how-a-detector-decides")

# (source, output file, key, nav label, epub:type)
DOCS = [
    (SRC / "about.html", "about.xhtml", "about", "About this edition", "preface"),
    (HERE / "00-start-here.html", "00-start-here.xhtml", "start", "Start here", "chapter"),
    (HERE / "01-how-ssdlite-makes-a-detection.html", "01-detection.xhtml", "ch1", None, "chapter"),
    (HERE / "02-tracing-channel-229.html", "02-channel-229.xhtml", "ch2", None, "chapter"),
    (HERE / "03-testing-the-explanation.html", "03-testing.xhtml", "ch3", None, "chapter"),
    (HERE / "04-why-oracle-recovery-did-not-become-a-repair.html", "04-oracle-to-repair.xhtml", "ch4", None, "chapter"),
    (SRC / "05-background-and-earlier-tests.html", "05-background.xhtml", "ch5", "5. Background, methods, and earlier tests", "chapter"),
    (SRC / "A-exercises.html", "A-exercises.xhtml", "appA", "Appendix A. Worked exercises and answers", "appendix"),
    (SRC / "B-glossary.html", "B-glossary.xhtml", "appB", "Appendix B. Glossary", "glossary"),
    (SRC / "C-ledger.html", "C-ledger.xhtml", "appC", "Appendix C. Split ledger and kinds of evidence", "appendix"),
    (SRC / "D-reading-map.html", "D-reading-map.xhtml", "appD", "Appendix D. Reading map", "appendix"),
    (SRC / "E-handoff.html", "E-handoff.xhtml", "handoff", "Research handoff", "afterword"),
]
HANDBOOK_KEYS = {"start", "ch1", "ch2", "ch3", "ch4"}
INSERTS = {
    "ch2": (SRC / "insert-fig-2-1.html", "after_paragraph", "Read the first row."),
    "ch3": (SRC / "insert-table-3-cancellation.html", "after_list_in_section", "s3-8"),
}
FIGURES = [SRC / "figures" / "fig-2-1-width-reversal.svg"]
LABEL_CLASSES = {"smoke", "disc", "tune", "valid", "fresh", "posthoc", "derived", "sealed"}

SRCMAP = {d[0].resolve(): d[1] for d in DOCS}

XHTML_HEAD = """<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="en" xml:lang="en">
<head>
<meta charset="utf-8"/>
<title>{title}</title>
<link rel="stylesheet" type="text/css" href="../css/epub.css"/>
</head>
"""


def esc(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:48].strip("-") or "section"


def text_of(el) -> str:
    return re.sub(r"\s+", " ", el.text_content()).strip()


def body_of(path: Path):
    tree = lhtml.parse(str(path))
    return tree.getroot().find("body")


def insert_after(ref, new):
    """Insert element `new` after `ref`, keeping ref's tail text in place."""
    new.tail = ref.tail
    ref.tail = None
    ref.addnext(new)


# ---------------------------------------------------------------- per-document transforms
def assign_ids(body, key: str, used: set):
    def unique(i):
        base, n = i, 2
        while i in used:
            i = f"{base}-{n}"
            n += 1
        used.add(i)
        return i

    for el in body.iter("h2", "h3"):
        if el.get("id"):
            used.add(el.get("id"))
            continue
        t = text_of(el)
        m = re.match(r"^(\d+)\.(\d+)\b", t)
        parent_cls = (el.getparent().get("class") or "").split()
        block = next((c for c in ("calc", "qa", "gap", "links", "next") if c in parent_cls), None)
        if el.tag == "h2" and m:
            el.set("id", unique(f"s{m.group(1)}-{m.group(2)}"))
        elif block:
            el.set("id", unique(f"{key}-{block}"))
        else:
            el.set("id", unique(f"{key}-{slug(t)}"))


def style_h1(body, key: str):
    h1 = body.find(".//h1")
    if h1 is None:
        return None
    num = h1.get("data-num")
    title = text_of(h1)
    if num is None:
        m = re.match(r"^(\d+)\.\s+(.*)$", title)
        if m:
            num, title = f"Chapter {m.group(1)}", m.group(2)
        elif key == "start":
            num = "Start here"
    for attr in ("data-num",):
        h1.attrib.pop(attr, None)
    if num:
        for c in list(h1):
            h1.remove(c)
        h1.text = None
        span = etree.SubElement(h1, "span")
        span.set("class", "num")
        span.text = num
        span.tail = title
    h1.set("id", f"{key}-title")
    return title


def apply_insert(body, key: str):
    if key not in INSERTS:
        return
    src, mode, target = INSERTS[key]
    frag = [deepcopy(e) for e in body_of(src) if isinstance(e.tag, str)]
    if mode == "after_paragraph":
        ref = next((p for p in body.iter("p") if text_of(p).startswith(target)), None)
    else:
        h = next((h for h in body.iter("h2") if h.get("id") == target), None)
        ref = None
        if h is not None:
            for sib in h.itersiblings():
                if sib.tag == "h2":
                    break
                if sib.tag == "ul":
                    ref = sib
                    break
    if ref is None:
        raise SystemExit(f"insert target not found for {key}: {target}")
    for el in reversed(frag):
        insert_after(ref, el)
    # Image paths in inserts point at epub/figures/*.png; map them into the book.
    for img in body.iter("img"):
        s = img.get("src", "")
        if s.startswith("figures/"):
            img.set("src", "../images/" + Path(s).name)


def rewrite_links(body, base: Path, stats: collections.Counter):
    for a in list(body.iter("a")):
        href = a.get("href")
        if not href:
            continue
        if re.match(r"^(https?|mailto):", href):
            stats["external"] += 1
            continue
        if href.startswith("#"):
            stats["internal"] += 1
            continue
        path, _, frag = href.partition("#")
        target = (base / path).resolve()
        if target in SRCMAP:
            a.set("href", SRCMAP[target] + (f"#{frag}" if frag else ""))
            if text_of(a) == "HTML":
                for c in list(a):
                    a.remove(c)
                a.text = "Open chapter"
            stats["internal"] += 1
            continue
        try:
            rel = target.relative_to(REPO).as_posix()
        except ValueError:
            rel = href
        if path.endswith("/") and not rel.endswith("/"):
            rel += "/"
        label = text_of(a)
        span = etree.Element("span")
        span.set("class", "ref")
        code = etree.Element("code")
        code.set("class", "path")
        code.text = rel
        inner = label[1:-1] if label.startswith("[") and label.endswith("]") else None
        if label in (rel, Path(rel).name, "PDF") or (inner and inner in (rel, Path(rel).name)):
            span.append(code)
        elif inner is not None:
            span.text = f"[{inner}: "
            span.append(code)
            code.tail = "]"
        else:
            span.text = f"{label} ("
            span.append(code)
            code.tail = ")"
        span.tail = a.tail
        a.getparent().replace(a, span)
        stats["local_path"] += 1


def clean_tables(body):
    for el in body.iter("table", "th", "td", "col"):
        for attr in ("border", "cellpadding", "cellspacing", "width", "nowrap"):
            el.attrib.pop(attr, None)
    for tb in list(body.iter("table")):
        first = tb.find(".//tr")
        ncols = len([c for c in first if c.tag in ("th", "td")]) if first is not None else 0
        if ncols >= 5 and "wide" not in (tb.get("class") or ""):
            tb.set("class", ((tb.get("class") or "") + " wide").strip())
        parent = tb.getparent()
        if parent.tag == "div" and "table-wrap" in (parent.get("class") or ""):
            continue
        wrap = etree.Element("div")
        wrap.set("class", "table-wrap")
        wrap.tail = tb.tail
        tb.tail = None
        parent.replace(tb, wrap)
        wrap.append(tb)


def tidy_pre(body):
    # HTML ignores a newline right after <pre>; XML keeps it, so drop it explicitly.
    for pre in body.iter("pre"):
        if pre.text and pre.text.startswith("\n"):
            pre.text = pre.text[1:]


def label_wide_tables(body):
    """Copy header text into data-label so narrow screens can show wide tables as cards."""
    for tb in body.iter("table"):
        if "wide" not in (tb.get("class") or "").split():
            continue
        rows = tb.findall(".//tr")
        if not rows or not all(c.tag == "th" for c in rows[0] if isinstance(c.tag, str)):
            continue
        heads = [text_of(c) for c in rows[0] if isinstance(c.tag, str)]
        rows[0].set("class", ((rows[0].get("class") or "") + " head").strip())
        for r in rows[1:]:
            cells = [c for c in r if isinstance(c.tag, str)]
            for i, c in enumerate(cells):
                if i < len(heads) and not c.get("colspan"):
                    c.set("data-label", heads[i])


def drop_nav(body):
    for p in list(body.iter("p")):
        if "nav" in (p.get("class") or "").split():
            p.getparent().remove(p)


def inner_xml(body) -> str:
    parts = [esc(body.text or "")]
    for child in body:
        parts.append(etree.tostring(child, method="xml", encoding="unicode", with_tail=True))
    return "".join(parts)


# ---------------------------------------------------------------- checks helpers
NUM_RE = re.compile(r"[−+-]?\d[\d,]*(?:\.\d+)?(?:\s?×\s?10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)?")


def numbers(text: str) -> collections.Counter:
    return collections.Counter(n.replace(",", "").replace("−", "-").replace("+", "").lstrip("-") for n in NUM_RE.findall(text))


def count_labels(body) -> int:
    return sum(1 for el in body.iter("span") if set((el.get("class") or "").split()) & LABEL_CLASSES)


# ---------------------------------------------------------------- generated pages
def cover_xhtml() -> str:
    return XHTML_HEAD.format(title="Cover") + f"""<body class="cover">
<section epub:type="cover" id="cover">
<div class="cover-wrap"><img src="../images/cover.png" alt="Cover of {esc(TITLE)}: {esc(SUBTITLE)}, by {esc(AUTHOR)}. A tall anchor box on a navy feature-map grid, with an amber path and a teal path converging on it."/></div>
</section>
</body>
</html>
"""


def titlepage_xhtml() -> str:
    return XHTML_HEAD.format(title=esc(TITLE)) + f"""<body>
<section epub:type="titlepage" id="titlepage">
<div class="titlepage">
<h1>{esc(TITLE)}</h1>
<p class="subtitle">{esc(SUBTITLE)}</p>
<p class="author">{esc(AUTHOR)}</p>
<p class="edition">Built {BUILD_DATE} from the SSDLite research handbook in the wsp-replication repository (<code class="path">notes/handbook/</code>).<br/>Evaluation slice [4000:5000] sealed.</p>
</div>
</section>
</body>
</html>
"""


def nav_xhtml(entries) -> str:
    items = []
    for fname, label, subs in entries:
        sub = ""
        if subs:
            sub = "\n<ol>" + "".join(f'\n<li><a href="{fname}#{i}">{esc(t)}</a></li>' for i, t in subs) + "\n</ol>"
        items.append(f'<li><a href="{fname}">{esc(label)}</a>{sub}</li>')
    toc = "\n".join(items)
    return XHTML_HEAD.format(title="Contents") + f"""<body>
<nav epub:type="toc" id="toc">
<h1>Contents</h1>
<ol>
<li><a href="titlepage.xhtml">Title page</a></li>
{toc}
</ol>
</nav>
<nav epub:type="landmarks" id="landmarks" hidden="">
<h2>Landmarks</h2>
<ol>
<li><a epub:type="cover" href="cover.xhtml">Cover</a></li>
<li><a epub:type="toc" href="nav.xhtml">Contents</a></li>
<li><a epub:type="bodymatter" href="00-start-here.xhtml">Start here</a></li>
<li><a epub:type="glossary" href="B-glossary.xhtml">Glossary</a></li>
</ol>
</nav>
</body>
</html>
"""


def ncx(entries) -> str:
    pts, n = [], 0

    def point(label, src, children=""):
        nonlocal n
        n += 1
        return (f'<navPoint id="np{n}" playOrder="{n}"><navLabel><text>{esc(label)}</text></navLabel>'
                f'<content src="text/{src}"/>{children}</navPoint>')

    pts.append(point("Title page", "titlepage.xhtml"))
    for fname, label, subs in entries:
        head = point(label, fname)
        if subs:
            kids = "".join(point(t, f"{fname}#{i}") for i, t in subs)
            head = head[: -len("</navPoint>")] + kids + "</navPoint>"
        pts.append(head)
    return f"""<?xml version="1.0" encoding="utf-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
<head><meta name="dtb:uid" content="urn:uuid:{BOOK_UUID}"/><meta name="dtb:depth" content="2"/></head>
<docTitle><text>{esc(TITLE)}</text></docTitle>
<navMap>{''.join(pts)}</navMap>
</ncx>
"""


def opf(manifest, spine, modified: str) -> str:
    items = "\n".join(
        f'<item id="{i}" href="{h}" media-type="{m}"' + (f' properties="{p}"' if p else "") + "/>"
        for i, h, m, p in manifest)
    refs = "\n".join(f'<itemref idref="{i}"' + ("" if lin else ' linear="no"') + "/>" for i, lin in spine)
    return f"""<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="bookid" xml:lang="en">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:identifier id="bookid">urn:uuid:{BOOK_UUID}</dc:identifier>
<dc:title id="title">{esc(TITLE)}</dc:title>
<meta refines="#title" property="title-type">main</meta>
<dc:title id="subtitle">{esc(SUBTITLE)}</dc:title>
<meta refines="#subtitle" property="title-type">subtitle</meta>
<dc:creator id="author">{esc(AUTHOR)}</dc:creator>
<meta refines="#author" property="role" scheme="marc:relators">aut</meta>
<meta refines="#author" property="file-as">Sinha, Aryan</meta>
<dc:language>en</dc:language>
<dc:date>{BUILD_DATE}</dc:date>
<dc:subject>Object detection</dc:subject>
<dc:subject>Mechanistic interpretability</dc:subject>
<dc:description>A study and resume guide to tracing, testing, and editing the SSDLite320 MobileNetV3 detector, built from the wsp-replication research handbook.</dc:description>
<meta property="dcterms:modified">{modified}</meta>
<meta name="cover" content="cover-image"/>
</metadata>
<manifest>
{items}
</manifest>
<spine toc="ncx">
{refs}
</spine>
</package>
"""


# ---------------------------------------------------------------- main build
def render_png(svg: Path, png: Path, width: int, height: int | None = None):
    if not shutil.which("rsvg-convert"):
        raise SystemExit("rsvg-convert (librsvg) is required to render the cover and figures")
    cmd = ["rsvg-convert", "-w", str(width)] + (["-h", str(height)] if height else []) + [str(svg), "-o", str(png)]
    subprocess.run(cmd, check=True)


def build(args) -> int:
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    now = dt.datetime.fromtimestamp(int(epoch), dt.timezone.utc) if epoch else dt.datetime.now(dt.timezone.utc)
    modified = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    zip_time = now.timetuple()[:6]

    render_png(COVER_SVG, COVER_PNG, 1600, 2560)
    tmp = Path(tempfile.mkdtemp(prefix="epub-build-"))
    try:
        figs = []
        for svg in FIGURES:
            png = tmp / (svg.stem + ".png")
            render_png(svg, png, 1520)
            figs.append(png)

        used_ids: set = set()
        processed, stats, report = {}, collections.Counter(), []
        nav_entries = []
        for src, fname, key, label, etype in DOCS:
            body = body_of(src)
            drop_nav(body)  # the chapter navigation line is replaced by the EPUB contents
            src_text = text_of(body)
            src_labels = count_labels(body)
            src_pre, src_tables = len(list(body.iter("pre"))), len(list(body.iter("table")))
            assign_ids(body, key, used_ids)
            title = style_h1(body, key) or label
            apply_insert(body, key)
            rewrite_links(body, src.parent, stats)
            clean_tables(body)
            label_wide_tables(body)
            tidy_pre(body)
            processed[key] = (body, fname, title, etype)
            nav_label = label or text_of(lhtml.parse(str(src)).getroot().find(".//h1"))
            subs = [(h.get("id"), text_of(h)) for h in body.iter("h2")]
            nav_entries.append((fname, nav_label, subs))
            if key in HANDBOOK_KEYS:
                report.append((key, src_text, src_labels, src_pre, src_tables))

        # Copy the Start Here split ledger into Appendix C (already link-processed).
        start_body = processed["start"][0]
        h = next(h for h in start_body.iter("h2") if h.get("id") == "start-split-ledger")
        ledger = next(s for s in h.itersiblings() if s.tag == "div" and "table-wrap" in (s.get("class") or ""))
        c_body = processed["appC"][0]
        holder = next(e for e in c_body.iter("div") if e.get("id") == "ledger-from-start-here")
        copy = deepcopy(ledger)
        copy.tail = holder.tail
        holder.getparent().replace(holder, copy)

        # Write XHTML.
        files = {}
        for key, (body, fname, title, etype) in processed.items():
            doc = XHTML_HEAD.format(title=esc(title)) + f'<body>\n<section epub:type="{etype}" id="sec-{key}">\n' \
                + inner_xml(body) + "\n</section>\n</body>\n</html>\n"
            files[f"EPUB/text/{fname}"] = doc
        files["EPUB/text/cover.xhtml"] = cover_xhtml()
        files["EPUB/text/titlepage.xhtml"] = titlepage_xhtml()
        files["EPUB/text/nav.xhtml"] = nav_xhtml(nav_entries)
        files["EPUB/toc.ncx"] = ncx(nav_entries)
        files["EPUB/css/epub.css"] = (SRC / "epub.css").read_text(encoding="utf-8")
        binaries = {"EPUB/images/cover.png": COVER_PNG.read_bytes()}
        for png in figs:
            binaries[f"EPUB/images/{png.name}"] = png.read_bytes()

        manifest = [
            ("ncx", "toc.ncx", "application/x-dtbncx+xml", None),
            ("css", "css/epub.css", "text/css", None),
            ("cover-image", "images/cover.png", "image/png", "cover-image"),
        ] + [(f"img-{Path(p).stem}", p[5:], "image/png", None) for p in binaries if "cover.png" not in p]
        spine = []
        order = ["cover.xhtml", "titlepage.xhtml", "nav.xhtml"] + [d[1] for d in DOCS]
        for fname in order:
            iid = "x-" + Path(fname).stem
            props = "nav" if fname == "nav.xhtml" else None
            manifest.append((iid, f"text/{fname}", "application/xhtml+xml", props))
            spine.append((iid, True))
        files["EPUB/package.opf"] = opf(manifest, spine, modified)
        files["META-INF/container.xml"] = ("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n"
            "<container version=\"1.0\" xmlns=\"urn:oasis:names:tc:opendocument:xmlns:container\">\n"
            "<rootfiles><rootfile full-path=\"EPUB/package.opf\" media-type=\"application/oebps-package+xml\"/></rootfiles>\n"
            "</container>\n")

        problems = check(files, binaries, report, processed, stats) if not args.no_check else []

        with zipfile.ZipFile(OUT, "w") as z:
            info = zipfile.ZipInfo("mimetype", zip_time)
            info.compress_type = zipfile.ZIP_STORED
            z.writestr(info, "application/epub+zip")
            for name in sorted(files):
                zi = zipfile.ZipInfo(name, zip_time)
                zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, files[name].encode("utf-8"))
            for name in sorted(binaries):
                zi = zipfile.ZipInfo(name, zip_time)
                zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, binaries[name])
        print(f"wrote {OUT.relative_to(REPO)} ({OUT.stat().st_size / 1024:.0f} KiB)")
        print(f"wrote {COVER_PNG.relative_to(REPO)}")
        print(f"links: {stats['internal']} internal, {stats['external']} external, {stats['local_path']} converted to repository paths")

        if args.unpack:
            dest = Path(args.unpack)
            if dest.exists() and any(dest.iterdir()):
                raise SystemExit(f"--unpack target {dest} is not empty")
            with zipfile.ZipFile(OUT) as z:
                z.extractall(dest)
            print(f"unpacked to {dest}")

        rc = 0
        if problems:
            print("\nCHECK PROBLEMS:")
            for p in problems:
                print("  -", p)
            rc = 1
        elif not args.no_check:
            print("built-in checks: all passed")
        rc |= run_epubcheck(args.epubcheck)
        return rc
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check(files, binaries, report, processed, stats) -> list[str]:
    problems = []
    ids_by_file, parsed = {}, {}
    for name, content in files.items():
        if name.endswith((".xhtml", ".opf", ".ncx", ".xml")):
            try:
                root = etree.fromstring(content.encode("utf-8"))
            except etree.XMLSyntaxError as e:
                problems.append(f"{name}: not well-formed XML: {e}")
                continue
            parsed[name] = root
            if name.endswith(".xhtml"):
                ids = root.xpath("//@id")
                dup = [i for i, c in collections.Counter(ids).items() if c > 1]
                if dup:
                    problems.append(f"{name}: duplicate ids {dup[:5]}")
                ids_by_file[Path(name).name] = set(ids)
    ns = {"x": "http://www.w3.org/1999/xhtml"}
    for name, root in parsed.items():
        if not name.endswith(".xhtml"):
            continue
        for a in root.xpath("//x:a[@href]", namespaces=ns):
            href = a.get("href")
            if re.match(r"^(https?|mailto):", href):
                continue
            path, _, frag = href.partition("#")
            target = path or Path(name).name
            if target not in ids_by_file:
                problems.append(f"{name}: link to missing file {href}")
            elif frag and frag not in ids_by_file[target]:
                problems.append(f"{name}: link to missing id {href}")
        for img in root.xpath("//x:img", namespaces=ns):
            src = "EPUB/" + os.path.normpath(os.path.join("text", img.get("src")))
            if src not in binaries:
                problems.append(f"{name}: missing image {img.get('src')}")
            if not img.get("alt"):
                problems.append(f"{name}: image without alt text")
    # Manifest completeness.
    opf_root = parsed["EPUB/package.opf"]
    hrefs = {"EPUB/" + i.get("href") for i in opf_root.iter("{http://www.idpf.org/2007/opf}item")}
    present = {n for n in list(files) + list(binaries) if n.startswith("EPUB/") and n != "EPUB/package.opf"}
    if hrefs != present:
        problems.append(f"manifest mismatch: missing {sorted(present - hrefs)}, extra {sorted(hrefs - present)}")
    # Content preservation for the handbook chapters.
    print("\nhandbook content preserved (source → book):")
    for key, src_text, src_labels, src_pre, src_tables in report:
        body = processed[key][0]
        out_text = text_of(body)
        missing = numbers(src_text) - numbers(out_text)
        labels, pre, tables = count_labels(body), len(list(body.iter("pre"))), len(list(body.iter("table")))
        print(f"  {key:6s} numbers {sum(numbers(src_text).values()):4d} (missing {sum(missing.values())}), "
              f"labels {src_labels}→{labels}, formula blocks {src_pre}→{pre}, tables {src_tables}→{tables}")
        if missing:
            problems.append(f"{key}: numbers lost in conversion: {dict(missing)}")
        if labels < src_labels or pre < src_pre or tables < src_tables:
            problems.append(f"{key}: labels, formula blocks, or tables lost")
    leftovers = [n for n, c in files.items() if n.endswith(".xhtml") and re.search(r'href="(?!https?:)[^"]*\.(md|py|json|pdf|html)(#[^"]*)?"', c)]
    if leftovers:
        problems.append(f"local-file hrefs left in {leftovers}")
    if "sealed" not in " ".join(files.values()):
        problems.append("sealed-slice label missing")
    return problems


def run_epubcheck(explicit: str | None) -> int:
    jar = explicit or os.environ.get("EPUBCHECK_JAR")
    if jar:
        cmd = ["java", "-jar", jar, str(OUT)]
    elif shutil.which("epubcheck"):
        cmd = ["epubcheck", str(OUT)]
    else:
        print("EPUBCheck: not available (install it, set EPUBCHECK_JAR, or pass --epubcheck); skipped")
        return 0
    print("running:", " ".join(cmd))
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--unpack", help="also extract the finished book into this (empty) directory for preview")
    ap.add_argument("--epubcheck", help="path to epubcheck.jar")
    ap.add_argument("--no-check", action="store_true", help="skip the built-in integrity checks")
    sys.exit(build(ap.parse_args()))
