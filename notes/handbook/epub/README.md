# Building "How a Detector Decides" (EPUB 3)

```fish
cd ~/Repos/wsp-replication
python3 notes/handbook/build_epub.py
```

This writes `notes/handbook/how-a-detector-decides.epub` and re-renders `notes/handbook/how-a-detector-decides-cover.png` from its SVG source. The script never modifies the handbook chapters or their PDFs.

## Dependencies

| Need | Used for | Check |
|---|---|---|
| Python 3.9+ | the build script | `python3 --version` |
| lxml | parsing the handbook HTML and writing XHTML | `python3 -c "import lxml"` |
| rsvg-convert (librsvg) | cover and Figure 2.1 PNGs | `rsvg-convert --version` |
| EPUBCheck + Java (optional) | official validation | `epubcheck --version`, or set `EPUBCHECK_JAR=/path/to/epubcheck.jar` |

Pass `--epubcheck /path/to/epubcheck.jar` to validate in the same run. Pass `--unpack DIR` to also write the expanded book for previewing in a browser. Set `SOURCE_DATE_EPOCH` for byte-identical rebuilds.

## Sources

| File | Role |
|---|---|
| `../00-start-here.html` … `../04-*.html` | Main text. Edit these to change the handbook and the book together. |
| `about.html`, `05-background-and-earlier-tests.html`, `A-exercises.html` … `E-handoff.html` | Book-only chapters and appendices |
| `insert-fig-2-1.html`, `insert-table-3-cancellation.html` | Book-only blocks, inserted after §2.6's "Read the first row." paragraph and after §3.8's list |
| `epub.css` | Interior style. Wide tables become stacked cards below 36em. |
| `figures/fig-2-1-width-reversal.svg` | Figure 2.1 source |
| `../how-a-detector-decides-cover.svg` | Cover source |

## What the build does

- Drops each chapter's navigation line, since the EPUB contents replace it.
- Gives every section heading a stable id: `s2-6` for "2.6 …", `ch1-calc` and `ch1-qa` for the recurring blocks, and `start-…` for Start Here.
- Keeps links between chapters and to papers clickable.
- Rewrites links to local repository files as repository-relative paths in monospace, because the book does not contain them.
- Copies the Start Here split ledger into Appendix C.
- Runs these checks before writing the book:
  - every XHTML file is well-formed
  - every internal link and id resolves
  - every image has alt text
  - the manifest matches the files
  - every number in the five handbook chapters survives conversion
  - evidence labels, formula blocks, and tables are not lost
