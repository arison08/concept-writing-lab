#!/usr/bin/env bash
# Re-render handbook chapters (NN-*.html) to PDFs next to them with LibreOffice,
# the tool that produced Understanding-Our-Detector-Study-Guide-Updated.pdf.
#   bash notes/handbook/build.sh            # all chapters
#   bash notes/handbook/build.sh 02-*.html  # one chapter
# Headless Brave 158 on this machine ignores --print-to-pdf, so it is not used.
# LibreOffice sizes table columns poorly, so each chapter is first copied to a temporary
# file in this folder (relative links keep working) with width="%" added to the first row
# of every table, sized from cell contents. The HTML sources are not modified.
set -euo pipefail
cd "$(dirname "$0")"
PROFILE="$(mktemp -d)"
trap 'rm -rf "${PROFILE:?}"; rm -f ./.build-*.html ./.build-*.pdf' EXIT
files=("$@")
[ ${#files[@]} -eq 0 ] && files=([0-9][0-9]-*.html)
for html in "${files[@]}"; do
  tmp=".build-${html}"
  python3 -I - "$html" "$tmp" <<'PY'
import html as h, re, sys
src = open(sys.argv[1], encoding="utf-8").read()
cell_re = re.compile(r"<(t[hd])([^>]*)>(.*?)</t[hd]>", re.S)
def widths(table):
    rows = [cell_re.findall(r) for r in re.findall(r"<tr[^>]*>(.*?)</tr>", table, re.S)]
    rows = [r for r in rows if r and not any("colspan" in a for _, a, _ in r)]
    if not rows:
        return table
    n = max(len(r) for r in rows)
    need = [6.0] * n
    for r in rows:
        for i, (_, _, body) in enumerate(r):
            text = h.unescape(re.sub(r"<[^>]+>", "", body)).strip()
            longest = max((len(w) for w in text.split()), default=0)
            need[i] = max(need[i], longest * 1.3 + 3, min(len(text), 34) * 0.8)
    pct = [round(100 * x / sum(need)) for x in need]
    first = re.search(r"<tr[^>]*>(.*?)</tr>", table, re.S)
    k = iter(pct)
    row = cell_re.sub(lambda m: f'<{m.group(1)}{m.group(2)} width="{next(k, 10)}%">{m.group(3)}</{m.group(1)}>', first.group(1))
    table = table[: first.start(1)] + row + table[first.end(1):]
    return re.sub(r"<table(?![^>]*width)", '<table width="100%"', table, count=1)
out = re.sub(r"<table[^>]*>.*?</table>", lambda m: widths(m.group(0)), src, flags=re.S)
open(sys.argv[2], "w", encoding="utf-8").write(out)
PY
  soffice -env:UserInstallation="file://$PROFILE" --headless \
    --convert-to pdf:writer_web_pdf_Export --outdir "$PWD" "$tmp" >/dev/null 2>&1
  mv -f ".build-${html%.html}.pdf" "${html%.html}.pdf"
  echo "wrote ${html%.html}.pdf"
done
