"""Static HTML report for one cell explanation, plus its numbers as JSON and its maps as NPZ.

The page is self-contained (inline CSS, images as data URIs, no scripts). Every section states whether it is
exact, causal or secondary.
"""
import base64
import html
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from microscope.forward import OUTPUTS

TOP_ROWS = 30
NEG, POS = np.array([33, 102, 172]), np.array([178, 24, 43])
MEANING = {"dx": "centre shift = dx / 10 x anchor width", "dy": "centre shift = dy / 10 x anchor height",
           "dw": "width = anchor width x exp(dw / 5)", "dh": "height = anchor height x exp(dh / 5)",
           "person_logit": "person class logit (softmax over 91 classes decides the score)"}


def to_jsonable(obj):
    """Return ``obj`` with numpy values converted to JSON types."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def data_uri(img: Image.Image, fmt: str = "PNG") -> str:
    """Return a PIL image as a data URI."""
    buf = io.BytesIO()
    img.save(buf, format=fmt, **({"quality": 88} if fmt == "JPEG" else {}))
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def diverging(values: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Return RGB colours (..., 3) and blend weights (...) for signed values: blue negative, red positive."""
    v = np.nan_to_num(values / scale if scale > 0 else values * 0.0)
    v = np.clip(v, -1, 1)
    col = np.where(v[..., None] < 0, NEG, POS).astype(float)
    return col, np.abs(v) * 0.85


def overlay(image: np.ndarray, values: np.ndarray, rf: list[int] | None = None) -> tuple[str, float]:
    """Return a JPEG data URI of a signed map over the grayscale image, and the colour scale used (max |value|)."""
    scale = float(np.nanmax(np.abs(values))) if np.isfinite(values).any() else 0.0
    gray = image.mean(-1, keepdims=True).repeat(3, -1) * 0.8 + 40
    col, a = diverging(values, scale)
    out = gray * (1 - a[..., None]) + col * a[..., None]
    img = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    if rf is not None:
        ImageDraw.Draw(img).rectangle([rf[2], rf[0], rf[3], rf[1]], outline=(20, 20, 20), width=1)
    return data_uri(img, "JPEG"), scale


def boxes_image(image: np.ndarray, anchor_box: list, box: list, rf: list[int], cell_px: list[int]) -> str:
    """Return a PNG data URI with the receptive field, the cell, the anchor and the decoded box."""
    img = Image.fromarray(image)
    d = ImageDraw.Draw(img)
    d.rectangle([rf[2], rf[0], rf[3], rf[1]], outline=(255, 210, 0), width=1)
    d.rectangle(cell_px, outline=(255, 255, 255), width=2)
    d.rectangle(anchor_box, outline=(0, 200, 255), width=2)
    d.rectangle(box, outline=(255, 40, 40), width=2)
    return data_uri(img.resize((480, 480), Image.NEAREST))


def badge(ok: bool, text: str | None = None) -> str:
    """Return a pass/fail badge."""
    return f'<span class="b {"ok" if ok else "bad"}">{html.escape(text or ("pass" if ok else "FAIL"))}</span>'


def fmt(v: float) -> str:
    """Return a compact signed number."""
    return f"{v:+.4f}" if abs(v) >= 1e-3 or v == 0 else f"{v:+.2e}"


def head_table(name: str, d: dict) -> str:
    """Return the ranked channel table of one output."""
    terms = d["terms"]
    order = np.argsort(-np.abs(terms))
    big = float(np.abs(terms).max()) or 1.0
    states = {s: int((d["state"] == s).sum()) for s in ("open", "closed", "saturated")}
    sat = float(terms[d["state"] == "saturated"].sum())
    top = terms[order[:TOP_ROWS]].sum()
    rows = []
    for rank, c in enumerate(order[:TOP_ROWS], 1):
        t = terms[c]
        bar = (f'<div class="bar" style="width:{60 * abs(t) / big:.1f}px;'
               f'background:{"#b2182b" if t > 0 else "#2166ac"}"></div>')
        rows.append(f"<tr><td>{rank}</td><td>{c}</td><td class=n>{fmt(t)}</td><td>{bar}</td>"
                    f"<td class=n>{fmt(d['w'][c])}</td><td class=n>{d['post'][c]:.4f}</td>"
                    f"<td class=n>{fmt(d['pre'][c])}</td><td class=st-{d['state'][c]}>{d['state'][c]}</td></tr>")
    return (f"<h3>{name} <small>({d['head']} head; {html.escape(MEANING[name])})</small></h3>"
            f"<p>real {fmt(d['real'])} · Σ terms + bias {fmt(d['recon'])} · error {d['error']:.2e} "
            f"{badge(d['error'] <= 1e-4)} · bias {fmt(d['bias'])} · top {TOP_ROWS} {fmt(top)} · other "
            f"{len(terms) - TOP_ROWS} channels {fmt(terms.sum() - top)}</p>"
            f"<p class=small>ReLU6 states: {states['open']} open, {states['closed']} closed (term exactly 0), "
            f"{states['saturated']} saturated (post = 6, term {fmt(sat)} is a constant: the output does not respond "
            f"to small changes of those channels).</p>"
            "<table><tr><th>#</th><th>ch</th><th>term W·post</th><th></th><th>W</th><th>post</th><th>pre</th>"
            f"<th>ReLU6</th></tr>{''.join(rows)}</table>")


def render(data: dict) -> str:
    """Return the HTML report."""
    m, o, dec, px = data["meta"], data["output"], data["decomposition"], data["pixels"]
    lvl, (r, c), a = m["level"], m["cell"], m["anchor"]
    gh, gw = o["grid"]
    step_y, step_x = 320 / gh, 320 / gw
    cell_px = [c * step_x, r * step_y, (c + 1) * step_x - 1, (r + 1) * step_y - 1]
    s = o["survival"]
    check_rows = "".join(f"<tr><td>{html.escape(k['name'])}</td><td class=n>{k['value']:.2e}</td>"
                         f"<td class=n>≤ {k['tol']:.0e}</td><td>{badge(k['pass'])}</td></tr>" for k in data["checks"])
    raw = "".join(f"<tr><td>{n}</td><td class=n>{fmt(o['raw'][n])}</td><td class=small>{html.escape(MEANING[n])}"
                  "</td></tr>" for n in OUTPUTS)
    parts = [f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>microscope · {html.escape(m['source'])} · L{lvl} ({r},{c}) type {a}</title><style>
body{{font:14px/1.45 system-ui,sans-serif;margin:24px auto;max-width:1100px;color:#222;padding:0 16px}}
h1{{font-size:20px}} h2{{font-size:17px;border-bottom:1px solid #ddd;padding-bottom:4px;margin-top:32px}}
h3{{font-size:15px;margin-bottom:4px}} small,.small{{color:#666;font-size:12px}}
table{{border-collapse:collapse;margin:6px 0}} td,th{{padding:2px 8px;border-bottom:1px solid #eee;text-align:left}}
td.n{{text-align:right;font-variant-numeric:tabular-nums}} .bar{{height:10px}}
.b{{padding:1px 6px;border-radius:3px;font-size:12px}} .ok{{background:#d9f0d3;color:#1b5e20}}
.bad{{background:#fbd5d5;color:#8b0000}} .tag{{background:#eee;padding:1px 6px;border-radius:3px;font-size:12px}}
.st-closed{{color:#888}} .st-saturated{{color:#b35806;font-weight:600}}
.grid{{display:flex;flex-wrap:wrap;gap:12px}} .grid figure{{margin:0}} figcaption{{font-size:12px;color:#555}}
</style></head><body>
<h1>{html.escape(m['source'])} · level {lvl}, cell ({r}, {c}), anchor type {a} {badge(data['pass'], 'all checks pass' if data['pass'] else 'CHECK FAILED')}</h1>
<p class=small>flat anchor {o['idx']} · grid {gh}×{gw} · original {m['original_size'][1]}×{m['original_size'][0]} px,
shown at the model's 320×320 input · {html.escape(m['weights'])} · torch {m['torch']} / torchvision {m['torchvision']}
· {m['device']} · commit {m['git']['commit'][:10]}{' (dirty)' if m['git']['dirty'] else ''} · {m['created']}
· {m['seconds']} s</p>
<h2>Checks against the real model</h2><table>{check_rows}</table>
<h2>1 · Output at the fixed anchor, before NMS <span class=tag>exact: real model</span></h2>
<div class=grid><figure><img src="{boxes_image(px['image'], o['anchor_box'], o['box'], px['rf'], cell_px)}" width=480>
<figcaption>white: cell · cyan: anchor ({o['anchor_wh'][0]:.1f}×{o['anchor_wh'][1]:.1f} px) · red: decoded box ·
yellow: conv receptive field</figcaption></figure><div>
<table>{raw}</table>
<p>person score (softmax) {o['person_score']:.4f} · top class here: {html.escape(o['top_class'][0])}
{o['top_class'][1]:.4f}</p>
<p>decoded box (320 px) [{', '.join(f'{v:.1f}' for v in o['box'])}] · original px
[{', '.join(f'{v:.1f}' for v in o['box_original'])}]</p>
<p>NMS: {badge(s['kept'], 'survives' if s['kept'] else 'removed')} {html.escape(s['reason'])}</p></div></div>
<h2>2 · Head decomposition <span class=tag>exact</span></h2>
<p class=small>Y = Σ<sub>c</sub> W[o,c]·post<sub>c</sub> + b, with post the real post-ReLU6 activation of head channel c
at this cell. Head channel c reads only backbone channel c (the depthwise conv mixes space, not channels).
Ranked by |term|; the full table is in <code>data.json</code>.</p>"""]
    parts += [head_table(n, dec[n]) for n in OUTPUTS]
    if data["ablations"]:
        rows = "".join(f"<tr><td>{x['output']}</td><td>{x['channel']}</td><td>{x['site']}</td>"
                       f"<td class=n>{fmt(x['predicted'][OUTPUTS.index(x['output'])])}</td>"
                       f"<td class=n>{fmt(x['real'][OUTPUTS.index(x['output'])])}</td>"
                       f"<td class=n>{x['error']:.1e}</td></tr>" for x in data["ablations"])
        parts.append("<h3>Zero-ablation, rerun through the real head</h3><p class=small>head_post: the head channel's "
                     "post-ReLU6 map set to 0 (predicted change −term). feature: the backbone channel set to 0 at this "
                     "level, both heads see it; predicted from the folded depthwise kernel, BN and ReLU6. Error is the "
                     "max over all five outputs.</p><table><tr><th>output</th><th>ch</th><th>site</th>"
                     f"<th>predicted Δ</th><th>real Δ</th><th>error</th></tr>{rows}</table>")
    rf = px["rf"]
    parts.append(f"""<h2>4 · Pixels</h2>
<p>Conv receptive field: rows {rf[0]}–{rf[1]}, columns {rf[2]}–{rf[3]} of the 320×320 input
<span class=tag>exact geometry, SE gains held fixed</span>. The five SE blocks pool over the whole map, so the cell
can depend on any pixel; occlusion covers the whole image to show that path.</p>""")
    for occ in px["occlusion"]:
        fill = ("per-channel image mean" if occ["fill"] == "mean"
                else f"Gaussian low-pass, σ = {occ['sigma']} px")
        figs = []
        for k, n in enumerate(OUTPUTS):
            uri, sc = overlay(px["image"], occ["pixel"][k], rf)
            figs.append(f"<figure><img src='{uri}' width=200><figcaption>{n}: ±{sc:.3g}</figcaption></figure>")
        parts.append(f"<h3>Occlusion: {fill} <span class=tag>causal: real forward</span></h3><p class=small>"
                     f"{occ['patch']} px patches every {occ['stride']} px ({len(occ['ys']) * len(occ['xs'])} forwards). "
                     "Colour = output with the patch replaced minus intact output, averaged over the patches covering "
                     "each pixel. Red raises the output, blue lowers it. Black box: receptive field.</p>"
                     f"<div class=grid>{''.join(figs)}</div>")
    figs = []
    for k, n in enumerate(OUTPUTS):
        uri, sc = overlay(px["image"], px["gradient"][k], rf)
        figs.append(f"<figure><img src='{uri}' width=200><figcaption>{n}: ±{sc:.3g}</figcaption></figure>")
    parts.append("<h3>Gradient × input <span class=tag>secondary: local linearization, not causal</span></h3>"
                 "<p class=small>d output / d input × (input − mid gray), summed over RGB.</p>"
                 f"<div class=grid>{''.join(figs)}</div></body></html>")
    return "\n".join(parts)


def save(data: dict, out_dir: Path) -> Path:
    """Write ``report.html``, ``data.json`` (numbers) and ``maps.npz`` (pixel maps) to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.html").write_text(render(data))
    px = data["pixels"]
    np.savez_compressed(out_dir / "maps.npz", image=px["image"], gradient=px["gradient"],
                        **{f"occlusion_{o['fill']}": o["pixel"] for o in px["occlusion"]})
    light = {k: v for k, v in data.items() if k != "pixels"}
    light["pixels"] = {"rf": px["rf"], "occlusion": [{k: v for k, v in o.items() if k != "pixel"}
                                                     for o in px["occlusion"]]}
    (out_dir / "data.json").write_text(json.dumps(to_jsonable(light), indent=1))
    return out_dir / "report.html"
