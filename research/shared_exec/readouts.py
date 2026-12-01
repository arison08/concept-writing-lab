"""Named readouts at a fixed cell and anchor, and configurable stage taps.

Readouts use exactly the formulas of visual_runner.measure.Detector.readouts (same window, anchor addressing and
route weights), so values are comparable with the visual and SE-gain runners:
  x<ch>, x<ch>_center      projection input <ch>: 3x3 mean / centre value at the cell
  g229_pre, g229_post      level-0 regression-head channel 229 before / after ReLU6 at the cell
  route229_<o>             post-ReLU6 channel 229 times its fixed type-5 readout weight for offset o
  L<l>t<a>:<o>             raw box offset o (dx, dy, dw, dh) of anchor type a at level l (cell mapped by pixel centre)
  L<l>t<a>:person_margin   person logit - background logit at that anchor
Taps keep selected channels in a window around the cell (mean or raw values), never the whole map:
  site = "backbone:<i>"    output of backbone.features[0][i] (i <= 12 is upstream of the projection inputs; full forwards only)
  site = "proj_inputs"     the 112 projection inputs; site = "feat0": the 672 feat0 channels (any forward)
  site = "se_gain"         the five upstream SE gain vectors as applied (full forwards only)
"""
import re

OFFSETS = ("dx", "dy", "dw", "dh")
PERSON, BACKGROUND = 1, 0
_X = re.compile(r"^x(\d+)(_center)?$")
_A = re.compile(r"^L([0-5])t([0-5]):(dx|dy|dw|dh|person_margin)$")
_R = re.compile(r"^route229_(dx|dy|dw|dh)$")


def check(name):
    if _X.match(name) or _A.match(name) or _R.match(name) or name in ("g229_pre", "g229_post"):
        return
    raise ValueError(f"unknown readout {name!r}")


def compute(det, out, b, cell, names):
    r, c = cell
    ys, xs = det.window(cell)
    g = out["gate"][b, r, c]
    post = g.clamp(0, 6)
    v = {}
    for n in names:
        m = _X.match(n)
        if m:
            ch = int(m.group(1))
            v[n] = float(out["x"][b, ch, r, c]) if m.group(2) else float(out["x"][b, ch, ys, xs].mean())
            continue
        if n == "g229_pre":
            v[n] = float(g)
            continue
        if n == "g229_post":
            v[n] = float(post)
            continue
        m = _R.match(n)
        if m:
            v[n] = float(post * det.route_w[OFFSETS.index(m.group(1))])
            continue
        m = _A.match(n)
        level, a, what = int(m.group(1)), int(m.group(2)), m.group(3)
        idx, _ = det.anchor_index(level, cell, a)
        if what == "person_margin":
            lg = out["cls"][b, idx]
            v[n] = float(lg[PERSON] - lg[BACKGROUND])
        else:
            v[n] = float(out["reg"][b, idx, OFFSETS.index(what)])
    return v


def tap_config(t):
    site = t["site"]
    if not (site in ("proj_inputs", "feat0", "se_gain") or re.match(r"^backbone:(\d+)$", site)):
        raise ValueError(f"tap {t['name']}: unknown site {site!r}")
    if site.startswith("backbone:") and not 0 <= int(site.split(":")[1]) <= 13:
        raise ValueError(f"tap {t['name']}: backbone index must be 0..13")
    if site != "se_gain" and t.get("reduce", "mean") not in ("mean", "values"):
        raise ValueError(f"tap {t['name']}: reduce must be mean or values")
    return {"name": t["name"], "site": site, "channels": t.get("channels", "all"), "size": int(t.get("size", 3)),
            "reduce": t.get("reduce", "mean")}


def needs_full_forward(tap):
    return tap["site"] == "se_gain" or (tap["site"].startswith("backbone:") and int(tap["site"].split(":")[1]) <= 12)
