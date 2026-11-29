"""Reader for the 'edits' weight language used in Experiment 5 of
'Sparks of Weight-Space Programming' (Takehi et al., 2026).

Rebuilt from the prompt's spec (runs/<game>/message.txt, "HOW TO WRITE THE WEIGHTS"):
  - only the LAST ```edits block of the reply is read
  - one statement per line, '#' starts a comment, a long list may continue over lines
  - T[idx] = v | T[idx] *= v | += | -= ; idx is ints / a:b / a:b:s / ':' per axis
  - a scalar fills the selection; a list must match the selection's shape
  - unreadable statements are skipped, the rest still apply
"""
import ast
import re

import numpy as np

SHAPES = {"W1": (600, 32), "b1": (32,), "W2": (32, 32), "b2": (32,), "W3": (32, 6), "b3": (6,)}
STMT = re.compile(r"^\s*(W1|b1|W2|b2|W3|b3)\s*\[([^\]]*)\]\s*(=|\*=|\+=|-=)\s*(.+?)\s*$", re.S)


def zero_net():
    return {k: np.zeros(s, dtype=np.float32) for k, s in SHAPES.items()}


def last_block(reply: str) -> str | None:
    blocks = re.findall(r"```edits[^\n]*\n(.*?)```", reply, re.S)
    return blocks[-1] if blocks else None


def _strip_comment(line: str) -> str:
    i = line.find("#")
    return line if i < 0 else line[:i]


def statements(block: str):
    """Join continuation lines until brackets balance."""
    buf, depth = "", 0
    for raw in block.splitlines():
        line = _strip_comment(raw)
        if not line.strip() and not buf:
            continue
        buf += " " + line
        depth = buf.count("[") - buf.count("]")
        if depth <= 0 and buf.strip():
            yield buf.strip()
            buf = ""
    if buf.strip():
        yield buf.strip()


def _index(spec: str):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if ":" in part:
            bits = [int(b) if b.strip() else None for b in part.split(":")]
            out.append(slice(*bits))
        else:
            out.append(int(part))
    return tuple(out)


def apply(reply: str, net=None):
    net = net if net is not None else zero_net()
    rep = {"block": False, "statements": 0, "applied": 0, "errors": []}
    block = last_block(reply)
    if block is None:
        return net, rep
    rep["block"] = True
    for s in statements(block):
        rep["statements"] += 1
        m = STMT.match(s)
        try:
            if not m:
                raise ValueError("unparsed")
            name, idx, op, val = m.groups()
            t = net[name]
            sel = t[_index(idx)]
            v = np.asarray(ast.literal_eval(val.strip()), dtype=np.float64)
            if np.any(np.abs(v) > 1e6):
                raise ValueError("|v| > 1e6")
            if v.ndim and v.shape != np.shape(sel):
                v = v.reshape(np.shape(sel))  # raises if sizes differ
            ix = _index(idx)
            if op == "=":
                t[ix] = v
            elif op == "*=":
                t[ix] = sel * v
            elif op == "+=":
                t[ix] = sel + v
            else:
                t[ix] = sel - v
            rep["applied"] += 1
        except Exception as e:  # skip, keep going
            rep["errors"].append(f"{s[:80]!r}: {e}")
    rep["nonzero"] = int(sum(np.count_nonzero(a) for a in net.values()))
    return net, rep


def from_npz(path):
    d = np.load(path)
    keys = {"W1": "actor/dense1/kernel", "b1": "actor/dense1/bias", "W2": "actor/dense2/kernel",
            "b2": "actor/dense2/bias", "W3": "actor/logits/kernel", "b3": "actor/logits/bias"}
    return {k: d[v].astype(np.float32) for k, v in keys.items()}
