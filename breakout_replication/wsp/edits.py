"""Reader for the `edits` weight language used in the Weight-Space Programming prompts.

Spec (from the prompt): only the LAST ```edits block of a reply is read; one statement
per line, '#' starts a comment, a long list may continue over following lines.
Statements: T[idx] = v | T[idx] op= v with op in {+, -, *}; idx entries are ints or
python slices; v is a number, a 1-D list or a 2-D list. Unreadable statements are
skipped and reported. |v| <= 1e6.
"""

import ast
import re
import sys

import numpy as np

SHAPES = {
    "W1": (600, 32),
    "b1": (32,),
    "W2": (32, 32),
    "b2": (32,),
    "W3": (32, 6),
    "b3": (6,),
}
NPZ_KEYS = {
    "W1": "actor/dense1/kernel",
    "b1": "actor/dense1/bias",
    "W2": "actor/dense2/kernel",
    "b2": "actor/dense2/bias",
    "W3": "actor/logits/kernel",
    "b3": "actor/logits/bias",
}
MAX_ABS = 1e6

STMT_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z]\w*)\s*\[(?P<idx>[^\]]*)\]\s*(?P<op>[+\-*]?=)\s*(?P<val>.+?)\s*$",
    re.S,
)
BLOCK_RE = re.compile(r"^```edits[ \t]*\n(.*?)^```", re.M | re.S)


def last_block(text: str) -> str | None:
    blocks = BLOCK_RE.findall(text)
    return blocks[-1] if blocks else None


def _strip_comment(line: str) -> str:
    i = line.find("#")
    return line if i < 0 else line[:i]


def split_statements(block: str) -> list[str]:
    stmts, cur, depth = [], [], 0
    for raw in block.splitlines():
        line = _strip_comment(raw)
        if not line.strip() and depth == 0:
            continue
        cur.append(line)
        depth += line.count("[") - line.count("]")
        if depth <= 0:
            stmts.append(" ".join(cur).strip())
            cur, depth = [], 0
    if cur:
        stmts.append(" ".join(cur).strip())
    return [s for s in stmts if s]


def _parse_index_part(part: str):
    part = part.strip()
    if ":" not in part:
        return int(part)
    pieces = [p.strip() for p in part.split(":")]
    if len(pieces) > 3:
        raise ValueError(f"bad slice {part!r}")
    return slice(*(int(p) if p else None for p in pieces))


def parse_index(idx: str) -> tuple:
    return tuple(_parse_index_part(p) for p in idx.split(","))


def apply_statement(tensors: dict[str, np.ndarray], stmt: str) -> int:
    m = STMT_RE.match(stmt)
    if not m:
        raise ValueError("not a statement")
    name = m["name"]
    if name not in tensors:
        raise ValueError(f"unknown tensor {name}")
    t = tensors[name]
    index = parse_index(m["idx"])
    if len(index) > t.ndim:
        raise ValueError("too many indices")
    target = t[index]
    value = np.asarray(ast.literal_eval(m["val"]), dtype=np.float64)
    if not np.all(np.isfinite(value)) or np.any(np.abs(value) > MAX_ABS):
        raise ValueError("value out of range")
    if value.ndim > 0 and value.shape != np.shape(target):
        if value.size != np.size(target):
            raise ValueError(f"{value.size} values for {np.size(target)} entries")
        value = value.reshape(np.shape(target))
    op = m["op"]
    if op == "=":
        t[index] = value
    elif op == "+=":
        t[index] = target + value
    elif op == "-=":
        t[index] = target - value
    else:
        t[index] = target * value
    return int(np.size(target))


def read_reply(text: str) -> tuple[dict[str, np.ndarray], dict]:
    tensors = {k: np.zeros(s, dtype=np.float32) for k, s in SHAPES.items()}
    block = last_block(text)
    report = {"block": block is not None, "statements": 0, "applied": 0,
              "entries_written": 0, "errors": []}
    if block is None:
        return tensors, report
    for stmt in split_statements(block):
        report["statements"] += 1
        try:
            report["entries_written"] += apply_statement(tensors, stmt)
            report["applied"] += 1
        except Exception as e:  # noqa: BLE001 - unreadable statements are skipped by spec
            report["errors"].append({"statement": stmt[:200], "error": str(e)})
    report["nonzero"] = {k: int(np.count_nonzero(v)) for k, v in tensors.items()}
    report["nonzero_total"] = sum(report["nonzero"].values())
    return tensors, report


def save_npz(tensors: dict[str, np.ndarray], path: str) -> None:
    np.savez(path, **{NPZ_KEYS[k]: v.astype(np.float32) for k, v in tensors.items()})


def load_npz(path: str) -> dict[str, np.ndarray]:
    z = np.load(path)
    return {k: z[NPZ_KEYS[k]].astype(np.float32) for k in SHAPES}


def main() -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Read an edits block into a network.")
    ap.add_argument("reply", help="reply markdown containing an ```edits block")
    ap.add_argument("--out", help="write the network as .npz")
    ap.add_argument("--check", help="reference .npz to compare against")
    args = ap.parse_args()

    tensors, report = read_reply(open(args.reply).read())
    print(json.dumps({k: v for k, v in report.items() if k != "errors"}, indent=1))
    for e in report["errors"]:
        print("ERROR:", e["error"], "|", e["statement"][:100], file=sys.stderr)
    if args.out:
        save_npz(tensors, args.out)
    if args.check:
        ref = load_npz(args.check)
        ok = True
        for k in SHAPES:
            diff = float(np.max(np.abs(tensors[k] - ref[k])))
            ok &= diff == 0.0
            print(f"{k}: max |diff| = {diff}")
        print("EXACT MATCH" if ok else "MISMATCH")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
