"""Arms for one unit of the four-condition design and the hooked forward that runs them.

An arm is (image condition, block set, donor condition). Set None is the natural forward. Set "identity" replaces
every hooked block's gain with the image's own natural gain. Any other set replaces only the listed blocks' gains
with the donor's natural gains; every other block recomputes.

For conditions ctrl, C (centre only), S (surround only), CS (centre + surround) and each block set B:
  clamp      (C, B, ctrl), (S, B, ctrl), (CS, B, ctrl)          all four conditions share the control's gains at B
  swap, centre present   (C, B, CS) and (CS, B, C)               both directions
  swap, centre absent    (ctrl, B, S) and (S, B, ctrl)           both directions; (S, B, ctrl) is also a clamp arm
"""
from se_gain_runner.gains import GainHooks, fingerprint, hooks_left

IDENTITY = "identity"


def arm_key(image, set_=None, donor=None):
    return image if set_ is None else f"{image} @ {set_} <- {donor}"


def unit_arms(ctrl, C, S, CS, sets):
    arms = [(x, None, None) for x in (ctrl, C, S, CS)]
    arms += [(x, IDENTITY, x) for x in (ctrl, C, S, CS)]
    for B in sets:
        arms += [(C, B, ctrl), (S, B, ctrl), (CS, B, ctrl)]
        arms += [(C, B, CS), (CS, B, C), (ctrl, B, S)]
    return arms


def dedupe(arms):
    seen, out = set(), []
    for a in arms:
        if a not in seen:
            seen.add(a)
            out.append(a)
    return out


def run_arms(forward, model, modules, images, arms, sets, batch):
    """forward(list of image tensors) -> {"readouts": {k: (B,)}, "full": {name: (B, ...)}}.
    images: condition -> image tensor. arms: list of (image, set, donor); natural arms are run first.
    Returns per-arm records, natural gains, natural full outputs, and checks."""
    names = [n for n, _ in modules]
    blocks_of = dict(sets)
    blocks_of[IDENTITY] = names
    natural = [a for a in arms if a[1] is None]
    hooked = [a for a in arms if a[1] is not None]
    if {a[0] for a in hooked} - {a[0] for a in natural} or {a[2] for a in hooked} - {a[0] for a in natural}:
        raise RuntimeError("every image and donor condition needs a natural arm")
    records, nat_gain, nat_full = {}, {}, {}
    worst_left = 0

    def go(chunk, specs):
        nonlocal worst_left
        with GainHooks(modules, specs) as h:
            out = forward([images[a[0]] for a in chunk])
        left = hooks_left(model)
        worst_left = max(worst_left, left)
        if left:
            raise RuntimeError(f"{left} hooks remain after an arm batch")
        return out, h

    for i in range(0, len(natural), batch):
        chunk = natural[i:i + batch]
        out, h = go(chunk, [{} for _ in chunk])
        for b, a in enumerate(chunk):
            nat_gain[a[0]] = {n: h.computed[n][b].clone() for n in names}
            nat_full[a[0]] = {k: v[b].clone() for k, v in out["full"].items()}
            records[arm_key(*a)] = {"image": a[0], "set": None, "donor": None, "hooks_left": 0,
                                    "readouts": {k: float(v[b]) for k, v in out["readouts"].items()},
                                    "gains": {n: {"src": "computed", "fp": fingerprint(nat_gain[a[0]][n])} for n in names}}
    identity_dev = 0.0
    provenance_dev = 0.0
    for i in range(0, len(hooked), batch):
        chunk = hooked[i:i + batch]
        specs = [{n: nat_gain[a[2]][n] for n in blocks_of[a[1]]} for a in chunk]
        out, h = go(chunk, specs)
        for b, a in enumerate(chunk):
            gains = {}
            for n in names:
                applied = h.applied[n][b]
                own = nat_gain[a[0]][n]
                if n in blocks_of[a[1]]:
                    src = nat_gain[a[2]][n]
                    dev = float((applied - src).abs().max())
                    provenance_dev = max(provenance_dev, dev)
                    gains[n] = {"src": a[2], "fp": fingerprint(applied), "src_fp": fingerprint(src), "dev_src": dev,
                                "dev_own": float((applied - own).abs().max())}
                else:
                    gains[n] = {"src": "computed", "fp": fingerprint(applied),
                                "dev_own": float((applied - own).abs().max())}
            rec = {"image": a[0], "set": a[1], "donor": a[2], "hooks_left": 0,
                   "readouts": {k: float(v[b]) for k, v in out["readouts"].items()}, "gains": gains}
            if a[1] == IDENTITY:
                d = max(float((out["full"][k][b] - nat_full[a[0]][k]).abs().max()) for k in out["full"])
                rec["identity_full_max_abs"] = d
                identity_dev = max(identity_dev, d)
            records[arm_key(*a)] = rec
    checks = {"identity_full_max_abs": identity_dev, "applied_vs_donor_max_abs": provenance_dev,
              "hooks_left_max": worst_left, "arms": len(arms), "hooked_arms": len(hooked)}
    return records, nat_gain, nat_full, checks


def unit_values(records, ctrl, C, S, CS, sets, key):
    """Signed effects for one readout of one unit."""
    V = lambda image, s=None, d=None: records[arm_key(image, s, d)]["readouts"][key]
    out = {"I": V(CS) - V(S) - V(C) + V(ctrl), "dC": V(CS) - V(C), "d0": V(S) - V(ctrl),
           "identity_max_abs": max(abs(V(x, IDENTITY, x) - V(x)) for x in (ctrl, C, S, CS))}
    for B in sets:
        out[f"{B}:Iclamp"] = V(CS, B, ctrl) - V(S, B, ctrl) - V(C, B, ctrl) + V(ctrl)
        pf, pr = V(C, B, CS) - V(C), V(CS) - V(CS, B, C)
        af, ar = V(ctrl, B, S) - V(ctrl), V(S) - V(S, B, ctrl)
        out.update({f"{B}:Pf": pf, f"{B}:Pr": pr, f"{B}:Af": af, f"{B}:Ar": ar,
                    f"{B}:Gf": pf - af, f"{B}:Gr": pr - ar})
    return out


def gain_summary(nat_gain, ctrl, C, S, CS):
    """Per block: how the four conditions' gain vectors differ (mean |.| over channels)."""
    out = {}
    for n in nat_gain[ctrl]:
        g0, gc, gs, gcs = (nat_gain[x][n] for x in (ctrl, C, S, CS))
        out[n] = {"mean_gain_ctrl": float(g0.mean()), "center_present_abs": float((gcs - gc).abs().mean()),
                  "center_absent_abs": float((gs - g0).abs().mean()),
                  "interaction_abs": float((gcs - gs - gc + g0).abs().mean()),
                  "interaction_max_abs": float((gcs - gs - gc + g0).abs().max())}
    return out

