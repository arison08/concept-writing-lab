"""Execute one image's deduplicated plan.

Order per cell: intact full forwards (their SE gains and projection inputs are cached as donors), then gain-replacing
full forwards in dependency depth order, then activation-patch partial forwards (projection inputs -> heads).
Every hooked batch is followed by a check that no forward hook or pre-hook remains anywhere in the model.
Audit forwards (not part of any experiment): an unhooked rerun of the image's first intact batch must equal the
hooked capture exactly, and an unhooked single forward before and after the image must agree exactly.
"""
import hashlib
import os
import time

import torch

from shared_exec import readouts as R
from shared_exec.hooks import Hooks, hooks_left, reduce_tap

OUTS = ("x", "feat0", "gate", "cls", "reg")


def instrument(det):
    """Count detector work on this instance: full = images through the backbone from pixels; downstream = samples
    through Detector.from_x (full forwards plus partial forwards from patched projection inputs)."""
    if hasattr(det, "_count"):
        return det._count
    det._count = {"full": 0, "downstream": 0}
    pi, fx = det.projection_inputs, det.from_x

    def proj(images):
        det._count["full"] += len(images)
        return pi(images)

    def down(x):
        det._count["downstream"] += x.shape[0]
        return fx(x)
    det.projection_inputs, det.from_x = proj, down
    return det._count


def se_path(site):
    """backbone.features[0].<path>.scale_activation -> <path> (the SqueezeExcitation module path)."""
    return site.removeprefix("backbone.features[0].").removesuffix(".scale_activation")


def fingerprint(v):
    return hashlib.sha1(v.detach().float().contiguous().cpu().numpy().tobytes()).hexdigest()[:12]


def _maxdiff(a, b):
    return max(float((a[k] - b[k]).abs().max()) for k in OUTS)


class Executor:
    def __init__(self, det, se_mods, planner, fam, batch, die=None):
        self.det, self.se_mods, self.planner, self.fam, self.batch = det, se_mods, planner, fam, batch
        self.taps = planner.taps
        self.die = die                      # test hook: (image index, batches) -> hard exit mid-image
        self.count = instrument(det)
        self._batches = 0
        self.image_index = 0

    def _maybe_die(self):
        self._batches += 1
        if self.die and self.image_index == self.die[0] and self._batches >= self.die[1]:
            os._exit(9)

    def _render(self, ctx, cell, conds):
        from shared_exec.plan import CONTROL
        by_id = {c["id"]: c for c in self.fam.conditions()}
        imgs, shas = {}, {}
        for cond in conds:
            im = self.fam.control_image(ctx, cell, CONTROL) if cond == CONTROL else self.fam.render(ctx, cell, by_id[cond])[0].clamp(0, 1)
            imgs[cond], shas[cond] = im, hashlib.sha256(im.contiguous().numpy().tobytes()).hexdigest()
        return imgs, shas

    def _tap_modules(self, names):
        mods = []
        for n in names:
            t = self.taps[n]
            if t["site"].startswith("backbone:"):
                ch = None if t["channels"] == "all" else list(t["channels"])
                mods.append((n, self.det.circ.block[int(t["site"].split(":")[1])], ch, t["size"], t["reduce"]))
        return mods

    def _site_taps(self, e, out, b, vec):
        for n in e["taps"]:
            t = self.taps[n]
            if t["site"] in ("proj_inputs", "feat0"):
                fmap = out["x" if t["site"] == "proj_inputs" else "feat0"][b:b + 1]
                ch = None if t["channels"] == "all" else list(t["channels"])
                vec[f"{e['fid']}|{n}"] = reduce_tap(fmap, ch, e["cell"], t["size"], t["reduce"])[0].numpy().astype("float32")

    @torch.no_grad()
    def run_image(self, plan, image_index=0):
        from shared_exec.plan import CONTROL
        det = self.det
        self.image_index, self._batches = image_index, 0
        t0 = time.perf_counter()
        c0 = dict(self.count)
        iid = plan["image_id"]
        raw = det.hinge.fb.image_tensor(det.model, det.coco, iid)
        ctx = {"image_id": iid, "raw": raw, "cache": {}}
        fw = plan["forwards"]
        records, vec = {}, {}
        audit = {"hooks_left_max": 0, "identity_full_max_abs": 0.0, "applied_vs_donor_max_abs": 0.0,
                 "capture_vs_unhooked_max_abs": None, "sentinel_max_abs": None, "stimulus_sha256": {}}
        audit_full = 0
        cells = sorted({tuple(e["cell"]) for e in fw.values()})
        first = None
        for cell in cells:
            group = {f: e for f, e in fw.items() if tuple(e["cell"]) == cell}
            conds = sorted({e["stimulus"]["condition"] for e in group.values()})
            imgs, shas = self._render(ctx, cell, conds)
            for cond, s in shas.items():
                audit["stimulus_sha256"][f"r{cell[0]}c{cell[1]}|{cond}"] = s
            if first is None:
                first = imgs[CONTROL] if CONTROL in imgs else imgs[conds[0]]
                before = det.forward([first], batch=1)
                audit_full += 1
            gains, xcache, twins = {}, {}, {}
            need_x = set()
            need_twin = {e["intact_twin"] for e in group.values() if e["kind"] == "gain_identity"}
            for e in group.values():
                if e["kind"] == "x_patch":
                    need_x |= {e["intact_twin"], e["ops"][0]["donor"]}
            # depth: intact 0; gain forwards 1 + max donor depth; patches last
            depth = {}

            def d(f):
                if f not in depth:
                    e = group[f]
                    depth[f] = 0 if not e["ops"] else 1 + max(d(o["donor"]) for o in e["ops"])
                return depth[f]
            full = sorted((f for f, e in group.items() if e["kind"] != "x_patch"), key=lambda f: (d(f), f))
            patches = sorted(f for f, e in group.items() if e["kind"] == "x_patch")
            chunks = []                       # batches never cross a dependency level, so donors always exist
            for lvl in sorted({d(f) for f in full}):
                level = [f for f in full if d(f) == lvl]
                chunks += [level[i:i + self.batch] for i in range(0, len(level), self.batch)]
            for chunk in chunks:
                es = [group[f] for f in chunk]
                specs = [{se_path(o["site"]):
                          gains[o["donor"]][se_path(o["site"])]
                          for o in e["ops"]} for e in es]
                tapnames = sorted({t for e in es for t in e["taps"]})
                with Hooks(self.se_mods, specs, self._tap_modules(tapnames), [tuple(e["cell"]) for e in es]) as h:
                    x = det.projection_inputs([imgs[e["stimulus"]["condition"]] for e in es])
                    out = det.from_x(x)
                left = hooks_left(det.model)
                audit["hooks_left_max"] = max(audit["hooks_left_max"], left)
                if left:
                    raise RuntimeError(f"{left} hooks remain after a batch")
                if audit["capture_vs_unhooked_max_abs"] is None and all(not e["ops"] for e in es):
                    ref = det.forward([imgs[e["stimulus"]["condition"]] for e in es], batch=len(es))
                    audit_full += len(es)
                    audit["capture_vs_unhooked_max_abs"] = _maxdiff(out, ref)
                for b, e in enumerate(es):
                    f = e["fid"]
                    gains[f] = {n: h.applied[n][b].clone() for n, _ in self.se_mods}
                    rec = {"cell": e["cell"], "kind": e["kind"], "condition": e["stimulus"]["condition"],
                           "readouts": R.compute(det, out, b, tuple(e["cell"]), e["readouts"])}
                    if e["ops"]:
                        prov, twin_g = {}, gains.get(e["intact_twin"])
                        donors = {se_path(o["site"]): o["donor"]
                                  for o in e["ops"]}
                        for n, _ in self.se_mods:
                            a = h.applied[n][b]
                            p = {"src": donors.get(n, "computed"), "fp": fingerprint(a)}
                            if n in donors:
                                p["dev_src"] = float((a - gains[donors[n]][n]).abs().max())
                                audit["applied_vs_donor_max_abs"] = max(audit["applied_vs_donor_max_abs"], p["dev_src"])
                            if twin_g is not None:
                                p["dev_own"] = float((a - twin_g[n]).abs().max())
                            prov[n] = p
                        rec["provenance"] = prov
                    if e["kind"] == "gain_identity":
                        dev = _maxdiff({k: out[k][b] for k in OUTS}, twins[e["intact_twin"]])
                        rec["identity_full_max_abs"] = dev
                        audit["identity_full_max_abs"] = max(audit["identity_full_max_abs"], dev)
                    if not e["ops"]:
                        if f in need_x:
                            xcache[f] = out["x"][b].clone()
                        if f in need_twin:
                            twins[f] = {k: out[k][b].clone() for k in OUTS}
                    for n in e["taps"]:
                        t = self.taps[n]
                        if t["site"] == "se_gain":
                            for p_, _ in self.se_mods:
                                vec[f"{f}|{n}|{p_}"] = h.applied[p_][b].numpy().astype("float32")
                        elif t["site"].startswith("backbone:"):
                            vec[f"{f}|{n}"] = h.tapped[n][b].numpy().astype("float32")
                    self._site_taps(e, out, b, vec)
                    records[f] = rec
                del out, x
                self._maybe_die()
            for i in range(0, len(patches), self.batch):
                chunk = patches[i:i + self.batch]
                es = [group[f] for f in chunk]
                xs = []
                for e in es:
                    o = e["ops"][0]
                    x = xcache[e["intact_twin"]].clone()
                    ys, xs_ = det.window(tuple(o["window"]["cell"]))
                    x[o["channels"], ys, xs_] = xcache[o["donor"]][o["channels"], ys, xs_]
                    xs.append(x)
                out = det.from_x(torch.stack(xs))
                for b, e in enumerate(es):
                    records[e["fid"]] = {"cell": e["cell"], "kind": e["kind"], "condition": e["stimulus"]["condition"],
                                         "readouts": R.compute(det, out, b, tuple(e["cell"]), e["readouts"]),
                                         "patch": {"channels": len(e["ops"][0]["channels"]), "donor": e["ops"][0]["donor"]}}
                    self._site_taps(e, out, b, vec)
                del out
                self._maybe_die()
            del gains, xcache, twins
        after = det.forward([first], batch=1)
        audit_full += 1
        audit["sentinel_max_abs"] = _maxdiff(before, after)
        audit["hooks_left_end"] = hooks_left(det.model)
        n_full = self.count["full"] - c0["full"]
        n_down = self.count["downstream"] - c0["downstream"]
        metrics = {"wall_s": time.perf_counter() - t0, "full_forwards": n_full - audit_full,
                   "partial_forwards": n_down - n_full, "audit_full_forwards": audit_full,
                   "unique_planned": len(fw)}
        if metrics["full_forwards"] + metrics["partial_forwards"] != len(fw):
            raise RuntimeError(f"executed {metrics['full_forwards']}+{metrics['partial_forwards']} forwards for "
                               f"{len(fw)} planned")
        return {"image_id": iid, "forwards": records, "arms": plan["arms"], "audit": audit, "metrics": metrics}, vec
