"""Model engines: replay one unit under every intervention and trace the signal through named stages.

An engine returns, for each unit (one recipient/donor pair in one direction, or one toy case set) and each
intervention config, a record with
  stages     scalar changes of the traced channel at each named stage (relative to the unit's baseline)
  gate       the traced channel's pre-ReLU6 value change; g0 is stored on the unit
  readouts   for every readout: measured change of the real head output, the exact contribution sum
             sum_c dpost_c * w_c, the traced channel's contribution, named channel-set sums, and the accounting
             error |sum - measured|
  vectors    the pre-ReLU6 and post-ReLU6 vectors at the cell (kept in memory only, for the hinge split)
Two computation paths are always run and compared:
  explicit   stage-by-stage tensor math (what the report explains)
  real       the torchvision / toy modules applied to the same input window
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

RESEARCH = Path(__file__).resolve().parent.parent
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

OFFSET_INDEX = {"dx": 0, "dy": 1, "dw": 2, "dh": 3}
NUM_CLASSES = 91
REG_TYPES = 6


# ------------------------------------------------------------------------------------------------ readouts
def expand_readouts(readouts):
    """Protocol readouts -> flat list of {name, head, kind, rows: [(row, coef)], role}."""
    flat = []
    for r in readouts:
        k = r["kind"]
        if k == "regression_offset":
            flat.append({"name": r["name"], "head": "reg", "role": r.get("role", "descriptive"),
                         "rows": [(r["anchor_type"] * 4 + OFFSET_INDEX[r["offset"]], 1.0)]})
        elif k == "regression_offsets_all":
            for t in range(REG_TYPES):
                for off, j in OFFSET_INDEX.items():
                    flat.append({"name": f"{r['name']}:t{t}:{off}", "head": "reg", "role": r.get("role", "descriptive"),
                                 "rows": [(t * 4 + j, 1.0)]})
        elif k == "classification_margin":
            base = r["anchor_type"] * NUM_CLASSES
            flat.append({"name": r["name"], "head": "cls", "role": r.get("role", "descriptive"),
                         "rows": [(base + r["positive"], 1.0), (base + r["negative"], -1.0)]})
        elif k == "classification_logit":
            flat.append({"name": r["name"], "head": "cls", "role": r.get("role", "descriptive"),
                         "rows": [(r["anchor_type"] * NUM_CLASSES + r["class"], 1.0)]})
        elif k == "toy_output":
            flat.append({"name": r["name"], "head": "toy", "role": r.get("role", "descriptive"), "rows": [(0, 1.0)]})
        else:
            raise ValueError(f"unknown readout kind {k}")
    return flat


def readout_vector(W, rows):
    return sum(coef * W[row] for row, coef in rows)


def readout_value(out, rows):
    return float(sum(coef * out[row] for row, coef in rows))


def config_spec(value):
    """Intervention config -> (channels, strength). Forms: "identity", [channels], {channels, strength}."""
    if value == "identity":
        return [], 0.0
    if isinstance(value, dict):
        return [int(c) for c in value["channels"]], float(value["strength"])
    return [int(c) for c in value], 1.0


# ------------------------------------------------------------------------------------------------ SSDLite
class SSDLiteFirstHeads:
    """Level-0 regression and classification heads of SSDLite, evaluated at one fixed recipient cell.

    The 3x3 depthwise output at the recipient needs only the 3x3 feat0 window, which needs only the 3x3 window
    of projection inputs (the projection is 1x1). Positions outside the 20x20 map are zero in feat0 (the
    depthwise conv's padding), so they are masked after Hardswish.
    """
    name = "ssdlite_first_level_heads"
    stage_names = ["upstream_window", "projection_pre_hardswish", "hardswish", "gate_pre_relu6", "post_relu6",
                   "contribution", "head_output"]

    def __init__(self, protocol):
        import channel229_hinge_fresh as hinge
        from shortlist_fresh_test import Circuit, load_coco
        self.hinge = hinge
        torch.set_num_threads(4)
        torch.set_grad_enabled(False)
        self.circ = Circuit()
        self.coco = load_coco()
        c = self.circ
        cls = c.model.head.classification_head.module_list[0]
        self.cls = cls
        bn = cls[0][1]
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        self.cls_dw, self.cls_s, self.cls_b = cls[0][0].weight[:, 0], s, bn.bias - s * bn.running_mean
        self.cls_W, self.cls_bias = cls[1].weight[:, :, 0, 0], cls[1].bias
        self.trace = protocol["trace"]["channel"]
        self.trace_head = protocol["trace"].get("head", "reg")        # whose depthwise/ReLU6 channel is traced
        self.hk, self.pk = ("h", "post") if self.trace_head == "reg" else ("h_cls", "post_cls")
        self.upstream = protocol["trace"].get("upstream_channels", [])
        self.configs = protocol["intervention"]["configs"]
        self.readouts = expand_readouts(protocol["readout"])
        self.sets = {k: list(v) for k, v in protocol.get("channel_sets", {}).items()}
        self.W = {"reg": c.W_out.double(), "cls": self.cls_W.double()}
        self.rvec = {r["name"]: readout_vector(self.W[r["head"]], r["rows"]) for r in self.readouts}
        self.grid = 20
        self.edit = None
        self.keep_windows = protocol["decision"]["kind"] == "hardswish_interpolation"
        if protocol["intervention"]["kind"] == "image_edit_patch":
            from circuit_runner.edits import EDITS
            self.edit = EDITS[protocol["intervention"]["edit"]](c)
            self.arms = protocol["intervention"]["arms"]

    # ---- per image
    def image_state(self, iid):
        if self.edit is not None:
            return self.edit.base_state(self.coco, iid)
        c = self.circ
        img = self.hinge.fb.image_tensor(c.model, self.coco, iid)
        il, _ = c.model.transform([img])
        x = c.block[:-1](il.tensors)[0]
        return {"image_id": iid, "x": x, "x_pad": F.pad(x, (1, 1, 1, 1))}

    def _window(self, st, rec, don, chans, strength=1.0):
        """Recipient 3x3 window; listed channels become (1 - strength) * recipient + strength * donor.
        Strength 1 assigns the donor values directly (identical to the frozen swap_window)."""
        r, cc = rec
        xw = st["x_pad"][:, r:r + 3, cc:cc + 3].clone()
        if chans and strength != 0.0:
            dr, dc = don
            donor = st["x_pad"][chans, dr:dr + 3, dc:dc + 3]
            xw[chans] = donor if strength == 1.0 else (1.0 - strength) * xw[chans] + strength * donor
        return xw

    def skip_unit(self, st, unit):
        """Unit outside the measured image group: advance the edit generator only."""
        if self.edit is not None:
            self.edit.advance(st, tuple(unit["recipient"]))

    def prepare_unit(self, st, unit):
        """Per-unit state: for image edits, the edited projection-input maps at this unit's cell."""
        if self.edit is None:
            return st
        donors, info = self.edit.donors(st, tuple(unit["recipient"]), self.arms)
        return {**st, "donors": donors, "edit_info": info}

    def config_window(self, st, rec, don, value):
        """3x3 projection-input window for one config, plus its spec."""
        if isinstance(value, dict) and "arm" in value:
            r, c = rec
            xw = st["x_pad"][:, r:r + 3, c:c + 3].clone()
            ch = list(value["channels"])
            if ch:
                xw[ch] = st["donors"][value["arm"]]["x_pad"][ch, r:r + 3, c:c + 3]
            return xw, {"arm": value["arm"], "set": value["set"], "channels_count": len(ch), "strength": 1.0,
                        "edit_arm": self.arms[value["arm"]]["edit_arm"], "sign": int(self.arms[value["arm"]]["sign"]),
                        "channels": ch if len(ch) <= 8 else f"{len(ch)} channels"}
        cl, strength = config_spec(value)
        xw = self._window(st, rec, rec if value == "identity" else don, cl, strength)
        return xw, {"channels": cl, "strength": strength}

    def full_map_edit_center(self, st, rec, arm):
        """Full 20x20 forward of the real modules on an edited image (smoke check of the full-window patch)."""
        feat0, out = self.circ.real(st["donors"][arm]["x"])
        outc = self.cls(feat0[None])[0]
        r, cc = rec
        return out[:, r, cc], outc[:, r, cc]

    def _mask(self, rec):
        r, c = rec
        m = torch.zeros(3, 3)
        for i in range(3):
            for j in range(3):
                if 0 <= r - 1 + i < self.grid and 0 <= c - 1 + j < self.grid:
                    m[i, j] = 1.0
        return m

    def explicit(self, xw, mask):
        c = self.circ
        z = torch.einsum("oi,ihw->ohw", c.Wf, xw) + c.bf[:, None, None]
        f = F.hardswish(z) * mask
        h = (f * c.dw_w).sum((1, 2)) * c.s_h + c.dw_b
        post = F.relu6(h)
        hc = (f * self.cls_dw).sum((1, 2)) * self.cls_s + self.cls_b
        postc = F.relu6(hc)
        return {"z": z, "f": f, "h": h, "post": post, "out": c.W_out @ post + c.b_out,
                "h_cls": hc, "post_cls": postc, "out_cls": self.cls_W @ postc + self.cls_bias}

    def real(self, xw, mask):
        c = self.circ
        f = c.block[-1](xw[None])[0] * mask
        gate = c.gate_bn(c.gate_dw(f[None]))[0, :, 1, 1]                 # pre-ReLU6, real modules
        post = c.head_seq[0](f[None])[0, :, 1, 1]
        out = c.head_seq[1](post[None, :, None, None])[0, :, 0, 0]
        postc = self.cls[0](f[None])[0, :, 1, 1]
        outc = self.cls[1](postc[None, :, None, None])[0, :, 0, 0]
        return {"gate": gate, "post": post, "out": out, "post_cls": postc, "out_cls": outc}

    def full_map_center(self, st, rec, don, chans, strength=1.0):
        """Full 20x20 forward of the real modules after the same swap (smoke check of the local evaluation)."""
        from shortlist_fresh_test import swap_window
        if not chans or strength == 0.0:
            xs = st["x"]
        elif strength == 1.0:
            xs = swap_window(st["x_pad"], tuple(rec), tuple(don), chans)
        else:
            xp = st["x_pad"].clone()
            r, c = rec
            dr, dc = don
            xp[chans, r:r + 3, c:c + 3] = ((1.0 - strength) * st["x_pad"][chans, r:r + 3, c:c + 3]
                                           + strength * st["x_pad"][chans, dr:dr + 3, dc:dc + 3])
            xs = xp[:, 1:-1, 1:-1]
        feat0, out = self.circ.real(xs)
        outc = self.cls(feat0[None])[0]
        r, cc = rec
        return out[:, r, cc], outc[:, r, cc]

    # ---- per unit
    def measure_unit(self, st, unit, checks):
        rec, don = tuple(unit["recipient"]), tuple(unit["donor"])
        mask = self._mask(rec)
        T = self.trace
        xw0 = self._window(st, rec, don, [])
        e0, q0 = self.explicit(xw0, mask), self.real(xw0, mask)
        self._check(e0, q0, checks)
        hk, pk = self.hk, self.pk
        out = {"unit": dict(unit), "g0": float(e0[hk][T]), "trace_head": self.trace_head,
               "g0_reg229": float(e0["h"][229]), "mask": mask.flatten().tolist(), "configs": {},
               "edit_info": st.get("edit_info"),
               "vectors": {"h_base": e0[hk].double(), "post_base": e0[pk].double(), "h": {}, "post": {}}}
        for name, chans in self.configs.items():
            xw, spec = self.config_window(st, rec, don, chans)
            cl, strength = spec["channels"], spec["strength"]
            e, q = self.explicit(xw, mask), self.real(xw, mask)
            self._check(e, q, checks)
            if chans == "identity":
                checks["identity_max_abs"].append(float(max((q["out"] - q0["out"]).abs().max(),
                                                            (q["out_cls"] - q0["out_cls"]).abs().max())))
            dpost = {"reg": (e["post"] - e0["post"]).double(), "cls": (e["post_cls"] - e0["post_cls"]).double()}
            dout = {"reg": (q["out"] - q0["out"]).double(), "cls": (q["out_cls"] - q0["out_cls"]).double()}
            stages = {f"upstream_window:{u}": float((xw[u] - xw0[u]).mean()) for u in self.upstream}
            stages.update({"projection_pre_hardswish": float(e["z"][T, 1, 1] - e0["z"][T, 1, 1]),
                           "projection_pre_hardswish_window_mean": float((e["z"][T] - e0["z"][T]).mean()),
                           "hardswish": float(e["f"][T, 1, 1] - e0["f"][T, 1, 1]),
                           "hardswish_window_mean": float((e["f"][T] - e0["f"][T]).mean()),
                           "gate_pre_relu6": float(e[hk][T] - e0[hk][T]),
                           "post_relu6": float(e[pk][T] - e0[pk][T]),
                           "cls_gate_pre_relu6": float(e["h_cls"][T] - e0["h_cls"][T]),
                           "cls_post_relu6": float(e["post_cls"][T] - e0["post_cls"][T])})
            reads = {}
            for r in self.readouts:
                contrib = dpost[r["head"]] * self.rvec[r["name"]]
                measured = readout_value(dout[r["head"]], r["rows"])
                s = float(contrib.sum())
                checks["accounting_max_abs"].append(abs(s - measured))
                reads[r["name"]] = {"measured": measured, "contribution_sum": s, "traced": float(contrib[T]),
                                    "accounting_error": abs(s - measured),
                                    "sets": {k: float(contrib[v].sum()) for k, v in self.sets.items()}}
            # protocol-independent quantities that the saved channel-229 records store, for replay comparison
            ref = {"d_gate": float(e["h"][229] - e0["h"][229]), "total_dw": float(dout["reg"][22]),
                   "total_dh": float(dout["reg"][23]),
                   "route_dw": float(dpost["reg"][229] * self.W["reg"][22, 229]),
                   "route_dh": float(dpost["reg"][229] * self.W["reg"][23, 229])}
            out["configs"][name] = {"stages": stages, "gate_change": float(e[hk][T] - e0[hk][T]),
                                    "readouts": reads, "ref229": ref, "spec": spec,
                                    # protocol-independent type-5 references (saved image-edit rows store these)
                                    "ref_t5": {"dw": float(dout["reg"][22]),
                                               "person_margin": float(dout["cls"][5 * NUM_CLASSES + 1]
                                                                      - dout["cls"][5 * NUM_CLASSES])},
                                    # traced channel's 3x3 windows (row-major), before and after Hardswish + mask
                                    **({"z_window": e["z"][T].flatten().tolist(),
                                        "f_window": e["f"][T].flatten().tolist()} if self.keep_windows else {})}
            out["vectors"]["h"][name] = e[hk].double()
            out["vectors"]["post"][name] = e[pk].double()
        return out

    def _check(self, e, q, checks):
        checks["explicit_vs_real_gate"].append(float((e["h"] - q["gate"]).abs().max()))
        checks["explicit_vs_real_reg_out"].append(float((e["out"] - q["out"]).abs().max()))
        checks["explicit_vs_real_cls_out"].append(float((e["out_cls"] - q["out_cls"]).abs().max()))

    def readout_weight(self, name, channel):
        return float(self.rvec[name][channel])

    def trace_params(self):
        """Depthwise 3x3 kernel and folded BatchNorm (scale, bias) of the traced head channel."""
        T = self.trace
        if self.trace_head == "reg":
            k, sc, b = self.circ.dw_w[T], self.circ.s_h[T], self.circ.dw_b[T]
        else:
            k, sc, b = self.cls_dw[T], self.cls_s[T], self.cls_b[T]
        return {"kernel": k.double().flatten().tolist(), "scale": float(sc), "bias": float(b),
                "head": self.trace_head, "channel": T}


# ------------------------------------------------------------------------------------------------ toy
class ToyTwoChannelHead:
    """research/toy_regression_head.py: torchvision _prediction_block with two hand-set channels.

    Interventions add values to the 3x3 window of chosen channels around the centre cell (2, 2).
    """
    name = "toy_two_channel_head"
    stage_names = ["upstream_window", "gate_pre_relu6", "post_relu6", "contribution", "head_output"]

    def __init__(self, protocol):
        import toy_regression_head as toy
        torch.set_grad_enabled(False)
        self.toy = toy
        self.head = toy.build_head()
        self.P = toy.fold(self.head)
        self.trace = protocol["trace"]["channel"]
        self.configs = protocol["intervention"]["configs"]
        self.readouts = expand_readouts(protocol["readout"])
        self.sets = {k: list(v) for k, v in protocol.get("channel_sets", {}).items()}
        self.rvec = {r["name"]: self.P["W_out"][0].double() for r in self.readouts}

    def image_state(self, iid):
        return {"image_id": iid}

    def _input(self, deltas):
        return self.toy.make_input({int(k): float(v) for k, v in deltas.items()})

    def measure_unit(self, st, unit, checks):
        r, c = self.toy.CELL
        T = self.trace
        x0 = self._input(unit.get("baseline", {}))
        h0e, p0e, o0e = self.toy.explicit(self.P, x0)
        h0r, h0u, o0r = self.toy.real(self.head, x0)
        out = {"unit": dict(unit), "g0": float(h0r[T, r, c]), "configs": {},
               "vectors": {"h_base": h0r[:, r, c].double(), "post_base": p0e[:, r, c].double(), "h": {}, "post": {}}}
        for name, deltas in self.configs.items():
            add = dict(unit.get("baseline", {}))
            if deltas != "identity":
                for k, v in deltas.items():
                    add[k] = add.get(k, 0.0) + float(v)
            x = self._input(add)
            he, pe, oe = self.toy.explicit(self.P, x)
            hr, hu, orr = self.toy.real(self.head, x)
            checks["explicit_vs_real_gate"].append(float((he - hr).abs().max()))
            checks["explicit_vs_real_reg_out"].append(float((oe - orr).abs().max()))
            # in-place ReLU6: the uncloned hook storage must hold post-activation values
            checks["inplace_hook_holds_post"].append(float((hu - F.relu6(hr)).abs().max()))
            if deltas == "identity":
                checks["identity_max_abs"].append(float((orr - o0r).abs().max()))
            dpost = (pe[:, r, c] - p0e[:, r, c]).double()
            reads = {}
            for ro in self.readouts:
                contrib = dpost * self.rvec[ro["name"]]
                measured = float(orr[0, r, c] - o0r[0, r, c])
                s = float(contrib.sum())
                checks["accounting_max_abs"].append(abs(s - measured))
                reads[ro["name"]] = {"measured": measured, "contribution_sum": s, "traced": float(contrib[T]),
                                     "per_channel": contrib.tolist(), "accounting_error": abs(s - measured),
                                     "sets": {k: float(contrib[v].sum()) for k, v in self.sets.items()}}
            out["configs"][name] = {
                "stages": {**{f"upstream_window:{k}": float(v) for k, v in add.items()},
                           "gate_pre_relu6": float(hr[T, r, c] - h0r[T, r, c]),
                           "post_relu6": float(pe[T, r, c] - p0e[T, r, c]),
                           "uncloned_hook_value": float(hu[T, r, c]), "cloned_pre_value": float(hr[T, r, c])},
                "gate_change": float(hr[T, r, c] - h0r[T, r, c]), "readouts": reads}
            out["vectors"]["h"][name] = hr[:, r, c].double()
            out["vectors"]["post"][name] = pe[:, r, c].double()
        return out

    def readout_weight(self, name, channel):
        return float(self.rvec[name][channel])


ENGINES = {SSDLiteFirstHeads.name: SSDLiteFirstHeads, ToyTwoChannelHead.name: ToyTwoChannelHead}


def new_checks():
    return {k: [] for k in ["explicit_vs_real_gate", "explicit_vs_real_reg_out", "explicit_vs_real_cls_out",
                            "accounting_max_abs", "identity_max_abs", "inplace_hook_holds_post"]}


def max_checks(checks):
    return {k: (max(v) if v else None) for k, v in checks.items()}
