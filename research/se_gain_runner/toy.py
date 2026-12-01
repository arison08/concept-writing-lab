"""Toy check: three small networks built from torchvision's SqueezeExcitation, each with a known answer.

Images are 1 x 16 x 16: a 4 x 4 centre patch and a surround ring outside the middle 8 x 8 (a 2 px gap).
Feature map h has two channels: centre luminance (plus a bias inside the centre mask) and surround energy.
se1's channel-0 gain reads the pooled surround energy; se2's channel-0 gain reads pooled gated centre signal.
  gain   R = sum of gated centre signal. Every interaction runs through gains:
         expected clamp(all) = 0 and both swaps recreate I exactly (case 1).
  local  gains constant; R = relu(centre + surround - theta). Interaction is local:
         expected clamp(all) leaves I unchanged and both swaps give 0 (case 3).
  conj   R = gated centre x surround energy read locally; gain needed but not sufficient:
         expected clamp(all) shrinks I, forward swap gives 0, reverse swap partly recreates (case 2).
The same arm construction, hooks, provenance records and scoring as the detector run are used, so the toy also
checks identity replacement, hook removal, and that a block downstream of a clamped block recomputes.
"""
import torch
from torch import nn
from torchvision.ops.misc import SqueezeExcitation

from se_gain_runner import analysis, engine
from se_gain_runner.gains import GainHooks, se_modules

H = 16


def masks():
    i = torch.arange(H, dtype=torch.float32) + 0.5 - H / 2
    y, x = torch.meshgrid(i, i, indexing="ij")
    cheb = torch.maximum(y.abs(), x.abs())
    return (cheb < 2).float(), (cheb >= 4).float()


class Toy(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.cmask, self.smask = masks()
        self.bias_c = 0.5 if kind == "gain" else 0.0
        self.se1 = SqueezeExcitation(2, 2, scale_activation=nn.Hardsigmoid)
        self.se2 = SqueezeExcitation(2, 2, scale_activation=nn.Hardsigmoid)
        with torch.no_grad():
            for se in (self.se1, self.se2):
                for p in se.parameters():
                    p.zero_()
            self.se1.fc1.weight[1, 1] = 4.0                  # squeeze unit 1 = 4 * mean surround energy
            self.se1.fc2.weight[0, 1] = 0.0 if kind == "local" else 2.0
            self.se1.fc2.bias[:] = torch.tensor([-1.0, 3.0])  # channel 1 gain = 1
            if kind == "gain":
                self.se2.fc1.weight[0, 0] = 10.0
                self.se2.fc2.weight[0, 0] = 10.0
                self.se2.fc2.bias[:] = torch.tensor([-2.0, 3.0])
            else:
                self.se2.fc2.bias[:] = torch.tensor([3.0, 3.0])

    def pre(self, img):
        return torch.cat([img * self.cmask + self.bias_c * self.cmask, img.square() * self.smask], 1)

    def forward(self, img):
        h = self.se2(self.se1(self.pre(img)))
        c, s = h[:, 0].sum((1, 2)), h[:, 1].sum((1, 2))
        if self.kind == "gain":
            r = c
        elif self.kind == "local":
            r = torch.relu(c + s - 100.0)
        else:
            r = c * s
        return {"readouts": {"R": r}, "full": {"h": h, "R": r}}


def images():
    cm, sm = masks()
    z = torch.zeros(1, H, H)
    return {"control": z, "center": z + cm, "surround": z + sm, "center+surround": z + cm + sm}


EXPECT = {"gain": "case1", "local": "case3", "conj": "case2"}


@torch.no_grad()
def run(bars):
    out, ok = {}, True
    for kind, expected in EXPECT.items():
        model = Toy(kind).eval()
        mods = se_modules(model)
        sets = [("se1", ["se1"]), ("se2", ["se2"]), ("all", ["se1", "se2"])]
        names = [s for s, _ in sets]
        imgs = images()
        fwd = lambda xs: model(torch.stack(xs))
        arms = engine.dedupe(engine.unit_arms("control", "center", "surround", "center+surround", names))
        rec, nat, _, checks = engine.run_arms(fwd, model, mods, imgs, arms, sets, batch=5)
        vals = engine.unit_values(rec, "control", "center", "surround", "center+surround", names, "R")
        table = analysis.score([{"image_id": 0, "values": {"R": vals}}], ["R"], names, bars, 0, 0)["R"]
        # downstream recompute: with se1 clamped to the control's gain, se2 must recompute from the clamped input
        key = engine.arm_key("center+surround", "se1", "control")
        g1 = nat["control"]["se1"]
        manual = model.se2._scale(model.pre(imgs["center+surround"][None]) * g1[None, :, None, None])[0, :, 0, 0]
        with GainHooks(mods, [{"se1": g1}]) as h:
            model(imgs["center+surround"][None])
        recompute_dev = float((h.applied["se2"][0] - manual).abs().max())
        shifted = rec[key]["gains"]["se2"]["dev_own"]
        r = {"expected": expected, "reading_all": table["all:reading"],
             "I": vals["I"], "Iclamp_all": vals["all:Iclamp"], "Gf_all": vals["all:Gf"], "Gr_all": vals["all:Gr"],
             "readings_by_set": {s: table[f"{s}:reading"] for s in names},
             "identity_full_max_abs": checks["identity_full_max_abs"],
             "applied_vs_donor_max_abs": checks["applied_vs_donor_max_abs"], "hooks_left_max": checks["hooks_left_max"],
             "se2_recompute_vs_manual_max_abs": recompute_dev, "se2_shift_when_se1_clamped": shifted}
        exact = {"gain": abs(vals["all:Iclamp"]) < 1e-4 and abs(vals["all:Gf"] - vals["I"]) < 1e-4
                 and abs(vals["all:Gr"] - vals["I"]) < 1e-4,
                 "local": abs(vals["all:Iclamp"] - vals["I"]) < 1e-4 and abs(vals["all:Gf"]) < 1e-4,
                 "conj": abs(vals["all:Gf"]) < 1e-4 and 0 < vals["all:Gr"] < vals["I"]}[kind]
        r["closed_form_ok"] = exact
        r["pass"] = (exact and r["reading_all"] == expected and r["identity_full_max_abs"] == 0.0
                     and r["applied_vs_donor_max_abs"] == 0.0 and r["hooks_left_max"] == 0
                     and recompute_dev < 1e-6 and (kind != "gain" or shifted > 1e-3))
        ok &= r["pass"]
        out[kind] = r
    return {"pass": bool(ok), "toys": out}
