"""Test whether FCOS C5 block 2 commutes with cross-grid alignment.

For each recipient direction, the donor's layer4 block-1 output is aligned to the recipient C5 grid and the
recipient's block 2 runs on it (align-then-run). Alternatively, block 2 runs on the donor grid and its output
is aligned (run-then-align). Intermediate arms move the alignment point through the bottleneck, so the gap
between the two orders telescopes into one term per operation: ReLU 1, the 3x3 convolution, ReLU 2, the
residual addition and the final ReLU. A round-trip control repeats the comparison with the recipient's own
block-1 features moved to the donor grid, so no natural resize change is present. Nearest and bilinear
alignment share one support. Synthetic checks and a one-stride translation control use exact integer
alignment. Recipient FPN routing, frozen classification GroupNorm moments, centerness and boxes stay fixed.
"""
import argparse
import copy
import hashlib
import inspect
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torchvision
from torch.nn import functional as F
from torchvision.models import resnet as tv_resnet

import fcos_aug_pilot as pilot
import fcos_c5_blocks as blk
import fcos_c5_routing as route
import fcos_fpn_direction as fpn
import fcos_fpn_groupnorm as gn
import fcos_mechanism as mech
from phase_engine.store import digest_of_shards

OUT = pilot.REPO / "research/audit/fcos_c5_commute"
MODES = ("bilinear", "nearest")
LEVELS = (0, 1)
# Native bottleneck states, in order. x is block 2's input (block 1's output), y is its output.
STATES = ("x", "c1", "a1", "c2", "n2", "a2", "m", "z", "y")
CHAIN = ("x", "a1", "c2", "a2", "z", "y")
STEPS = ("relu1", "conv2", "relu2", "add", "relu_out")      # CHAIN[i] -> CHAIN[i + 1]
LINEAR_PAIRS = (("x", "c1"), ("c2", "n2"), ("a2", "m"), ("m", "z"))
NAT = [f"at_{s}" for s in CHAIN]
RT = [f"rt_{s}" for s in CHAIN]
LOGIT_ARMS = NAT + ["teacher"] + RT + ["rt_teacher"]
TRANS_ARMS = ("t_x", "t_y", "t_teacher")
REL_TOL = 1e-4
SYN_TOL = 1e-9
BOOT = 5000

STEP_FN = {
    "c1": lambda b, v, s: b.bn1(b.conv1(v)),
    "a1": lambda b, v, s: v.relu(),
    "c2": lambda b, v, s: b.conv2(v),
    "n2": lambda b, v, s: b.bn2(v),
    "a2": lambda b, v, s: v.relu(),
    "m": lambda b, v, s: b.bn3(b.conv3(v)),
    "z": lambda b, v, s: v + s,
    "y": lambda b, v, s: v.relu(),
}


# ------------------------------------------------------------------------------------------------ block algebra
def check_block(block):
    """The installed torchvision Bottleneck must match the explicit state sequence used here."""
    expect = ["self.conv1(x)", "self.bn1(out)", "self.relu(out)", "self.conv2(out)", "self.bn2(out)",
              "self.relu(out)", "self.conv3(out)", "self.bn3(out)", "out += identity", "out = self.relu(out)"]
    src = inspect.getsource(tv_resnet.Bottleneck.forward)
    at = 0
    for e in expect:
        at = src.find(e, at)
        if at < 0:
            raise RuntimeError("Installed Bottleneck.forward differs from the replayed sequence")
        at += len(e)
    if (block.downsample is not None or block.conv2.stride != (1, 1) or block.conv2.kernel_size != (3, 3)
            or block.conv2.padding != (1, 1) or block.conv2.dilation != (1, 1)
            or block.conv1.kernel_size != (1, 1) or block.conv3.kernel_size != (1, 1)
            or not block.relu.inplace):
        raise RuntimeError("Unexpected layer4 block 2")
    return hashlib.sha256(src.encode()).hexdigest()


def states(block, x):
    out, v = {"x": x}, x
    for name in STATES[1:]:
        v = STEP_FN[name](block, v, x)
        out[name] = v
    return out


def resume(block, state, value, skip):
    v = value
    for name in STATES[STATES.index(state) + 1:]:
        v = STEP_FN[name](block, v, skip)
    return v


def chain(block, rec, donor, transfer, prefix_valid, s2, names=STATES):
    """Block-2 outputs on the recipient grid with alignment inserted at each named donor state.

    States before conv2 feed a 3x3 stencil, so they are filled over the aligned prefix support. Later states
    only feed pointwise operations and need S2. The skip uses the aligned donor input in every arm.
    """
    skip = torch.where(prefix_valid, transfer(donor["x"]), rec["x"])
    out = {}
    for s in names:
        if s == "x":
            value = skip
        else:
            region = prefix_valid if STATES.index(s) < STATES.index("c2") else s2
            value = torch.where(region, transfer(donor[s]), rec[s])
        out[s] = torch.where(s2, resume(block, s, value, skip), rec["y"])
    return out, skip


def erode(mask):
    return blk.propagate(mask)


def dilate(mask):
    return F.max_pool2d(mask[None, None].float(), 3, stride=1, padding=1)[0, 0].bool()


def support(valid, source, target, mode):
    return route.align(valid[None, None].float(), valid, source, target, 2, mode)[1]


def move(values, source, target, mode):
    if values.dtype == torch.float64:          # synthetic checks: same grid formula, evaluated in float64
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            grid = route.grid_for(source, target, 2, values.device)
        finally:
            torch.set_default_dtype(previous)
        return F.grid_sample(values, grid, mode=mode, padding_mode="border", align_corners=True)
    return route.align(values, torch.ones(values.shape[-2:], dtype=torch.bool, device=values.device),
                       source, target, 2, mode)[0]


def shift_up_left(v):
    out = torch.zeros_like(v)
    out[..., :-1, :-1] = v[..., 1:, 1:]
    return out


def rel_max(a, b, mask, scale):
    if not mask.any():
        return 0.0
    return float((a - b)[0][:, mask].abs().max() / max(float(scale), 1e-12))


def ss(a, mask):
    return float(a[0][:, mask].double().square().sum()) if mask.any() else 0.0


# ------------------------------------------------------------------------------------------------ supports
def side_supports(r, d, device):
    """One block-2 output support shared by natural and round-trip arms under both interpolations."""
    rm, dm = route.real_mask(r, 2, device), route.real_mask(d, 2, device)
    s2, refs, per_mode = [], [], {}
    for mode in MODES:
        vx = support(dm, d, r, mode)                      # aligned donor block input
        vy = support(erode(dm), d, r, mode)               # donor block output, its 3x3 input inside the image
        vref = support(erode(erode(dm)), d, r, mode)      # donor block-3 output
        wd = support(rm, r, d, mode)                      # recipient block input on the donor grid
        ux = support(wd, d, r, mode)
        uy = support(erode(wd), d, r, mode)
        uref = support(erode(erode(wd)), d, r, mode)
        per_mode[mode] = {"vx": vx, "wd": wd, "ux": ux}
        s2 += [erode(vx), vy, erode(ux), uy]
        refs += [vref, uref]
    S2 = torch.stack(s2).all(0)
    S3 = erode(S2) & torch.stack(refs).all(0)
    return SimpleNamespace(rm=rm, dm=dm, S2=S2, S3=S3, mode=per_mode)


def level_masks(r, s3):
    masks = {}
    for level in LEVELS:
        _, keep = route.route(torch.zeros((1, 1) + s3.shape, device=s3.device), s3, r, level)
        masks[level] = erode(keep)
    return masks


def to_levels(model, r, fields, clean_b3):
    """Recipient C5 projection, nearest routing and 3x3 smoothing of each block-3 field change."""
    net = model.backbone.fpn
    project = lambda f: net.get_result_from_inner_blocks(f, -1)
    clean = project(clean_b3)
    out = {level: {} for level in LEVELS}
    for name, value in fields.items():
        delta = project(value) - clean
        for level in LEVELS:
            z, _ = route.route(delta, torch.ones(delta.shape[-2:], dtype=torch.bool, device=delta.device),
                               r, level)
            out[level][name] = F.conv2d(z, net.layer_blocks[level][0].weight, padding=1)
    return out


def footprint(kept, shapes, device):
    """C5 block-2 output cells that feed the kept P3/P4 patch cells through block 3, routing and smoothing."""
    f = torch.zeros(shapes[2], dtype=torch.bool, device=device)
    for level, (y, x) in kept.items():
        m = torch.zeros(shapes[level], dtype=torch.bool, device=device)
        m[y, x] = True
        ys, xs = dilate(m).nonzero().unbind(1)
        k = 2 ** (2 - level)
        f[ys // k, xs // k] = True
    return dilate(f)


# ------------------------------------------------------------------------------------------------ synthetic checks
def synthetic_checks(native_block, device):
    """Algebraic checks in float64 on a copy of the real block 2 weights."""
    return _synthetic(copy.deepcopy(native_block).double(), device)


def _synthetic(block, device):
    g = torch.Generator().manual_seed(fpn.SEED)
    REL_TOL = SYN_TOL
    ch = block.conv1.in_channels

    def fake(shape, spacing, orig_hw):
        return SimpleNamespace(shapes=[None, None, shape], orig_hw=orig_hw,
                               spacing_orig=lambda i: (spacing, spacing))

    def rand(shape):
        return torch.randn((1, ch) + shape, generator=g, dtype=torch.float64).relu().to(device)

    out = {}
    r = fake((10, 12), 32.0, (270, 330))
    d = fake((12, 15), 32.0 / 1.2, (270, 330))
    rm, dm = route.real_mask(r, 2, device), route.real_mask(d, 2, device)
    if rm.all() or dm.all():
        raise RuntimeError("Synthetic grids should include unsupported cells")
    xr, xd = rand((10, 12)), rand((12, 15))
    rec = states(block, xr)
    if not torch.equal(rec["y"], block(xr.clone())):
        raise RuntimeError("Explicit bottleneck replay differs from the native block")

    for mode in MODES:
        vx, vy = support(dm, d, r, mode), support(erode(dm), d, r, mode)
        s2 = erode(vx) & vy
        if not s2.any():
            raise RuntimeError("Synthetic support is empty")
        T = lambda v: move(v, d, r, mode)
        # Constant field: every alignment order must agree on interior support.
        const = torch.rand(ch, generator=g, dtype=torch.float64).to(device)[None, :, None, None].expand(1, ch, 12, 15).contiguous()
        arms, _ = chain(block, rec, states(block, const), T, vx, s2)
        scale = arms["y"][0][:, s2].abs().max()
        out[f"constant_{mode}"] = max(rel_max(arms[s], arms["y"], s2, scale) for s in STATES)
        # Fractional scale, random field: linear steps commute; with nearest every pointwise step commutes.
        don = states(block, xd)
        arms, skip = chain(block, rec, don, T, vx, s2)
        scale = (arms["y"] - rec["y"])[0][:, s2].abs().max()
        out[f"linear_{mode}"] = max(rel_max(arms[a], arms[b], s2, scale) for a, b in LINEAR_PAIRS)
        relu = max(rel_max(arms[a], arms[b], s2, scale) for a, b in (("c1", "a1"), ("n2", "a2"), ("z", "y")))
        conv = rel_max(arms["a1"], arms["c2"], s2, scale)
        out[f"relu_steps_{mode}"], out[f"conv2_step_{mode}"] = relu, conv
        if mode == "nearest" and relu > REL_TOL:
            raise RuntimeError("Nearest alignment must commute with pointwise operations")
        if mode == "bilinear" and (relu < 1e-3 or conv < 1e-3):
            raise RuntimeError("Decomposition failed to detect a non-commuting operation")
        if out[f"constant_{mode}"] > REL_TOL or out[f"linear_{mode}"] > REL_TOL:
            raise RuntimeError(f"Synthetic commutation failed ({mode}): {out}")
        # Locality: values outside the supports cannot reach S2.
        xd2 = torch.where(dm, xd, xd + 5 * rand((12, 15)))
        xr2 = torch.where(vx, xr, xr + 5 * rand((10, 12)))
        moved, _ = chain(block, states(block, xr2), states(block, xd2), T, vx, s2)
        out[f"locality_{mode}"] = max(rel_max(moved[s], arms[s], s2, scale) for s in STATES)
        if out[f"locality_{mode}"] > REL_TOL:
            raise RuntimeError("Unsupported cells leaked into the shared support")
        # Same-grid identity through the production sampler.
        same, ok = move(xr, r, r, mode), rm
        out[f"identity_values_{mode}"] = rel_max(same, xr, ok, xr.abs().max())
        arms, _ = chain(block, rec, rec, lambda v: move(v, r, r, mode), ok, erode(ok))
        out[f"identity_block_{mode}"] = max(rel_max(arms[s], rec["y"], erode(ok), rec["y"].abs().max())
                                            for s in STATES)
        if mode == "nearest" and not torch.equal(same[0][:, ok], xr[0][:, ok]):
            raise RuntimeError("Nearest same-grid identity is not exact")
        if out[f"identity_values_{mode}"] > SYN_TOL or out[f"identity_block_{mode}"] > REL_TOL:
            raise RuntimeError("Same-grid identity failed")

    # Integer shift: the sampler equals indexing, and the block commutes only away from padding.
    dy, dx = 2, 3
    src = rand((12, 15))
    yy, xx = torch.meshgrid(torch.arange(10, device=device) + dy, torch.arange(12, device=device) + dx,
                            indexing="ij")
    grid = torch.stack((2 * xx.double() / 14 - 1, 2 * yy.double() / 11 - 1), -1)[None]
    index = lambda v: v[..., dy:dy + 10, dx:dx + 12]
    for mode in MODES:
        sampled = F.grid_sample(src, grid, mode=mode, padding_mode="border", align_corners=True)
        out[f"shift_sampler_{mode}"] = float((sampled - index(src)).abs().max() / src.abs().max())
        if out[f"shift_sampler_{mode}"] > SYN_TOL:
            raise RuntimeError("Sampler at integer offsets differs from indexing")
    full = torch.ones((10, 12), dtype=torch.bool, device=device)
    s2 = erode(full) & index(erode(torch.ones((12, 15), dtype=torch.bool, device=device)))
    arms, _ = chain(block, rec, states(block, src), index, full, s2)
    scale = arms["y"][0][:, s2].abs().max()
    out["shift_interior"] = max(rel_max(arms[s], arms["y"], s2, scale) for s in STATES)
    a_open, _ = chain(block, rec, states(block, src), index, full, full, ("x", "y"))
    out["shift_padding_rim"] = rel_max(a_open["x"], a_open["y"], full & ~s2, scale)
    if out["shift_interior"] > REL_TOL:
        raise RuntimeError("Integer shift does not commute on interior support")
    if out["shift_padding_rim"] < 1e-3:
        raise RuntimeError("Padding rim should break integer-shift equivalence")
    return out


# ------------------------------------------------------------------------------------------------ native capture
def capture(model, image, checks):
    block = model.backbone.body.layer4[1]
    pre = {"bn1": [], "bn2": [], "bn3": []}
    with ExitStack() as stack:
        for name in pre:
            def hook(_m, _a, value, name=name):
                pre[name].append(value.clone())     # before the in-place ReLU or residual add mutates it
            stack.enter_context(getattr(block, name).register_forward_hook(hook))
        blocks, runs, maps, traces, features = blk.capture(model, image, checks)
    for j, side in enumerate(runs):
        clean = features[side][0]
        st = states(block, clean[1])
        if not (torch.equal(st["y"], clean[2]) and torch.equal(st["c1"], pre["bn1"][j])
                and torch.equal(st["n2"], pre["bn2"][j]) and torch.equal(st["m"], pre["bn3"][j])):
            raise RuntimeError("Explicit block-2 states differ from native intermediates")
        if not torch.equal(blocks[2](st["y"]), clean[3]):
            raise RuntimeError("Clean block-3 suffix differs")
        checks["native_block2_exact"] += 1
    return blocks, runs, maps, traces, features


def body_states(model, tensor):
    layer = model.backbone.body.layer4
    got = {}
    with ExitStack() as stack:
        stack.enter_context(layer[0].register_forward_pre_hook(lambda _m, a: got.__setitem__(0, a[0])))
        for i, b in enumerate(layer, 1):
            stack.enter_context(b.register_forward_hook(lambda _m, _a, v, i=i: got.__setitem__(i, v)))
        model.backbone.body(tensor)
    return [got[i] for i in range(4)]


# ------------------------------------------------------------------------------------------------ per-side fields
def side_fields(model, blocks, runs, features, side, mode, checks):
    block, block3 = blocks[1], blocks[2]
    other = "resize" if side == "orig" else "orig"
    r, d = runs[side], runs[other]
    rb, db = features[side][0], features[other][0]
    sup = side_supports(r, d, rb[1].device)
    S2, S3 = sup.S2, sup.S3
    pm = sup.mode[mode]
    rec, don = states(block, rb[1]), states(block, db[1])
    T = lambda v: move(v, d, r, mode)
    nat, skip = chain(block, rec, don, T, pm["vx"], S2)
    # Round trip: recipient block-1 features on the donor grid, propagated there, then aligned back.
    xt = torch.where(pm["wd"], move(rb[1], r, d, mode), db[1])
    trip = states(block, xt)
    rt, _ = chain(block, rec, trip, T, pm["ux"], S2)
    change = nat["y"] - rec["y"]
    scale = change[0][:, S2].abs().max() if S2.any() else torch.tensor(1.0)
    checks["linear_step_max_rel"] = max(checks["linear_step_max_rel"],
                                        *(rel_max(nat[a], nat[b], S2, scale) for a, b in LINEAR_PAIRS),
                                        *(rel_max(rt[a], rt[b], S2, scale) for a, b in LINEAR_PAIRS))
    relu = max(rel_max(nat[a], nat[b], S2, scale) for a, b in (("c1", "a1"), ("n2", "a2"), ("z", "y")))
    checks[f"pointwise_relu_step_max_rel_{mode}"] = max(checks[f"pointwise_relu_step_max_rel_{mode}"], relu)
    # Paired residual-path and skip-path checks on S2.
    a_states = {"x": skip}
    v = skip
    for name in STATES[1:]:
        v = STEP_FN[name](block, v, skip)
        a_states[name] = v
    if not torch.equal(torch.where(S2, a_states["y"], rec["y"]), nat["x"]):
        raise RuntimeError("Align-then-run arm differs from its explicit replay")
    skip_swap = (a_states["m"] + T(don["x"])).relu()
    if S2.any() and not torch.equal(skip_swap[0][:, S2], nat["x"][0][:, S2]):
        raise RuntimeError("Skip-path swap changed the align-then-run output")
    checks["skip_swap_exact"] += 1
    main_swap = (T(don["m"]) + skip).relu()
    checks["main_swap_vs_add_arm_max_rel"] = max(checks["main_swap_vs_add_arm_max_rel"],
                                                 rel_max(torch.where(S2, main_swap, rec["y"]), nat["z"], S2, scale))
    # Same-grid identity on the native recipient.
    same, ok = route.align(rb[1], sup.rm, r, r, 2, mode)
    checks["identity_values_max_rel"] = max(checks["identity_values_max_rel"],
                                            rel_max(same, rb[1], ok, rb[1].abs().max()))
    ident, _ = chain(block, rec, rec, lambda v: move(v, r, r, mode), ok, erode(ok), ("x", "y"))
    checks["identity_block2_max_rel"] = max(checks["identity_block2_max_rel"],
                                            *(rel_max(ident[s], rec["y"], erode(ok), rec["y"].abs().max())
                                              for s in ("x", "y")))
    b3 = {f"at_{s}": block3(nat[s]) for s in CHAIN}
    b3["teacher"] = torch.where(S3, T(db[3]), rb[3])
    b3.update({f"rt_{s}": block3(rt[s]) for s in CHAIN})
    b3["rt_teacher"] = torch.where(S3, T(block3(trip["y"])), rb[3])
    id_s3 = erode(erode(ok))
    b3["identity_x"], b3["identity_y"] = block3(ident["x"]), block3(ident["y"])
    b2 = {"nat": nat, "rt": rt, "rec": rec["y"], "main_A": torch.where(S2, a_states["m"], rec["m"]),
          "main_B": torch.where(S2, T(don["m"]), rec["m"])}
    side_sums = {"cells": int(S2.sum()), "change": ss(change, S2), "gap": ss(nat["x"] - nat["y"], S2),
                 "rt_gap": ss(rt["x"] - rt["y"], S2)}
    return SimpleNamespace(sup=sup, b2=b2, b3=b3, clean_b3=rb[3], id_s3=id_s3, side_sums=side_sums)


def translation_fields(model, blocks, run, features, image, checks):
    """Whole-image input shift by one C5 stride at the original size; interior cells aligned by indexing."""
    block, block3 = blocks[1], blocks[2]
    images, _ = model.transform([image])
    tensor = images.tensors
    sy, sx = run.stride[2]
    if (sy, sx) != (32, 32) or tuple(tensor.shape[-2:]) != tuple(run.padded_hw) \
            or tuple(images.image_sizes[0]) != tuple(run.input_hw):
        raise RuntimeError("Unexpected original-size transform for translation control")
    native = body_states(model, tensor)
    if any(not torch.equal(a, b) for a, b in zip(native, features["orig"][0], strict=True)):
        raise RuntimeError("Direct backbone replay differs from the captured recipient states")
    shifted = torch.zeros_like(tensor)
    shifted[..., sy:, sx:] = tensor[..., :-sy, :-sx]
    donor = body_states(model, shifted)
    rb = features["orig"][0]
    rm = route.real_mask(run, 2, tensor.device)
    dm = torch.zeros_like(rm)
    dm[1:, 1:] = rm[:-1, :-1]
    vx = shift_up_left(dm)
    S2 = erode(vx) & shift_up_left(erode(dm))
    S3 = erode(S2) & shift_up_left(erode(erode(dm)))
    rec, don = states(block, rb[1]), states(block, donor[1])
    arms, _ = chain(block, rec, don, shift_up_left, vx, S2)
    scale = (arms["y"] - rec["y"])[0][:, S2].abs().max() if S2.any() else torch.tensor(1.0)
    gap = max(rel_max(arms[s], arms["y"], S2, scale) for s in STATES)
    checks["translation_block2_max_rel"] = max(checks["translation_block2_max_rel"], gap)
    checks["translation_runs"] += 1
    b3 = {"t_x": block3(arms["x"]), "t_y": block3(arms["y"]),
          "t_teacher": torch.where(S3, shift_up_left(donor[3]), rb[3])}
    return SimpleNamespace(S2=S2, S3=S3, b2=arms, rec=rec["y"], b3=b3, clean_b3=rb[3],
                           side_sums={"support_cells": int(S2.sum()), "c5_cells": int(rm.sum()),
                                      "cells": int(S2.sum()), "change": ss(arms["y"] - rec["y"], S2),
                                      "gap": ss(arms["x"] - arms["y"], S2)})


# ------------------------------------------------------------------------------------------------ replay helpers
def postprocess(run, anns, gi, keys, values, checks):
    ov = {k: {"cls": v} for k, v in zip(keys, values, strict=True)}
    tr = mech.replay(run, ov)
    other = torch.ones(run.K, dtype=torch.bool, device=run.cls[0].device)
    other[pilot.PERSON] = False
    if tr.box_ov:
        raise RuntimeError("Replay changed geometry")
    for l in range(run.L):
        if not torch.equal(tr.ctr_eff[l], run.ctr[l]) or not torch.equal(tr.cls_eff[l][:, other], run.cls[l][:, other]):
            raise RuntimeError("Replay changed centerness or an unselected class logit")
        moved = set((tr.cls_eff[l][:, pilot.PERSON] != run.cls[l][:, pilot.PERSON]).nonzero()[:, 0].tolist())
        if not moved <= {loc for ll, loc in keys if ll == l}:
            raise RuntimeError("Replay changed an unselected person logit")
    checks["replays_fixed"] += 1
    t = mech.target(mech.match(tr, anns), gi)
    return {"success": t["success"], "matched": t["matched"], "score": t["score"]}, tr


def patch_logits(head, base, stats, changes, names, y, x, idx):
    out = {}
    for name in names:
        z = base.clone()
        z[0, :, y, x] += changes[name][0, :, y, x]
        p, _ = gn.logits(head, z, stats)
        out[name] = p.flatten()[idx]
    return out


def evaluate_patch(head, run, runs_other, maps, stats, side, members, masks, changes, names, device):
    """Shared candidate patch cells for one recipient; returns per-level logits and kept cells."""
    results, kept, total = [], {}, 0
    for level in LEVELS:
        keys = [key for key in members if key[0] == level]
        if not keys:
            continue
        geo = fpn.geometry(run, runs_other, keys, level, device)
        if geo is None:
            continue
        y, x, _ = geo
        keep = masks[level][y, x]
        total += len(keep)
        if not keep.any():
            continue
        y, x = y[keep], x[keep]
        kept[level] = (y, x)
        idx = torch.tensor([k[1] for k in keys], device=device)
        logits = {"baseline": run.cls[level][idx, pilot.PERSON]}
        logits.update(patch_logits(head, maps[side][level], stats[side, level], changes[level], names, y, x, idx))
        results.append((keys, logits))
    return results, kept, total


# ------------------------------------------------------------------------------------------------ measurement
def new_checks():
    return {"backbone_runs": 0, "routing_2x_checks": 0, "native_block2_exact": 0, "classification_exact": 0,
            "baseline_replay_exact": 0, "replays_fixed": 0, "skip_swap_exact": 0, "translation_runs": 0,
            "linear_step_max_rel": 0.0, "pointwise_relu_step_max_rel_bilinear": 0.0,
            "pointwise_relu_step_max_rel_nearest": 0.0, "main_swap_vs_add_arm_max_rel": 0.0,
            "identity_values_max_rel": 0.0, "identity_block2_max_rel": 0.0, "identity_logit_max_abs": 0.0, "translation_block2_max_rel": 0.0}


def measure(model, coco, device, iid, rule, mode, translate):
    saved = fpn.load_record(iid)
    cases = fpn.cases(saved, {"resize_only", "neither"}, rule)
    checks = new_checks()
    out = {"image_id": iid, "cases": [], "checks": checks, "sides": {}}
    if not cases:
        return out
    saved, image = fpn.image_input(coco, iid, device)
    blocks, runs, maps, traces, features = capture(model, image, checks)
    for side, run in runs.items():
        shapes = run.shapes
        if any(shapes[l] != (2 * shapes[l + 1][0], 2 * shapes[l + 1][1]) for l in LEVELS):
            raise RuntimeError("P3/P4 routing is not exact 2x replication")
        checks["routing_2x_checks"] += 1
    head = model.head.classification_head
    stats = {}
    for side, run in runs.items():
        for level in LEVELS:
            logits, stats[side, level] = gn.logits(head, maps[side][level])
            if not torch.equal(logits.flatten(), run.cls[level][:, pilot.PERSON]):
                raise RuntimeError("Classification replay differs")
            checks["classification_exact"] += 1
    prepared = {}
    for side, run in runs.items():
        f = side_fields(model, blocks, runs, features, side, mode, checks)
        f.masks = level_masks(run, f.sup.S3)
        f.changes = to_levels(model, run, f.b3, f.clean_b3)
        id_masks = level_masks(run, f.id_s3)
        for level in LEVELS:
            for name in ("identity_x", "identity_y"):
                z = maps[side][level] + torch.where(id_masks[level], f.changes[level][name], 0.0)
                p, _ = gn.logits(head, z, stats[side, level])
                diff = float((p.flatten() - run.cls[level][:, pilot.PERSON]).abs().max())
                checks["identity_logit_max_abs"] = max(checks["identity_logit_max_abs"], diff)
        prepared[side] = f
        out["sides"][side] = {"support_cells": int(f.sup.S2.sum()), "c5_cells": int(f.sup.rm.sum()),
                              **f.side_sums}
    trans = None
    if translate:
        trans = translation_fields(model, blocks, runs["orig"], features, image, checks)
        trans.masks = level_masks(runs["orig"], trans.S3)
        trans.changes = to_levels(model, runs["orig"], trans.b3, trans.clean_b3)
        out["sides"]["translation"] = trans.side_sums
    anns = saved["annotations"]
    matches = {side: mech.match(t, anns) for side, t in traces.items()}
    for obj in cases:
        pair = obj["correspondence"][rule]["pair"]
        for side, run in runs.items():
            other = "resize" if side == "orig" else "orig"
            f = prepared[side]
            gi = matches[side]["gt_ids"].index(obj["ann_id"])
            before = fpn.verify_base(matches[side], saved, side, gi, obj)
            members = mech.region_members(traces[side], tuple(pair[side]))
            row = {"ann_id": obj["ann_id"], "outcome": obj["outcome"], "side": side,
                   "base_success": before["success"], "base_score": before["score"]}
            results, kept, total = evaluate_patch(head, run, runs[other], maps, stats, side, members, f.masks,
                                                  f.changes, LOGIT_ARMS, device)
            row["cells"] = {"kept": sum(len(v[0]) for v in kept.values()), "total": total}
            if not results:
                row["dropped"] = True
                out["cases"].append(row)
                continue
            keys = [k for ks, _ in results for k in ks]
            logits = {name: torch.cat([v[name] for _, v in results]) for name in ["baseline"] + LOGIT_ARMS}
            row["keys"] = [list(k) for k in keys]
            row["logits"] = {k: v.tolist() for k, v in logits.items()}
            row["post"] = {}
            for name in ["baseline"] + LOGIT_ARMS:
                res, tr = postprocess(run, anns, gi, keys, logits[name], checks)
                if name == "baseline":
                    if not mech.exact_equal(tr.outputs(), run.native):
                        raise RuntimeError("Clean replay differs from native detections")
                    checks["baseline_replay_exact"] += 1
                row["post"][name] = res
            fp = footprint(kept, run.shapes, device) & f.sup.S2
            nat, rt, rec = f.b2["nat"], f.b2["rt"], f.b2["rec"]
            b2 = {"cells": int(fp.sum()), "change": ss(nat["y"] - rec, fp), "gap": ss(nat["x"] - nat["y"], fp),
                  "rt_change": ss(rt["y"] - rec, fp), "rt_gap": ss(rt["x"] - rt["y"], fp),
                  "main_gap": ss(f.b2["main_A"] - f.b2["main_B"], fp)}
            for step, (u, v) in zip(STEPS, zip(CHAIN, CHAIN[1:]), strict=True):
                b2[f"step_{step}"] = ss(nat[u] - nat[v], fp)
                b2[f"rt_step_{step}"] = ss(rt[u] - rt[v], fp)
            row["block2"] = b2
            if trans is not None and side == "orig":
                tres, tkept, ttotal = evaluate_patch(head, run, run, maps, stats, side, members, trans.masks,
                                                     trans.changes, TRANS_ARMS, device)
                t = {"cells": {"kept": sum(len(v[0]) for v in tkept.values()), "total": ttotal}}
                if tres:
                    tkeys = [k for ks, _ in tres for k in ks]
                    tl = {n: torch.cat([v[n] for _, v in tres]) for n in ("baseline",) + TRANS_ARMS}
                    t["logits"] = {k: v.tolist() for k, v in tl.items()}
                    t["post"] = {n: postprocess(run, anns, gi, tkeys, tl[n], checks)[0] for n in TRANS_ARMS}
                    tfp = footprint(tkept, run.shapes, device) & trans.S2
                    t["block2"] = {"cells": int(tfp.sum()), "change": ss(trans.b2["y"] - trans.rec, tfp),
                                   "gap": ss(trans.b2["x"] - trans.b2["y"], tfp)}
                row["translation"] = t
            out["cases"].append(row)
    return out


# ------------------------------------------------------------------------------------------------ scoring
def sq(a):
    return float(np.square(a).sum())


def case_sums(c):
    L = {k: np.asarray(v, dtype=np.float64) for k, v in c["logits"].items()}
    base, t, tr = L["baseline"], L["teacher"], L["rt_teacher"]
    s = {"zero": sq(base - t), "rt_zero": sq(base - tr), "n_loc": len(base), "cases": 1,
         "gap": sq(L["at_x"] - L["at_y"]), "rt_gap": sq(L["rt_x"] - L["rt_y"])}
    for a in CHAIN:
        s[f"mse_{a}"] = sq(L[f"at_{a}"] - t)
        s[f"rt_mse_{a}"] = sq(L[f"rt_{a}"] - tr)
        s[f"rt_base_{a}"] = sq(L[f"rt_{a}"] - base)
    for step, (u, v) in zip(STEPS, zip(CHAIN, CHAIN[1:]), strict=True):
        s[f"step_{step}"] = sq(L[f"at_{u}"] - L[f"at_{v}"])
        s[f"rt_step_{step}"] = sq(L[f"rt_{u}"] - L[f"rt_{v}"])
    score = lambda p: p["score"] if p["matched"] else 0.0
    s["score_diff"] = score(c["post"]["at_y"]) - score(c["post"]["at_x"])
    for k, v in c["block2"].items():
        s[f"b2_{k}"] = v
    return s


def trans_sums(t):
    L = {k: np.asarray(v, dtype=np.float64) for k, v in t["logits"].items()}
    base, ref = L["baseline"], L["t_teacher"]
    return {"zero": sq(base - ref), "mse_x": sq(L["t_x"] - ref), "mse_y": sq(L["t_y"] - ref),
            "gap": sq(L["t_x"] - L["t_y"]), "n_loc": len(base), "cases": 1,
            "b2_change": t["block2"]["change"], "b2_gap": t["block2"]["gap"]}


def per_image(rows, n, fn):
    arrays = defaultdict(lambda: np.zeros(n))
    for i, r in rows:
        for k, v in fn(r).items():
            arrays[k][i] += v
    return dict(arrays)


def estimate(arrays, fn, idx):
    if not arrays:
        return None
    total = {k: v.sum() for k, v in arrays.items()}
    with np.errstate(all="ignore"):
        point = fn(total)
        boot = fn({k: v[idx].sum(1) for k, v in arrays.items()})
    boot = boot[np.isfinite(boot)]
    if not np.isfinite(point):
        return None
    return {"value": float(point), "ci": np.percentile(boot, [2.5, 97.5]).tolist() if len(boot) else None}


def metric_fns():
    fns = {f"r2_{a}": (lambda a: lambda t: 1 - t[f"mse_{a}"] / t["zero"])(a) for a in CHAIN}
    fns.update({f"rt_r2_{a}": (lambda a: lambda t: 1 - t[f"rt_mse_{a}"] / t["rt_zero"])(a) for a in CHAIN})
    fns["order_error_diff"] = lambda t: (t["mse_x"] - t["mse_y"]) / t["zero"]
    fns["rt_order_error_diff"] = lambda t: (t["rt_mse_x"] - t["rt_mse_y"]) / t["zero"]
    fns["order_minus_rt"] = lambda t: ((t["mse_x"] - t["mse_y"]) - (t["rt_mse_x"] - t["rt_mse_y"])) / t["zero"]
    fns["gap"] = lambda t: t["gap"] / t["zero"]
    fns["rt_gap"] = lambda t: t["rt_gap"] / t["zero"]
    fns["gap_minus_rt_gap"] = lambda t: (t["gap"] - t["rt_gap"]) / t["zero"]
    fns["rt_base_order_error_diff"] = lambda t: (t["rt_base_x"] - t["rt_base_y"]) / t["zero"]
    fns["cross_share"] = lambda t: (t["gap"] - sum(t[f"step_{s}"] for s in STEPS)) / t["gap"]
    fns["rt_cross_share"] = lambda t: (t["rt_gap"] - sum(t[f"rt_step_{s}"] for s in STEPS)) / t["rt_gap"]
    for step, (u, v) in zip(STEPS, zip(CHAIN, CHAIN[1:]), strict=True):
        fns[f"error_share_{step}"] = (lambda u, v: lambda t: (t[f"mse_{u}"] - t[f"mse_{v}"]) / t["zero"])(u, v)
        fns[f"rt_error_share_{step}"] = (lambda u, v: lambda t: (t[f"rt_mse_{u}"] - t[f"rt_mse_{v}"]) / t["zero"])(u, v)
        fns[f"gap_share_{step}"] = (lambda s: lambda t: t[f"step_{s}"] / t["gap"])(step)
        fns[f"rt_gap_share_{step}"] = (lambda s: lambda t: t[f"rt_step_{s}"] / t["rt_gap"])(step)
        fns[f"b2_gap_share_{step}"] = (lambda s: lambda t: t[f"b2_step_{s}"] / t["b2_gap"])(step)
        fns[f"b2_rt_gap_share_{step}"] = (lambda s: lambda t: t[f"b2_rt_step_{s}"] / t["b2_rt_gap"])(step)
    fns["b2_gap_ratio"] = lambda t: t["b2_gap"] / t["b2_change"]
    fns["b2_rt_gap_ratio"] = lambda t: t["b2_rt_gap"] / t["b2_change"]
    fns["b2_gap_minus_rt"] = lambda t: (t["b2_gap"] - t["b2_rt_gap"]) / t["b2_change"]
    fns["b2_main_gap_ratio"] = lambda t: t["b2_main_gap"] / t["b2_gap"]
    fns["b2_cross_share"] = lambda t: (t["b2_gap"] - sum(t[f"b2_step_{s}"] for s in STEPS)) / t["b2_gap"]
    fns["score_diff_mean"] = lambda t: t["score_diff"] / t["cases"]
    return fns


TRANS_FNS = {"r2_x": lambda t: 1 - t["mse_x"] / t["zero"], "r2_y": lambda t: 1 - t["mse_y"] / t["zero"],
             "gap": lambda t: t["gap"] / t["zero"], "rms_effect": lambda t: np.sqrt(t["zero"] / t["n_loc"]),
             "b2_gap_ratio": lambda t: t["b2_gap"] / t["b2_change"]}


def summarize(records):
    n = len(records)
    idx = np.random.default_rng(fpn.SEED).integers(0, n, (BOOT, n))
    groups = defaultdict(list)
    for i, rec in enumerate(records):
        for c in rec["cases"]:
            groups[c["outcome"], c["side"]].append((i, c))
    fns = metric_fns()
    result = {"groups": [], "translation": []}
    for (outcome, side), rows in sorted(groups.items()):
        live = [(i, c) for i, c in rows if not c.get("dropped")]
        g = {"outcome": outcome, "side": side, "cases_attempted": len(rows), "cases": len(live),
             "images_attempted": len({i for i, _ in rows}), "images": len({i for i, _ in live}),
             "cells_kept": sum(c["cells"]["kept"] for _, c in rows),
             "cells_total": sum(c["cells"]["total"] for _, c in rows),
             "candidate_locations": sum(len(c["keys"]) for _, c in live)}
        arrays = per_image(live, n, case_sums)
        g["metrics"] = {k: estimate(arrays, f, idx) for k, f in fns.items()} if live else {}
        changed = lambda c, a: c["post"][a]["success"] != c["base_success"]
        g["threshold"] = {a: sum(changed(c, a) for _, c in live) for a in LOGIT_ARMS}
        g["threshold"]["A_only"] = sum(changed(c, "at_x") and not changed(c, "at_y") for _, c in live)
        g["threshold"]["B_only"] = sum(changed(c, "at_y") and not changed(c, "at_x") for _, c in live)
        g["threshold"]["match_status_differs"] = sum(
            c["post"]["at_x"]["matched"] != c["post"]["at_y"]["matched"] for _, c in live)
        result["groups"].append(g)
        trows = [(i, c["translation"]) for i, c in rows if "translation" in c]
        if trows:
            tl = [(i, t) for i, t in trows if "logits" in t]
            ta = per_image(tl, n, trans_sums)
            result["translation"].append({
                "outcome": outcome, "cases_attempted": len(trows), "cases": len(tl),
                "cells_kept": sum(t["cells"]["kept"] for _, t in trows),
                "cells_total": sum(t["cells"]["total"] for _, t in trows),
                "metrics": {k: estimate(ta, f, idx) for k, f in TRANS_FNS.items()} if tl else {},
                "threshold": {a: sum(c["translation"]["post"][a]["success"] != c["base_success"]
                                     for _, c in rows if "post" in c.get("translation", {}))
                              for a in TRANS_ARMS}})
    checks = {}
    for k in records[0]["checks"]:
        vals = [r["checks"][k] for r in records]
        checks[k] = max(vals) if isinstance(vals[0], float) else sum(vals)
    result["checks"] = checks
    result["side_support"] = {s: {k: sum(r["sides"].get(s, {}).get(k, 0) for r in records)
                                  for k in ("support_cells", "c5_cells", "cells", "change", "gap", "rt_gap")}
                              for s in ("orig", "resize", "translation")}
    return result


def fmt(m, digits=3):
    if not m:
        return "— | —"
    ci = m["ci"]
    return f"{m['value']:+.{digits}f} | " + (f"[{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]" if ci else "—")


LIMITS = [
    "The 93 images are the reused development split from earlier FCOS FPN and C5 replays. Intervals resample "
    "images and are descriptive. They are not held-out estimates.",
    "Both orders use the same deterministic block-2 weights. A gap between them shows that block 2 does not "
    "commute with this grid mapping. It does not show that block 2 creates the natural resize signal.",
    "Part of the conv2 term is unavoidable: the recipient's 3×3 stencil spans about 1.2 times more or less of the "
    "original image than the donor's. A better resampler would not remove that part.",
    "The round-trip control applies two resamplings and has no natural change. It bounds what resampling and "
    "grid mismatch produce on their own, but it is not an exact null for a single transfer.",
    "Step terms telescope in the fixed order of the bottleneck. Later steps are evaluated after earlier "
    "operations ran on the donor grid. A large cross-step share means the operations interact. In that case "
    "no single step should be named as the cause.",
    "Only P3/P4 receive the C5 change. GroupNorm moments, centerness, boxes and unselected logits stay fixed. "
    "Only selected person logits reach postprocessing. Threshold flips are secondary to the logit measures.",
    "The translation control shifts the normalized input by one C5 stride (32 px) with zero fill at the "
    "original size. Interior cells are aligned by indexing. This is a different image intervention from resizing.",
]


def val(x):
    return f"{x['value']:+.3f}" if x else "—"


def write_report(out, ids, args, result, synthetic):
    lines = ["# FCOS C5 block-2 operation order", "",
             f"Development replay on {len(ids)} images. Correspondence rule `{args.rule}`, `{args.interpolation}` "
             "cross-grid alignment, recipient FPN routing fixed. A = align donor block-1 output, then run the "
             "recipient's block 2. B = run block 2 on the donor grid, then align its output. The teacher is the "
             "aligned donor block-3 output. Every arm uses the same candidates and the shared support of all natural and "
             "round-trip arms under both interpolations.", "",
             "## Coverage", "",
             "| Cohort | Recipient | Images | Cases kept/attempted | Candidate locations | Patch cells kept/total |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for g in result["groups"]:
        lines.append(f"| {g['outcome']} | {g['side']} | {g['images']}/{g['images_attempted']} | "
                     f"{g['cases']}/{g['cases_attempted']} | {g['candidate_locations']} | "
                     f"{g['cells_kept']}/{g['cells_total']} |")
    lines += ["", "## Operation order at the person logits", "",
              "R² is against the teacher, relative to predicting no change. Order error difference = R²(B) − R²(A). "
              "Positive values favor run-then-align. Round-trip values use the round-trip teacher and are "
              "normalized by the natural teacher's change.", "",
              "| Cohort | Recipient | R² A | R² B | Order error diff | 95% CI | Round-trip diff | 95% CI | "
              "Natural − round trip | 95% CI |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g in result["groups"]:
        m = g["metrics"]
        if not m:
            continue
        lines.append(f"| {g['outcome']} | {g['side']} | {val(m['r2_x'])} | {val(m['r2_y'])} | "
                     f"{fmt(m['order_error_diff'])} | {fmt(m['rt_order_error_diff'])} | {fmt(m['order_minus_rt'])} |")
    lines += ["", "Direct gap between the orders, Σ(A − B)² over Σ(baseline − teacher)²:", "",
              "| Cohort | Recipient | Natural gap | 95% CI | Round-trip gap | 95% CI | Difference | 95% CI | "
              "Cross-step share |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g in result["groups"]:
        m = g["metrics"]
        if m:
            cs = m["cross_share"]
            lines.append(f"| {g['outcome']} | {g['side']} | {fmt(m['gap'])} | {fmt(m['rt_gap'])} | "
                         f"{fmt(m['gap_minus_rt_gap'])} | " + (f"{cs['value']:+.3f} |" if cs else "— |"))
    lines += ["", "## Operation responsible for the gap", "",
              "Error share = change in teacher error when the alignment point moves past that operation, over the "
              "natural teacher change (signed, telescopes to the order error difference). Gap share = squared size "
              "of that step over the squared A − B gap.", "",
              "| Cohort | Recipient | Step | Error share | 95% CI | Round-trip error share | Logit gap share | "
              "Round-trip gap share | Block-2 gap share | Round-trip block-2 share |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g in result["groups"]:
        m = g["metrics"]
        if not m:
            continue
        for s in STEPS:
            lines.append(f"| {g['outcome']} | {g['side']} | {s} | {fmt(m[f'error_share_{s}'])} | "
                         f"{val(m[f'rt_error_share_{s}'])} | {val(m[f'gap_share_{s}'])} | "
                         f"{val(m[f'rt_gap_share_{s}'])} | {val(m[f'b2_gap_share_{s}'])} | "
                         f"{val(m[f'b2_rt_gap_share_{s}'])} |")
    lines += ["", "## Block-2 output", "",
              "Squared A − B gap over the squared transferred change ‖B − recipient‖², on block-2 cells feeding the "
              "kept patch cells.", "",
              "| Cohort | Recipient | Natural gap ratio | 95% CI | Round-trip gap ratio | 95% CI | Natural − round trip | "
              "95% CI | Main path before final ReLU / gap | Cross-step share |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g in result["groups"]:
        m = g["metrics"]
        if m:
            lines.append(f"| {g['outcome']} | {g['side']} | {fmt(m['b2_gap_ratio'])} | {fmt(m['b2_rt_gap_ratio'])} | "
                         f"{fmt(m['b2_gap_minus_rt'])} | {val(m['b2_main_gap_ratio'])} | {val(m['b2_cross_share'])} |")
    lines += ["", "## Threshold outcomes (secondary)", "",
              "Changed = success at 0.50 differs from the untouched recipient. For resize-only cases this is a "
              "rescue on the original recipient and a reversal on the resized recipient.", "",
              "| Cohort | Recipient | A | B | Teacher | A only | B only | Round-trip A | Round-trip B | "
              "Mean score B − A | 95% CI |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g in result["groups"]:
        t, m = g["threshold"], g["metrics"]
        if not g["cases"]:
            continue
        lines.append(f"| {g['outcome']} | {g['side']} | {t['at_x']}/{g['cases']} | {t['at_y']}/{g['cases']} | "
                     f"{t['teacher']}/{g['cases']} | {t['A_only']} | {t['B_only']} | {t['rt_x']} | {t['rt_y']} | "
                     f"{fmt(m['score_diff_mean'])} |")
    if result["translation"]:
        lines += ["", "## Translation control (original-size recipient)", "",
                  "| Cohort | Cases kept/attempted | Patch cells | RMS teacher effect | R² A | R² B | Logit gap | "
                  "Block-2 gap ratio | Changed A/B/teacher |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for t in result["translation"]:
            m = t["metrics"]
            if not m:
                continue
            h = t["threshold"]
            lines.append(f"| {t['outcome']} | {t['cases']}/{t['cases_attempted']} | {t['cells_kept']}/{t['cells_total']} | "
                         f"{val(m['rms_effect'])} | {val(m['r2_x'])} | {val(m['r2_y'])} | {val(m['gap'])} | "
                         f"{val(m['b2_gap_ratio'])} | {h['t_x']}/{h['t_y']}/{h['t_teacher']} |")
    lines += ["", "## Checks", "", f"Native and replay checks: `{json.dumps(result['checks'])}`", "",
              f"Synthetic checks: `{json.dumps(synthetic)}`", "",
              f"Whole-side support: `{json.dumps(result['side_support'])}`", "", "## Limits", ""]
    lines += [f"- {x}" for x in LIMITS]
    (out / "report.md").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------------------------ comparison
def compare(tag_a, tag_b):
    dirs = [OUT / t for t in (tag_a, tag_b)]
    mans = [json.loads((d / "manifest.json").read_text()) for d in dirs]
    if mans[0]["image_ids"] != mans[1]["image_ids"] or mans[0]["rule"] != mans[1]["rule"]:
        raise SystemExit("Runs must share images and correspondence rule")
    if not all((d / "score.json").exists() for d in dirs):
        raise SystemExit("Both runs must be complete")
    recs = [[pilot.read_gz(d / "shards" / f"image_{i}.json.gz") for i in mans[0]["image_ids"]] for d in dirs]
    n = len(recs[0])
    idx = np.random.default_rng(fpn.SEED).integers(0, n, (BOOT, n))
    out = {"a": tag_a, "b": tag_b, "interpolation": [m["interpolation"] for m in mans], "groups": []}
    groups = defaultdict(list)
    for i, (ra, rb) in enumerate(zip(*recs, strict=True)):
        bk = {(c["ann_id"], c["side"]): c for c in rb["cases"]}
        for ca in ra["cases"]:
            cb = bk[(ca["ann_id"], ca["side"])]
            if ca["cells"] != cb["cells"] or ca.get("dropped") != cb.get("dropped"):
                raise SystemExit("Runs differ in shared support; compare requires identical coverage")
            groups[ca["outcome"], ca["side"]].append((i, ca, cb))
    for (outcome, side), rows in sorted(groups.items()):
        live = [(i, a, b) for i, a, b in rows if not a.get("dropped")]
        sums = [per_image([(i, c) for i, *cs in live for c in [cs[k]]], n, case_sums) for k in (0, 1)]
        better = lambda c: np.sign(case_sums(c)["mse_x"] - case_sums(c)["mse_y"])
        flip = lambda c, a: c["post"][a]["success"] != c["base_success"]
        arrays = {**{f"a_{k}": v for k, v in sums[0].items()}, **{f"b_{k}": v for k, v in sums[1].items()}} \
            if live else {}
        g = {"outcome": outcome, "side": side, "cases": len(live),
             "cells_kept": sum(a["cells"]["kept"] for _, a, _ in rows),
             "same_better_order": sum(better(a) == better(b) for _, a, b in live),
             "same_outcome_A": sum(flip(a, "at_x") == flip(b, "at_x") for _, a, b in live),
             "same_outcome_B": sum(flip(a, "at_y") == flip(b, "at_y") for _, a, b in live),
             "order_error_diff_a": estimate(arrays, lambda t: (t["a_mse_x"] - t["a_mse_y"]) / t["a_zero"], idx),
             "order_error_diff_b": estimate(arrays, lambda t: (t["b_mse_x"] - t["b_mse_y"]) / t["b_zero"], idx),
             "difference": estimate(arrays, lambda t: (t["a_mse_x"] - t["a_mse_y"]) / t["a_zero"]
                                    - (t["b_mse_x"] - t["b_mse_y"]) / t["b_zero"], idx),
             "teacher_change_ratio": estimate(arrays, lambda t: t["b_zero"] / t["a_zero"], idx)}
        out["groups"].append(g)
    path = OUT / f"compare__{tag_a}__{tag_b}"
    pilot.write_new(path.with_suffix(".json"), out)
    lines = [f"# Interpolation agreement: `{tag_a}` ({out['interpolation'][0]}) vs `{tag_b}` ({out['interpolation'][1]})",
             "", "Both runs use identical shared support and candidates. Agreement counts are per case.", "",
             "| Cohort | Recipient | Cases | Patch cells | Same better order | Same A outcome | Same B outcome | "
             f"Order diff {tag_a} | Order diff {tag_b} | Difference | 95% CI |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g in out["groups"]:
        a, b = g["order_error_diff_a"], g["order_error_diff_b"]
        lines.append(f"| {g['outcome']} | {g['side']} | {g['cases']} | {g['cells_kept']} | {g['same_better_order']} | "
                     f"{g['same_outcome_A']} | {g['same_outcome_B']} | {a['value']:+.3f} | {b['value']:+.3f} | "
                     f"{fmt(g['difference'])} |" if a and b else
                     f"| {g['outcome']} | {g['side']} | {g['cases']} | — | — | — | — | — | — | — | — |")
    path.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(f"Saved {pilot.rel(path.with_suffix('.md'))}", flush=True)


# ------------------------------------------------------------------------------------------------ main
def guard(ids, pos):
    a, b = pilot.TUNING
    if any(not a <= pos[i] < b for i in ids):
        raise SystemExit("Development IDs must lie in the tuning slice")
    scored = set(json.loads((mech.SAVED_EVAL / "manifest.json").read_text())["image_ids"])
    if scored & set(ids):
        raise SystemExit("The previously scored 300-image cohort must stay out of this run")
    return {"tuning_slice": list(pilot.TUNING), "sealed_slice": list(pilot.SEALED),
            "scored_cohort_overlap": 0, "scored_cohort_size": len(scored)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rule", choices=("primary", "sensitivity"), default="primary")
    ap.add_argument("--interpolation", choices=MODES, default="bilinear")
    ap.add_argument("--no-translation", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--compare", nargs=2, metavar=("TAG_A", "TAG_B"))
    args = ap.parse_args()
    if args.compare:
        return compare(*args.compare)
    if not args.tag:
        raise SystemExit("--tag is required")
    _, ids = fpn.registry()
    ids = ids[:args.limit]
    if not ids:
        raise SystemExit("No images selected")
    coco, _, pos, _ = pilot.coco_and_order()
    reserve = guard(ids, pos)
    out = OUT / args.tag
    device = torch.device(args.device)
    model = pilot.load_model(device, mech.FLOOR)
    block = model.backbone.body.layer4[1]
    bottleneck_sha = check_block(block)
    synthetic = synthetic_checks(block, device)
    path = out / "manifest.json"
    manifest = {"image_ids": ids, "rule": args.rule, "interpolation": args.interpolation, "device": str(device),
                "translation": not args.no_translation, "reserves": reserve,
                "torch": torch.__version__, "torchvision": torchvision.__version__,
                "bottleneck_forward_sha256": bottleneck_sha, "torchvision_resnet_sha256": pilot.sha(tv_resnet.__file__),
                "source_sha256": digest_of_shards(fpn.SOURCE), "weights_sha256": pilot.sha(pilot.CHECKPOINT),
                "code_sha256": {**fpn.hashes(), **{pilot.rel(Path(f)): pilot.sha(Path(f)) for f in
                                                   (__file__, blk.__file__, route.__file__, gn.__file__)}}}
    if path.exists():
        if json.loads(path.read_text()) != manifest or (out / "score.json").exists():
            raise SystemExit("Use a fresh tag")
    else:
        pilot.write_new(path, manifest)
    shards = out / "shards"
    shards.mkdir(exist_ok=True)
    records = []
    for i, iid in enumerate(ids, 1):
        p = shards / f"image_{iid}.json.gz"
        if p.exists():
            rec = pilot.read_gz(p)
        else:
            rec = measure(model, coco, device, iid, args.rule, args.interpolation, not args.no_translation)
            pilot.write_gz(p, rec)
        records.append(rec)
        if i % 10 == 0 or i == len(ids):
            print(f"[{i}/{len(ids)}] {args.rule}/{args.interpolation}", flush=True)
    result = summarize(records)
    write_report(out, ids, args, result, synthetic)
    pilot.write_new(out / "score.json", {**result, "synthetic": synthetic, "manifest_sha256": pilot.sha(path)})
    print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
