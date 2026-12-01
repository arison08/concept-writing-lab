"""Protocol validation, manifests, the resumable measurement loop, and freezing an unseen-phase evaluation."""
import json
from pathlib import Path
import time
from datetime import datetime, timezone

from phase_engine import store
from phase_engine.engine import REQUIRED_TAPS, measure_image, readout_keys
from phase_engine.stimuli import TwoGrating, conditions
from phase_engine.taps import TAPS
from visual_runner import store as vstore
from visual_runner.families import cosine_aperture


def stimulus(proto, smoke):
    s = dict(proto["stimulus"])
    if smoke and "contrasts" in proto["smoke"]:
        s["contrasts"] = proto["smoke"]["contrasts"]
    return s


def phase_set(proto, name, smoke):
    p = dict(proto["phases"][name])
    if smoke:
        for k in ("phase_a8", "rel8"):
            if k in proto["smoke"]:
                p[k] = proto["smoke"][k]
    return p


def validate(proto):
    errs = []
    for sec in ("protocol", "split", "units", "measure", "stimulus", "phases", "engine", "checks", "replay", "smoke",
                "evaluation"):
        if sec not in proto:
            errs.append(f"missing [{sec}]")
    if errs:
        return errs
    for name, sp in proto["split"].items():
        if sp.get("ids_from") != "far_background_cues_pilot" or sp.get("group") not in ("discovery_images",
                                                                                         "validation_images"):
            errs.append(f"split.{name}: ids_from must be far_background_cues_pilot with a registered group")
    eng = proto["engine"]
    for t in eng["taps"]:
        if t not in TAPS:
            errs.append(f"unknown tap {t!r} (known: {TAPS})")
    for t in REQUIRED_TAPS:
        if t not in eng["taps"]:
            errs.append(f"engine.taps must include {t!r} (checks and readouts need it)")
    if eng["primary_tap"] not in eng["taps"]:
        errs.append("engine.primary_tap must be one of engine.taps")
    R = proto["stimulus"]["radius"]
    for c in proto["units"]["cells"] + proto["units"]["smoke_cells"]:
        y, x = 16 * c[0] + 8, 16 * c[1] + 8
        if min(y, x) - R < 0 or max(y, x) + R > 320:
            errs.append(f"cell {c}: the radius-{R} aperture square leaves the image")
    for p in proto["stimulus"]["pairs"]:
        a, b = p["a"], p["b"]
        if (a["angle"] % 180, a["period"]) == (b["angle"] % 180, b["period"]):
            errs.append(f"pair {p['name']}: components must differ in spatial frequency or orientation")
    names = [p["name"] for p in proto["stimulus"]["pairs"]]
    if len(set(names)) != len(names):
        errs.append("pair names must be unique")
    disc, uns = proto["phases"]["discovery"], proto["phases"]["unseen"]
    if set(map(float, disc["rel8"])) & set(map(float, uns["rel8"])):
        errs.append("phases.unseen.rel8 must be disjoint from phases.discovery.rel8")
    keys = readout_keys(proto)
    for k in eng["primary_readouts"] + eng["secondary_readouts"]:
        if k not in keys:
            errs.append(f"readout {k!r} is not recorded")
    ev = proto["evaluation"]
    if ev["phase_set"] != "unseen":
        errs.append("evaluation.phase_set must be 'unseen'")
    return errs


def clip_bound(proto, smoke=False):
    """Largest |wave_A + wave_B| inside the aperture over all conditions of both phase sets. A fed pixel is
    (1 - f) * photo + f * (0.5 + w) with f = fill * aperture, so |w| <= 0.5 guarantees no clipping for any photo."""
    stim = stimulus(proto, smoke)
    fam = TwoGrating(stim)
    inside = cosine_aperture(stim["radius"]) > 0
    wave = lambda c: fam.wave({"angle": c["angle"], "period": c["period"], "contrast": c["contrast"],
                               "phase4": c["phase8"] / 2})
    out = {}
    for c in stim["contrasts"]:
        worst = 0.0
        for name in ("discovery", "unseen"):
            for cond in conditions({**stim, "contrasts": [c]}, phase_set(proto, name, smoke)):
                worst = max(worst, float((wave(cond["a"]) + wave(cond["b"]))[inside].abs().max()))
        out[str(c)] = {"max_abs_wave_sum": round(worst, 4), "clip_free_for_any_photo": worst <= 0.5}
    return out


def manifest(proto, split, ids, prov, phases_name, phases, cells, smoke, frozen_sha):
    stim = stimulus(proto, smoke)
    conds = conditions(stim, phases)
    return {"protocol_path": store.rel(proto["_path"]), "protocol_sha256": store.sha256(proto["_path"]),
            "code_sha256": store.code_hashes(), "split": split, "split_provenance": prov, "image_ids": ids,
            "smoke": smoke, "cells": cells, "phase_set": phases_name, "phases": phases, "stimulus": stim,
            "conditions_per_cell": len(conds), "taps": proto["engine"]["taps"],
            "primary_tap": proto["engine"]["primary_tap"], "readout_keys": readout_keys(proto),
            "anchors": [list(a) for a in vstore.anchors(proto)], "frozen_sha256": frozen_sha}


def run_measure(proto, split, tag, phases_name, images=0, hours=0.0, smoke=False, frozen=None, device="cpu"):
    from phase_engine.device import backend, make_detector
    execution = backend(device)
    frozen_sha = None
    if phases_name == "unseen":
        if frozen is None:
            raise SystemExit("the unseen phase set is measured only under a frozen manifest (--frozen)")
        fz = json.loads(open(frozen).read())
        if fz["protocol_sha256"] != store.sha256(proto["_path"]) or fz["code_sha256"] != store.code_hashes():
            raise SystemExit("protocol or code changed since the evaluation was frozen")
        if split != fz["split"]:
            raise SystemExit(f"the frozen evaluation is on split {fz['split']!r}")
        if fz.get("execution", {"device": "cpu"}) != execution:
            raise SystemExit("execution backend differs from the frozen manifest")
        frozen_sha = store.sha256(frozen)
    ids, prov = vstore.split_ids(proto, split)
    if smoke:
        ids = ids[:proto["smoke"]["images"]]
    cells = proto["units"]["smoke_cells"] if smoke else proto["units"]["cells"]
    phases = phase_set(proto, phases_name, smoke)
    spec = manifest(proto, split, ids, prov, phases_name, phases, cells, smoke, frozen_sha)
    spec["execution"] = execution
    label = f"{phases_name}_{tag}"
    run = store.Run(proto["protocol"]["id"], split, label)
    run.open(spec)
    conds = conditions(stimulus(proto, smoke), phases)
    order = ids[:images] if images else ids
    det = make_detector(proto["measure"]["threads"], device)
    deadline = time.monotonic() + hours * 3600 if hours else None
    done = sum(run.done(i) for i in order)
    print(f"{store.rel(run.dir)}: {done}/{len(order)} images of this call already complete; "
          f"{len(conds)} joint conditions x {len(cells)} cells per image", flush=True)
    for iid in order:
        if run.done(iid):
            continue
        if deadline and time.monotonic() >= deadline:
            print("time budget reached; rerun the same command to resume", flush=True)
            break
        t0 = time.monotonic()
        shard = measure_image(det, proto, iid, cells, conds, run)
        shard["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        run.write_shard(iid, shard)
        done += 1
        print(f"[{done}/{len(order)}] image {iid}: {sum(len(c['joint']) for c in shard['cells'])} joint arms in "
              f"{time.monotonic() - t0:.1f}s", flush=True)
    return run.dir, done == len(order)


def prior_phase_exposure(proto_id):
    """Every phase run of this protocol on disk and the relative phases it measured."""
    out = []
    for m in sorted(store.RUNS.glob(f"{proto_id}__*/manifest.json")):
        man = json.loads(m.read_text())
        out.append({"run": store.rel(m.parent), "split": man["split"], "phase_set": man["phase_set"],
                    "phase_a8": man["phases"]["phase_a8"], "rel8": man["phases"]["rel8"],
                    "images": len(man["image_ids"])})
    return out


def freeze(proto, tag, device="cpu", replay_of=None):
    """Freeze the unseen-phase evaluation: endpoints, bars, phases, split, protocol and code hashes. Refuses if any
    unseen relative phase was already measured by a run of this protocol."""
    errs = validate(proto)
    if errs:
        raise SystemExit("protocol invalid:\n  - " + "\n  - ".join(errs))
    ev = proto["evaluation"]
    out = store.RUNS / f"{proto['protocol']['id']}__frozen__{tag}.json"
    if out.exists():
        raise SystemExit(f"{store.rel(out)} exists; choose a fresh --tag")
    unseen = phase_set(proto, "unseen", False)
    prior = prior_phase_exposure(proto["protocol"]["id"])
    seen = {float(r) for p in prior for r in p["rel8"]}
    overlap = sorted(seen & {float(r) for r in unseen["rel8"]})
    if overlap and replay_of is None:
        raise SystemExit(f"relative phases {overlap} were already measured; they are not unseen")
    ids, prov = vstore.split_ids(proto, ev["split"])
    fz = {"protocol_path": store.rel(proto["_path"]), "protocol_sha256": store.sha256(proto["_path"]),
          "code_sha256": store.code_hashes(), "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
          "split": ev["split"], "split_provenance": prov, "image_ids": ids, "phases": unseen,
          "evaluation": ev, "engine": proto["engine"], "prior_phase_exposure": prior,
          "clip_bound": clip_bound(proto), "unseen_rule": "no relative phase in phases.unseen.rel8 was measured "
          "by any earlier run of this protocol; A's absolute phases are shared with discovery"}
    from phase_engine.device import backend
    fz["execution"] = backend(device)
    if replay_of is not None:
        original = json.loads(Path(replay_of).read_text())
        for key in ("protocol_sha256", "split", "image_ids", "phases", "evaluation", "engine"):
            if original.get(key) != fz[key]:
                raise SystemExit(f"original freeze differs in {key}")
        fz["replay_of"] = {"path": store.rel(replay_of), "sha256": store.sha256(replay_of)}
        fz["unseen_rule"] = "Backend replay of the original frozen phase grid. Earlier run exposure is listed above."
    store.RUNS.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fz, indent=1) + "\n")
    return out

