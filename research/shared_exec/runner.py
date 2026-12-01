"""Shared execution of a plan, and independent execution through the existing runners (the benchmark baseline).

Both record wall time, detector forwards (full from pixels; partial from patched projection inputs; audit), peak
resident memory of the process, and bytes written. The independent baseline calls, unchanged:
  visual_runner.runner.measure_image   with the pilot protocol restricted to the surround family, no photo rows,
                                       its own FeatureBank (pixel-feature time is reported separately)
  se_gain_runner.detector.measure_image with the SE protocol's block sets and the pilot's full surround settings
and runs the stage_trace experiment alone through this package's executor (it has no earlier runner).
"""
import gzip
import json
import resource
import time
from pathlib import Path

import numpy as np

from shared_exec import plan as P
from shared_exec import store
from shared_exec.execute import Executor, instrument

SE_PROTOCOL = "research/se_gain_protocols/surround_se_gains.toml"


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def cells_and_images(spec, which, images):
    ids, prov = store.split_ids(spec)
    if which == "bench":
        cells, n = spec["units"]["bench_cells"], spec["units"]["bench_images"]
    else:
        cells, n = spec["units"]["cells"], len(ids)
    n = min(images, n) if images else n
    return cells, ids[:n], prov


def plans_for(planner, fam, ids, cells, experiments=None):
    return [planner.image_plan(i, cells, fam, experiments) for i in ids]


def run_shared(spec, tag, which="bench", images=0, hours=0.0, die=None, experiments=None, run_name=None):
    t_start = time.perf_counter()
    det, se_mods, planner, fam = store.setup(spec)
    cells, ids, prov = cells_and_images(spec, which, images)
    exps = None if experiments is None else [e for e in spec["experiment"] if e["name"] in experiments]
    plans = plans_for(planner, fam, ids, cells, exps)
    man = store.manifest(spec, planner, "discovery", ids, cells, plans, prov)
    if exps is not None:
        man["experiments_only"] = sorted(experiments)
    run_dir = store.RUNS / (run_name or f"{spec['plan']['id']}__discovery__{tag}")
    st = store.RunStore(run_dir)
    st.open(man)
    ex = Executor(det, se_mods, planner, fam, spec["execute"]["batch"], die)
    count = instrument(det)
    c0 = dict(count)
    setup_s = time.perf_counter() - t_start
    deadline = time.monotonic() + hours * 3600 if hours else None
    done, executed, measured_s, audit = 0, [], 0.0, {}
    for k, (iid, p) in enumerate(zip(ids, plans)):
        if st.done(iid):
            done += 1
            continue
        if deadline and time.monotonic() >= deadline:
            print("time budget reached; rerun the same command to resume", flush=True)
            break
        payload, vec = ex.run_image(p, image_index=k)
        st.write(iid, payload, vec)
        done += 1
        executed.append(iid)
        measured_s += payload["metrics"]["wall_s"]
        a = payload["audit"]
        audit[iid] = {k_: a[k_] for k_ in ("hooks_left_max", "hooks_left_end", "identity_full_max_abs",
                                           "applied_vs_donor_max_abs", "capture_vs_unhooked_max_abs", "sentinel_max_abs")}
        print(f"[{done}/{len(ids)}] image {iid}: {payload['metrics']['full_forwards']} full + "
              f"{payload['metrics']['partial_forwards']} partial forwards (+{payload['metrics']['audit_full_forwards']} "
              f"audit) in {payload['metrics']['wall_s']:.1f}s", flush=True)
    metrics = {"mode": "shared", "run_dir": store.rel(run_dir), "images_total": len(ids), "images_complete": done,
               "images_executed_now": executed, "setup_s": setup_s, "measure_s": measured_s,
               "wall_s": time.perf_counter() - t_start, "peak_rss_mb": peak_rss_mb(),
               "full_forwards": count["full"] - c0["full"],
               "partial_forwards": (count["downstream"] - c0["downstream"]) - (count["full"] - c0["full"]),
               "planned_unique": sum(len(p["forwards"]) for p, i in zip(plans, ids) if i in executed),
               "storage_bytes": store.storage_bytes(run_dir), "audit": audit}
    log = run_dir / "invocations.jsonl"
    with log.open("a") as f:
        f.write(json.dumps(metrics) + "\n")
    return run_dir, metrics


def run_independent(spec, out_dir, which="bench", images=0):
    """Each experiment through its own runner, one after another, in one process."""
    import torch
    from se_gain_runner import detector as sed
    from se_gain_runner import store as sest
    from se_gain_runner.gains import se_modules
    from visual_runner import store as vstore
    from visual_runner.features import FeatureBank
    from visual_runner.families import Surround
    from visual_runner.runner import families_for
    from visual_runner.runner import measure_image as vmeasure

    t_start = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    det, se_mods, planner, fam = store.setup(spec)
    cells, ids, _ = cells_and_images(spec, which, images)
    count = instrument(det)
    setup_s = time.perf_counter() - t_start
    comp = {}

    # visual runner, surround family only
    vproto = vstore.load_protocol(store.REPO / spec["stimulus"]["source_protocol"])
    vproto["family"] = [f for f in vproto["family"] if f["name"] == "surround"]
    vproto["measure"] = dict(vproto["measure"], photos=False, capture=[])
    anchors = vstore.anchors(vproto)
    bank0 = FeatureBank(vproto["features"])
    feat_s = [0.0]

    def bank(img, cell):
        t = time.perf_counter()
        r = bank0(img, cell)
        feat_s[0] += time.perf_counter() - t
        return r
    fams = families_for(vproto, False)
    c0, t0 = dict(count), time.perf_counter()
    with gzip.open(out / "visual_rows.jsonl.gz", "wt") as fh:
        for iid in ids:
            rows, _ = vmeasure(det, bank, vproto, iid, fams, [tuple(c) for c in cells], anchors, False)
            for r in rows:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    comp["visual"] = {"wall_s": time.perf_counter() - t0, "pixel_feature_s": feat_s[0],
                      "full_forwards": count["full"] - c0["full"],
                      "partial_forwards": (count["downstream"] - c0["downstream"]) - (count["full"] - c0["full"]),
                      "readout_keys": vstore.readout_keys(anchors, vproto["measure"]["upstream_channels"])}

    # SE-gain runner
    sproto = sest.load_protocol(store.REPO / SE_PROTOCOL)
    scfg, sseed, _ = sest.surround_config(sproto)
    sfam = Surround(scfg, sseed)
    mods = se_modules(det.circ.block[:-1])
    c0, t0 = dict(count), time.perf_counter()
    se_payload, se_gains = [], {}
    for iid in ids:
        rows, units, gains, checks = sed.measure_image(det, mods, sfam, iid, cells, sest.sets(sproto),
                                                       sproto["measure"]["batch"], sproto["measure"]["tolerance"])
        se_payload.append({"image_id": iid, "rows": rows, "checks": checks})
        se_gains.update({f"{iid}|{k}": v for k, v in gains.items()})
    with gzip.open(out / "se_rows.json.gz", "wt") as fh:
        json.dump(se_payload, fh, separators=(",", ":"))
    np.savez_compressed(out / "se_gains.npz", **se_gains)
    comp["se_gain"] = {"wall_s": time.perf_counter() - t0, "full_forwards": count["full"] - c0["full"],
                       "partial_forwards": (count["downstream"] - c0["downstream"]) - (count["full"] - c0["full"]),
                       "sets": sest.sets(sproto), "checks_pass": all(c["pass"] for p in se_payload for c in p["checks"])}

    # stage trace alone through this executor
    stage = [e for e in spec["experiment"] if e["kind"] == "stage_trace"]
    ex = Executor(det, se_mods, planner, fam, spec["execute"]["batch"])
    c0, t0 = dict(count), time.perf_counter()
    st_payload, st_vec = [], {}
    for k, iid in enumerate(ids):
        p = planner.image_plan(iid, cells, fam, stage)
        pl, vec = ex.run_image(p, k)
        st_payload.append(pl)
        st_vec.update({f"{iid}|{k_}": v for k_, v in vec.items()})
    with gzip.open(out / "stage.json.gz", "wt") as fh:
        json.dump(st_payload, fh, separators=(",", ":"))
    np.savez_compressed(out / "stage.npz", **st_vec)
    comp["stage_trace"] = {"wall_s": time.perf_counter() - t0, "full_forwards": count["full"] - c0["full"],
                           "partial_forwards": 0}
    metrics = {"mode": "independent", "out_dir": store.rel(out), "images": ids, "cells": cells, "setup_s": setup_s,
               "measure_s": sum(c["wall_s"] for c in comp.values()), "wall_s": time.perf_counter() - t_start,
               "peak_rss_mb": peak_rss_mb(), "full_forwards": count["full"],
               "partial_forwards": count["downstream"] - count["full"], "components": comp,
               "storage_bytes": store.storage_bytes(out)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    torch.set_grad_enabled(False)
    return out, metrics
