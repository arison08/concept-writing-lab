"""Benchmark and parity harness (two previously used discovery images, bench cells, all six surround settings).

Steps (each detector job in its own subprocess, so wall time and peak memory are per job):
  1. dry-run plan, and the same plan with the experiment order reversed (stable ids, unions)
  2. timing in ABBA order: independent r1, shared r1, shared r2, independent r2
  3. parity of shared r1 against independent r1 on every overlapping readout, SE gain vector and gain provenance
  4. distinct-source cases on shared r1 (identical pixels, different gain source; intact vs identity; transplant vs patch)
  5. hook cleanup: shard audits, the SE runner's checks, and an exception raised inside a hooked forward
  6. resume: hard exit mid-image, coverage refusal, incompatible-resume refusal, resume, exact agreement with r1
  7. the three-question report from shared r1
"""
import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from shared_exec import analysis as A
from shared_exec import plan as P
from shared_exec import report, store
from shared_exec.hooks import Hooks, hooks_left

ENTRY = store.RESEARCH / "shared_exec_test.py"


def sub(args, expect=0):
    t = time.perf_counter()
    r = subprocess.run([sys.executable, str(ENTRY)] + args, capture_output=True, text=True, cwd=store.REPO)
    wall = time.perf_counter() - t
    if expect is not None and r.returncode != expect:
        raise SystemExit(f"{' '.join(args)} exited {r.returncode} (expected {expect}):\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")
    return r, wall


def last_metrics(run_dir):
    return json.loads((Path(run_dir) / "invocations.jsonl").read_text().strip().splitlines()[-1])


def load_shared(run_dir):
    man, payloads = store.read_run(run_dir)
    vec = {}
    for p in payloads:
        with np.load(Path(run_dir) / "shards" / f"image_{p['image_id']}.npz") as z:
            vec[p["image_id"]] = {k: z[k] for k in z.files}
    return man, {p["image_id"]: p for p in payloads}, vec


def arm_map(payload, exp):
    return {(tuple(a["unit"]["cell"]), a["label"]): a["fid"] for a in payload["arms"][exp]}


# ------------------------------------------------------------------ parity
def parity(shared_dir, indep_dir, tol):
    man, sp, svec = load_shared(shared_dir)
    ind = Path(indep_dir)
    im = json.loads((ind / "metrics.json").read_text())
    res = {}
    # visual rows
    vkeys = im["components"]["visual"]["readout_keys"]
    worst, n_rows, n_vals, missing = 0.0, 0, 0, 0
    with gzip.open(ind / "visual_rows.jsonl.gz", "rt") as fh:
        for line in fh:
            r = json.loads(line)
            label = {"control": P.CONTROL, "edit": r["condition"]}.get(r["role"], f"{r['condition']}|{r['route']}")
            fid = arm_map(sp[r["image_id"]], "visual_surround").get((tuple(r["cell"]), label))
            if fid is None:
                missing += 1
                continue
            s = sp[r["image_id"]]["forwards"][fid]["readouts"]
            vals = dict(zip(vkeys, r["r"]))
            common = [k for k in s if k in vals]
            worst = max(worst, max(abs(s[k] - vals[k]) for k in common))
            n_rows += 1
            n_vals += len(common)
    res["visual"] = {"rows": n_rows, "values": n_vals, "unmatched_rows": missing, "max_abs": worst}
    # SE rows, provenance, gains
    with gzip.open(ind / "se_rows.json.gz", "rt") as fh:
        se = json.load(fh)
    worst, n_rows, n_vals, missing, prov_bad, prov_n, fp_same, fp_n = 0.0, 0, 0, 0, 0, 0, 0, 0
    for pl in se:
        sh = sp[pl["image_id"]]
        amap = arm_map(sh, "se_gain_surround")
        for r in pl["rows"]:
            fid = amap.get((tuple(r["cell"]), r["key"]))
            if fid is None:
                missing += 1
                continue
            srec = sh["forwards"][fid]
            common = [k for k in srec["readouts"] if k in r["readouts"]]
            worst = max(worst, max(abs(srec["readouts"][k] - r["readouts"][k]) for k in common))
            n_rows += 1
            n_vals += len(common)
            if r["set"] is not None:
                for blk, g in r["gains"].items():
                    s_src = srec["provenance"][blk]["src"]
                    s_src = "computed" if s_src == "computed" else sh["forwards"][s_src]["condition"]
                    prov_n += 1
                    prov_bad += s_src != g["src"]
                    if g["src"] != "computed":
                        fp_n += 1
                        fp_same += srec["provenance"][blk]["fp"] == g["fp"]
    with np.load(ind / "se_gains.npz") as z:
        gworst, gn = 0.0, 0
        for k in z.files:
            parts = k.split("|")                       # condition ids contain "|" themselves
            iid, cellk, cond, blk = parts[0], parts[1], "|".join(parts[2:-1]), parts[-1]
            r_, c_ = cellk[1:].split("c")
            fid = arm_map(sp[int(iid)], "se_gain_surround")[((int(r_), int(c_)), cond)]
            gworst = max(gworst, float(np.abs(svec[int(iid)][f"{fid}|se_gain|{blk}"] - z[k]).max()))
            gn += 1
    res["se_gain"] = {"rows": n_rows, "values": n_vals, "unmatched_rows": missing, "max_abs": worst,
                      "provenance_blocks": prov_n, "provenance_source_mismatches": prov_bad,
                      "replaced_block_fingerprints_equal": f"{fp_same}/{fp_n}",
                      "gain_vectors": gn, "gain_max_abs": gworst, "se_runner_checks_pass": im["components"]["se_gain"]["checks_pass"]}
    # stage trace alone (same executor, different batch composition)
    with gzip.open(ind / "stage.json.gz", "rt") as fh:
        st = json.load(fh)
    with np.load(ind / "stage.npz") as z:
        stv = {k: z[k] for k in z.files}
    worst, vworst, n = 0.0, 0.0, 0
    for pl in st:
        for fid, rec in pl["forwards"].items():
            srec = sp[pl["image_id"]]["forwards"][fid]
            worst = max(worst, max(abs(srec["readouts"][k] - v) for k, v in rec["readouts"].items()))
            n += 1
        for k, v in stv.items():
            iid, rest = k.split("|", 1)
            if int(iid) == pl["image_id"]:
                vworst = max(vworst, float(np.abs(svec[pl["image_id"]][rest] - v).max()))
    res["stage_trace"] = {"forwards": n, "readout_max_abs": worst, "tap_max_abs": vworst}
    res["pass"] = (res["visual"]["unmatched_rows"] == 0 and res["se_gain"]["unmatched_rows"] == 0
                   and max(res["visual"]["max_abs"], res["se_gain"]["max_abs"], res["se_gain"]["gain_max_abs"],
                           res["stage_trace"]["readout_max_abs"], res["stage_trace"]["tap_max_abs"]) <= tol
                   and res["se_gain"]["provenance_source_mismatches"] == 0 and res["se_gain"]["se_runner_checks_pass"])
    res["tolerance"] = tol
    return res


def compare_runs(a_dir, b_dir):
    """Exact agreement of two shared runs of the same plan (ids, readouts, taps, stimulus hashes)."""
    ma, a, av = load_shared(a_dir)
    mb, b, bv = load_shared(b_dir)
    out = {"same_plan_hashes": ma["image_plan_sha256"] == mb["image_plan_sha256"], "same_fids": True,
           "readout_max_abs": 0.0, "tap_max_abs": 0.0, "same_stimulus_sha": True}
    for iid in a:
        out["same_fids"] &= set(a[iid]["forwards"]) == set(b[iid]["forwards"])
        out["same_stimulus_sha"] &= a[iid]["audit"]["stimulus_sha256"] == b[iid]["audit"]["stimulus_sha256"]
        for f, r in a[iid]["forwards"].items():
            if f in b[iid]["forwards"]:
                out["readout_max_abs"] = max(out["readout_max_abs"], max(
                    abs(v - b[iid]["forwards"][f]["readouts"][k]) for k, v in r["readouts"].items()))
        for k, v in av[iid].items():
            out["tap_max_abs"] = max(out["tap_max_abs"], float(np.abs(v - bv[iid][k]).max()))
    return out


# ------------------------------------------------------------------ distinct-source cases
def distinct_cases(shared_dir, spec):
    man, sp, _ = load_shared(shared_dir)
    iid = sorted(sp)[0]
    pl = sp[iid]
    cell = tuple(spec["units"]["bench_cells"][0])
    ps = spec["analysis"]["primary_setting"]
    ctrl, C, S, CS = A.conds_for(ps["surround_angle"], ps["surround_contrast"])
    se, vis = arm_map(pl, "se_gain_surround"), arm_map(pl, "visual_surround")
    F = pl["forwards"]
    sha = pl["audit"]["stimulus_sha256"]

    def pair(name, la, fa, lb, fb, expect_equal):
        ra, rb = F[fa]["readouts"], F[fb]["readouts"]
        common = sorted(set(ra) & set(rb))
        d = max(abs(ra[k] - rb[k]) for k in common)
        same_pixels = (sha[f"r{cell[0]}c{cell[1]}|{F[fa]['condition']}"] == sha[f"r{cell[0]}c{cell[1]}|{F[fb]['condition']}"])
        prov = lambda f: {b: F[f].get("provenance", {}).get(b, {}).get("src", "computed") for b in spec["se"]["paths"]}
        return {"case": name, "arm_a": la, "arm_b": lb, "fid_a": fa, "fid_b": fb, "kind_a": F[fa]["kind"],
                "kind_b": F[fb]["kind"], "distinct_ids": fa != fb, "both_executed": fa in F and fb in F,
                "same_pixels": same_pixels, "gain_sources_differ": prov(fa) != prov(fb),
                "readouts_max_abs_diff": d, "x53_a": ra["x53"], "x53_b": rb["x53"],
                "expect_equal_values": expect_equal}
    cases = [
        pair("identical CS pixels, gains from C vs gains from ctrl (all five blocks)",
             f"{CS} @ all5 <- {C}", se[(cell, f"{CS} @ all5 <- {C}")],
             f"{CS} @ all5 <- {ctrl}", se[(cell, f"{CS} @ all5 <- {ctrl}")], False),
        pair("identical S pixels, block 11 gains from ctrl vs all five from ctrl",
             f"{S} @ se11 <- {ctrl}", se[(cell, f"{S} @ se11 <- {ctrl}")],
             f"{S} @ all5 <- {ctrl}", se[(cell, f"{S} @ all5 <- {ctrl}")], False),
        pair("intact CS vs identity gain replacement on CS", CS, se[(cell, CS)],
             f"{CS} @ identity <- {CS}", se[(cell, f"{CS} @ identity <- {CS}")], True),
        pair("control pixels: S gains transplanted (all5) vs S's 112-input window patched",
             f"{ctrl} @ all5 <- {S}", se[(cell, f"{ctrl} @ all5 <- {S}")], f"{S}|window", vis[(cell, f"{S}|window")], False),
    ]
    shared_fwd = [f for f, e in F.items()]
    # the visual and SE experiments' intact CS forward is one forward
    cases.append({"case": "intact CS requested by visual, SE and stage experiments", "fid_visual": vis[(cell, CS)],
                  "fid_se": se[(cell, CS)], "one_forward": vis[(cell, CS)] == se[(cell, CS)]})
    for c in cases[:4]:
        c["pass"] = (c["distinct_ids"] and c["both_executed"] and
                     (c["readouts_max_abs_diff"] <= 1e-5 if c["expect_equal_values"] else True))
    cases[-1]["pass"] = cases[-1]["one_forward"]
    return {"image_id": iid, "cell": list(cell), "cases": cases, "pass": all(c["pass"] for c in cases),
            "forwards_in_image": len(shared_fwd)}


def hook_exception_test():
    from torch import nn
    from torchvision.ops.misc import SqueezeExcitation
    m = nn.Sequential(SqueezeExcitation(4, 2, scale_activation=nn.Hardsigmoid))
    x = torch.randn(2, 4, 6, 6)
    raised = False
    try:
        with Hooks([("0", m[0])], [{"0": torch.ones(4)}, {}], [("t", m[0], None, 3, "mean")], cells=[(0, 0), (1, 1)]):
            m(x)
            raise RuntimeError("injected")
    except RuntimeError:
        raised = True
    return {"exception_raised": raised, "hooks_left": hooks_left(m), "pass": raised and hooks_left(m) == 0}


# ------------------------------------------------------------------ main
def run(spec, spec_path, tag):
    bdir = store.RUNS / f"{spec['plan']['id']}__bench__{tag}"
    if bdir.exists():
        raise SystemExit(f"{store.rel(bdir)} exists; use a fresh --tag")
    bdir.mkdir(parents=True)
    rel_b = f"{bdir.name}"
    out = {"tag": tag, "spec": store.rel(spec_path), "spec_sha256": store.ids.sha256_file(spec_path)}
    tol = spec["execute"]["parity_tolerance"]
    print("1/7 plan", flush=True)
    _, _, planner, fam = store.setup(spec, need_detector=False)
    cells, ids_, _ = store_cells(spec)
    plans = [planner.image_plan(i, cells, fam) for i in ids_]
    rev = [planner.image_plan(i, cells, fam, list(reversed(spec["experiment"]))) for i in ids_]
    out["plan"] = P.summarize(plans)
    out["stable_ids_reversed_order"] = all(
        a["hash"] == b["hash"] and {f: (e["readouts"], e["taps"]) for f, e in a["forwards"].items()}
        == {f: (e["readouts"], e["taps"]) for f, e in b["forwards"].items()} for a, b in zip(plans, rev))
    (bdir / "plan.json").write_text(json.dumps(out["plan"], indent=1) + "\n")

    print("2/7 timing: independent r1, shared r1, shared r2, independent r2", flush=True)
    spec_arg = str(spec_path)
    timing = {}
    for name in ("independent_r1", "shared_r1", "shared_r2", "independent_r2"):
        if name.startswith("independent"):
            _, wall = sub(["independent", spec_arg, "--out", str(bdir / name), "--cells", "bench"])
            m = json.loads((bdir / name / "metrics.json").read_text())
        else:
            _, wall = sub(["run", spec_arg, "--tag", tag, "--cells", "bench", "--run-name", f"{rel_b}/{name}"])
            m = last_metrics(bdir / name)
        m["process_wall_s"] = wall
        timing[name] = m
        print(f"   {name}: {wall:.1f}s process, {m['measure_s']:.1f}s measuring, "
              f"{m['full_forwards']}+{m['partial_forwards']} forwards, peak {m['peak_rss_mb']:.0f} MB", flush=True)
    out["timing"] = timing
    out["plan_hash_cross_process"] = (json.loads((bdir / "shared_r1" / "manifest.json").read_text())["image_plan_sha256"]
                                      == {str(p["image_id"]): p["hash"] for p in plans})

    print("3/7 parity", flush=True)
    out["parity"] = parity(bdir / "shared_r1", bdir / "independent_r1", tol)
    out["parity_r2"] = parity(bdir / "shared_r2", bdir / "independent_r2", tol)
    out["shared_r1_vs_r2"] = compare_runs(bdir / "shared_r1", bdir / "shared_r2")

    print("4/7 distinct-source cases", flush=True)
    out["distinct"] = distinct_cases(bdir / "shared_r1", spec)

    print("5/7 hook cleanup", flush=True)
    _, sp, _ = load_shared(bdir / "shared_r1")
    out["hooks"] = {"shard_hooks_left_max": max(p["audit"]["hooks_left_max"] for p in sp.values()),
                    "shard_hooks_left_end": max(p["audit"]["hooks_left_end"] for p in sp.values()),
                    "identity_full_max_abs": max(p["audit"]["identity_full_max_abs"] for p in sp.values()),
                    "applied_vs_donor_max_abs": max(p["audit"]["applied_vs_donor_max_abs"] for p in sp.values()),
                    "capture_vs_unhooked_max_abs": max(p["audit"]["capture_vs_unhooked_max_abs"] for p in sp.values()),
                    "sentinel_max_abs": max(p["audit"]["sentinel_max_abs"] for p in sp.values()),
                    "exception_test": hook_exception_test()}

    print("6/7 resume after interruption", flush=True)
    out["resume"] = resume_test(spec, spec_path, tag, bdir, rel_b)

    print("7/7 three-question report", flush=True)
    path, headline = report.write(spec, bdir / "shared_r1")
    out["three_questions"] = {"path": store.rel(path), **headline}
    (bdir / "bench.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    from shared_exec import bench_report
    md = bench_report.write(bdir, out)
    print(f"bench report: {store.rel(md)}")
    return out


def store_cells(spec):
    from shared_exec.runner import cells_and_images
    return cells_and_images(spec, "bench", 0)


def resume_test(spec, spec_path, tag, bdir, rel_b):
    name = f"{rel_b}/resume"
    rdir = bdir / "resume"
    res = {}
    r, _ = sub(["run", str(spec_path), "--tag", tag, "--cells", "bench", "--run-name", name, "--die", "1:3"], expect=None)
    res["interrupted_exit_code"] = r.returncode
    shards = sorted(p.name for p in (rdir / "shards").iterdir())
    res["files_after_interrupt"] = shards
    _, ids_, _ = store_cells(spec)
    res["first_image_shard_present"] = f"image_{ids_[0]}.json.gz" in shards
    res["second_image_shard_absent"] = f"image_{ids_[1]}.json.gz" not in shards
    res["no_partial_files"] = not any(".tmp" in s for s in shards)
    try:
        store.read_run(rdir, require_complete=True)
        res["coverage_refused"] = False
    except SystemExit as e:
        res["coverage_refused"] = True
        res["coverage_message"] = str(e)
    # incompatible resume: same run directory, schema changed (one extra readout in stage_trace)
    text = Path(spec_path).read_text()
    alt = bdir / "incompatible_spec.toml"
    alt.write_text(text.replace('readouts = ["x53", "x72", "g229_pre"', 'readouts = ["x53", "x72", "x72_center", "g229_pre"', 1))
    r2, _ = sub(["run", str(alt), "--tag", tag, "--cells", "bench", "--run-name", name], expect=None)
    res["incompatible_exit_code"] = r2.returncode
    res["incompatible_refused"] = r2.returncode != 0 and "resume refused" in (r2.stderr + r2.stdout)
    r3, wall = sub(["run", str(spec_path), "--tag", tag, "--cells", "bench", "--run-name", name])
    m = last_metrics(rdir)
    res["resume_exit_code"] = r3.returncode
    res["resume_images_executed"] = m["images_executed_now"]
    res["resume_forwards"] = {"full": m["full_forwards"], "partial": m["partial_forwards"], "planned_unique": m["planned_unique"]}
    res["resume_executed_only_missing"] = m["images_executed_now"] == [ids_[1]]
    res["vs_uninterrupted"] = compare_runs(bdir / "shared_r1", rdir)
    v = res["vs_uninterrupted"]
    res["pass"] = (res["interrupted_exit_code"] == 9 and res["first_image_shard_present"] and res["second_image_shard_absent"]
                   and res["no_partial_files"] and res["coverage_refused"] and res["incompatible_refused"]
                   and res["resume_executed_only_missing"] and v["same_fids"] and v["same_plan_hashes"]
                   and v["readout_max_abs"] == 0.0 and v["tap_max_abs"] == 0.0 and v["same_stimulus_sha"])
    return res
