"""Markdown for the benchmark: plan counts, actual forwards, time, memory, storage, and every check."""
from pathlib import Path

from shared_exec import store


def _ok(x):
    return "pass" if x else "FAIL"


def write(bdir, b):
    t = b["timing"]
    p = b["plan"]
    ind = [t["independent_r1"], t["independent_r2"]]
    sh = [t["shared_r1"], t["shared_r2"]]
    avg = lambda xs, k: sum(x[k] for x in xs) / len(xs)
    fw = lambda m: m["full_forwards"] + m["partial_forwards"]
    L = ["# Shared execution layer: smoke, parity and benchmark", "",
         f"Spec `{b['spec']}` (sha256 {b['spec_sha256'][:12]}). Two previously used discovery images, bench cells, all "
         "six surround settings, three experiments (visual surround arms, SE-gain design, stage trace). "
         f"Both reserved slices stay sealed: {store.SEALED}.", "",
         "## Plan (dry run)", "",
         f"- Requested forwards: {p['requested_total']} "
         f"({', '.join(f'{k} {v}' for k, v in p['requested_by_experiment'].items())}).",
         f"- After deduplication within each experiment (what independent runners need): {p['independent_total']} "
         f"({', '.join(f'{k} {v}' for k, v in p['unique_within_experiment'].items())}).",
         f"- Unique forwards across experiments: {p['unique_total']} ({p['unique_full_forwards']} full, "
         f"{p['unique_partial_forwards']} partial); by kind {p['unique_by_kind']}; "
         f"{p['forwards_shared_across_experiments']} forwards are requested by more than one experiment.",
         f"- Stable ids: reversing the experiment order gives the same ids, unions and plan hashes: "
         f"{_ok(b['stable_ids_reversed_order'])}; plan hashes recomputed in this process equal the subprocess run's: "
         f"{_ok(b['plan_hash_cross_process'])}; shared r1 and r2 have the same ids: {_ok(b['shared_r1_vs_r2']['same_fids'])}.", "",
         "## Actual work, time, memory, storage", "",
         "| run | detector forwards (full + partial) | measuring time (s) | process wall (s) | peak RSS (MB) | stored (MB) |",
         "|---|---:|---:|---:|---:|---:|"]
    for name in ("independent_r1", "shared_r1", "shared_r2", "independent_r2"):
        m = t[name]
        L.append(f"| {name} | {fw(m)} ({m['full_forwards']} + {m['partial_forwards']}) | {m['measure_s']:.1f} | "
                 f"{m['process_wall_s']:.1f} | {m['peak_rss_mb']:.0f} | {m['storage_bytes'] / 1e6:.2f} |")
    c = t["independent_r1"]["components"]
    L += ["", "Independent components (r1): " + "; ".join(
        f"{k}: {v['full_forwards']} + {v['partial_forwards']} forwards, {v['wall_s']:.1f}s" for k, v in c.items())
          + f". Independent storage is these records serialized the way each runner stores them. The visual runner's pixel-feature computation took {c['visual']['pixel_feature_s']:.1f}s of its time; the "
          "shared layer stores raw measurements and leaves pixel features to offline scoring.", "",
          f"- **Forward savings:** {avg(ind, 'full_forwards') + avg(ind, 'partial_forwards'):.0f} → "
          f"{avg(sh, 'full_forwards') + avg(sh, 'partial_forwards'):.0f} executed forwards "
          f"({1 - (avg(sh, 'full_forwards') + avg(sh, 'partial_forwards')) / (avg(ind, 'full_forwards') + avg(ind, 'partial_forwards')):.1%} fewer), "
          "counting every runner's own audit forwards on both sides.",
          f"- **Measuring time:** {avg(ind, 'measure_s'):.1f}s → {avg(sh, 'measure_s'):.1f}s mean of two ABBA repetitions "
          f"({avg(ind, 'measure_s') / avg(sh, 'measure_s'):.2f}× speedup); excluding the visual pixel features from the "
          f"independent side: {(avg(ind, 'measure_s') - sum(x['components']['visual']['pixel_feature_s'] for x in ind) / 2):.1f}s "
          f"({(avg(ind, 'measure_s') - sum(x['components']['visual']['pixel_feature_s'] for x in ind) / 2) / avg(sh, 'measure_s'):.2f}×).",
          "- The SE-gain v1 measurement was running on 2 of 12 cores during the benchmark; both sides ran under the same "
          "load in ABBA order.", ""]
    pa = b["parity"]
    L += ["## Parity: shared r1 versus independent r1", "",
          f"- Visual runner rows: {pa['visual']['rows']} rows, {pa['visual']['values']} overlapping values, max abs "
          f"{pa['visual']['max_abs']:.2e}, unmatched {pa['visual']['unmatched_rows']}.",
          f"- SE-gain runner arms: {pa['se_gain']['rows']} arms, {pa['se_gain']['values']} values, max abs "
          f"{pa['se_gain']['max_abs']:.2e}, unmatched {pa['se_gain']['unmatched_rows']}. Natural gain vectors: "
          f"{pa['se_gain']['gain_vectors']}, max abs {pa['se_gain']['gain_max_abs']:.2e}. Gain source per block: "
          f"{pa['se_gain']['provenance_blocks']} compared, {pa['se_gain']['provenance_source_mismatches']} mismatches; "
          f"replaced-block fingerprints bit-identical {pa['se_gain']['replaced_block_fingerprints_equal']}. "
          f"SE runner's own checks: {_ok(pa['se_gain']['se_runner_checks_pass'])}.",
          f"- Stage trace alone versus shared: {pa['stage_trace']['forwards']} forwards, readouts max abs "
          f"{pa['stage_trace']['readout_max_abs']:.2e}, taps max abs {pa['stage_trace']['tap_max_abs']:.2e}.",
          f"- Verdict at tolerance {pa['tolerance']}: {_ok(pa['pass'])} (r2 pair: {_ok(b['parity_r2']['pass'])}). Differences "
          "come from float32 accumulation order under different batch composition.",
          f"- Shared r1 versus shared r2 (same plan, same batches): readouts max abs "
          f"{b['shared_r1_vs_r2']['readout_max_abs']:.1e}, taps {b['shared_r1_vs_r2']['tap_max_abs']:.1e}, stimulus "
          f"hashes equal {_ok(b['shared_r1_vs_r2']['same_stimulus_sha'])}.", ""]
    d = b["distinct"]
    L += [f"## Arms that must stay separate (image {d['image_id']}, cell {d['cell']}, primary setting)", "",
          "| case | kinds | distinct ids | same pixels | gain sources differ | max abs readout difference | x53 a / b | result |",
          "|---|---|---|---|---|---:|---|---|"]
    for c in d["cases"][:-1]:
        L.append(f"| {c['case']} | {c['kind_a']} / {c['kind_b']} | {c['distinct_ids']} | {c['same_pixels']} | "
                 f"{c['gain_sources_differ']} | {c['readouts_max_abs_diff']:.3e} | {c['x53_a']:+.4f} / {c['x53_b']:+.4f} | "
                 f"{_ok(c['pass'])} |")
    s = d["cases"][-1]
    L += ["", f"Merged as intended: the intact centre+surround forward requested by the visual, SE and stage experiments "
          f"is one forward (`{s['fid_se']}`): {_ok(s['pass'])}.", ""]
    h = b["hooks"]
    L += ["## Hooks and intervention audit (shared r1)", "",
          f"- Hooks remaining after any batch: {h['shard_hooks_left_max']}; at the end of each image: {h['shard_hooks_left_end']}.",
          f"- Exception raised inside a hooked forward: hooks left {h['exception_test']['hooks_left']} "
          f"({_ok(h['exception_test']['pass'])}).",
          f"- Identity gain replacement versus intact (full outputs): {h['identity_full_max_abs']:.1e}. Applied versus "
          f"donor gains: {h['applied_vs_donor_max_abs']:.1e}. Hooked capture versus unhooked rerun of the same batch: "
          f"{h['capture_vs_unhooked_max_abs']:.1e}. Sentinel before/after each image: {h['sentinel_max_abs']:.1e}.", ""]
    r = b["resume"]
    L += ["## Resume after interruption", "",
          f"- Hard exit (`os._exit(9)`) during the second image after three batches: exit code {r['interrupted_exit_code']}; "
          f"first shard present {r['first_image_shard_present']}, second absent {r['second_image_shard_absent']}, no "
          f"partial files {r['no_partial_files']} ({r['files_after_interrupt']}).",
          f"- Scoring the interrupted run was refused for incomplete coverage: {r['coverage_refused']}.",
          f"- Resuming the same directory with a changed schema (one extra readout) was refused: {r['incompatible_refused']} "
          f"(exit {r['incompatible_exit_code']}).",
          f"- Resuming with the original spec executed only image {r['resume_images_executed']} "
          f"({r['resume_forwards']['full']} full forwards including that image's audit forwards, plus "
          f"{r['resume_forwards']['partial']} partial; {r['resume_forwards']['planned_unique']} unique forwards planned for it).",
          f"- Resumed run versus uninterrupted r1: same ids {r['vs_uninterrupted']['same_fids']}, readouts max abs "
          f"{r['vs_uninterrupted']['readout_max_abs']:.1e}, taps {r['vs_uninterrupted']['tap_max_abs']:.1e}.",
          f"- Resume: {_ok(r['pass'])}.", "",
          "## Science report", "", f"[Three questions from the same arms](shared_r1/three_questions.md), "
          f"`{b['three_questions']['path']}`.", ""]
    path = Path(bdir) / "bench.md"
    path.write_text("\n".join(L) + "\n")
    return path
