# Discovery Engine V3 · search s1 · 27 December 2026

**Neither primary claim passed.** Evolution beat random search on both target tasks. The study found no reliable advantage for the designed arm over V2. Every searching arm missed the descriptive target of 18 adequate labels in 24 seeds on every task.

[Report](../research/audit/discovery_engine_v3/s1/s1.report.json) · [Protocol](../research/audit/discovery_engine_v3_corrections/integration_v1/inputs/research/phase_protocols/discovery_engine_v3_study.md) · [Amendment 1](../research/audit/discovery_engine_v3_corrections/integration_v1/inputs/research/phase_protocols/discovery_engine_v3_study_amendment_1.md) · [Amendment 2](../research/audit/discovery_engine_v3_corrections/integration_v1/inputs/research/phase_protocols/discovery_engine_v3_study_amendment_2.md) · [Independent recount](../research/audit/discovery_engine_v3_corrections/codex_search_s1/recount1.log) · [Recognition study](DISCOVERY_ENGINE_V3_RECOGNITION_S1.md)

## What passed

The benchmark tests recovery of known synthetic rules. The registry control contains the answers and received 24/24 adequate labels on each task. This control gives no evidence of discovery. The study cannot establish a new concept-writing rule for a pretrained network.

Seeds 301–324 were new for this study. Each search spent 480,000 world evaluations before the common final choice. The two target tasks share a seed, so the primary tests average their differences within each of 24 seeds. All arms, including base, saw box development worlds at final selection. The primary quantity is the reference win rate minus the selected program's win rate in a difficult group, estimated by rotating which tenth measures the group chosen on the other nine tenths. Smaller regret is better. Positive differences below favor the named intervention. Units are percentage points of regret.

| Prespecified contrast | Difference | Interval | Holm p | Decision |
|---|---:|---:|---:|---|
| W1 · wider search worlds, base minus box | −1.15 | 95% [−13.21, +10.91] | .6875 | Unresolved |
| W2 · chosen additional worlds, fresh minus designed | +1.65 | 95% [−6.47, +9.85] | .6875 | Unresolved |
| Evolution on scaled, random minus box | +31.70 | 95% [+12.54, +50.76] | .01712 | Secondary pass |
| Evolution on scaled_noisy, random minus box | +37.68 | 95% [+23.59, +51.68] | .000260 | Secondary pass |
| Whole system on scaled, v2 minus designed | +2.48 | 95% [−14.69, +19.53] | 1 | Unresolved |
| Whole system on scaled_noisy, v2 minus designed | −1.83 | 95% [−18.26, +14.56] | 1 | Unresolved |
| Decoy guard, v2 minus designed | −1.58 | 90% [−18.54, +15.39] | — | Lower bound must exceed −5 |

Only the two evolution contrasts passed among the 12 secondary regret tests. Zero of six adequacy tests and zero of six recovery tests passed in their separate Holm families. The guard leaves material harm possible and does not establish harm. The one-sided sign-flip tests assume independent seeds and symmetry under the null. Intervals invert a constant-shift test and have individual coverage. The designed arm also screens added worlds for solvability and can add a different number than fresh.

| Adequate labels out of 24 | random | v2 | base | box | fresh | designed |
|---|---:|---:|---:|---:|---:|---:|
| scaled | 0 | 3 | 4 | 3 | 1 | 5 |
| scaled_noisy | 0 | 4 | 6 | 3 | 11 | 7 |
| decoy | 11 | 17 | 3 | 16 | 13 | 14 |

Adequacy requires narrow and worst-group gaps at most .05, a valid positive-swap check with a drop of at least .20 and certification. Labels are noisy near the cutoffs. The v2 comparison uses the common selector. V2's own picks are descriptive only. Decoy has multiple correct mechanisms and no recovery endpoint.

## What the averages hide

All 14 absent main choices kept regret 1. The task-seed pairs below partition the primary mean, with each contribution divided by 48. Complete-seed averages use only seeds with choices on both arms on both tasks. These subsets depend on outcomes and carry no new tests.

| Contrast | Both chose | At least one absent | Complete seeds only |
|---|---:|---:|---:|
| W1 | 41 pairs, −2.546 points | 7 pairs, +1.396 | 17 seeds, +0.114 |
| W2 | 44 pairs, +1.581 points | 4 pairs, +0.073 | 20 seeds, +1.480 |

Box had lower pooled regret in 14 seeds but larger losses elsewhere. Designed had lower regret in 13 seeds. The W2 gain was +7.84 points on scaled and −4.53 on scaled_noisy. Missing choices explain little of the pooled W2 difference. On the two tasks together, the later certificate refused 12 of 45 designed choices and 8 of 45 fresh choices. These later decisions are separate from failing to select a program.

## Recovered programs and missed selections

The frozen recovery rule counted designed on scaled seed 310 and scaled_noisy seeds 303 and 318, plus v2 on scaled_noisy seed 301. Each had an ideal-formula proof, zero measured regret and an adequate label. Both noisy designed programs proved equivalent in rank. The v2 program and designed 310 have the same program text. The executed v2 program and both noisy designed programs agreed on the recorded comparisons. Designed 310 had one close reversal among 10,666,600 site pairs in the first comparison, no clear reversal and no photo disagreement. Its execution status stays unknown.

**Exploratory, after the report.** I looked up the three distinct recovered program strings and the single registry reference string in [all 288 target ledgers](../research/audit/discovery_engine_v3_corrections/codex_search_s1/literal1.log), covering 5,097,375 candidate rows. Nine ledgers contained a match. Four selected it. The [five others](../research/audit/discovery_engine_v3_corrections/codex_search_s1/trace2.log) all filled their 200 places before reaching the matching program in the search ranking. Rank 1 is best. Last admitted means the rank at which the 200th distinct, eligible program entered development.

| Task, arm, seed | Match rank | Last admitted | Actual choice regret |
|---|---:|---:|---:|
| scaled base 312 | 400 | 317 | .0433 |
| scaled base 315, registry reference | 2,431 | 491 | 1, no choice |
| scaled base 320 | 5,114 | 384 | .0444 |
| scaled box 310 | 2,300 | 404 | .1533 |
| scaled_noisy box 318 | 1,483 | 703 | −.0002 |

In scaled base 315 the exact reference never entered development. All 18 actual finalists were refused. In scaled 310 the same text ranked 2,300 in box and 92 in designed, where it won. Conversely, noisy box 318 picked a different program with essentially zero regret. Losing the reference can coexist with good performance. These examples establish that some generated solutions were lost before development. They cannot estimate the overall rate of missed equivalents, prove what would have happened under another selection rule or identify why the ranks differed. The lookup misses alternative expressions and any unrecorded program text.

## Verification and next step

[Recount code](../research/audit/discovery_engine_v3_corrections/codex_search_s1/recount.py) used saved per-seed judge records. It matched 21 arm summaries, 72 V2 own records and all 27 comparisons. It enumerated all 2²⁴ subsets for each continuous contrast and checked interval endpoints from ordered subset means within 1e−9. Binary comparisons use direct binomial sums. It did not replay hidden worlds or independently regenerate individual world scores. [Pre-report checks](../research/audit/discovery_engine_v3_corrections/codex_search_s1/judged1.log) found finite saved scores despite numerical probe warnings. Effects on diagnostic coverage remain unquantified.

Report SHA-256 `d43ee550702fba2a813a114c7b12829a0b05e612b1ea654021a817d9ad974c79`. [20 evidence hashes](../research/audit/discovery_engine_v3_corrections/codex_search_s1/REPORT_SHA256SUMS) include the register snapshot at 290 entries. Future register appends change that file digest. Run these checks from the repository root with unused audit tags.

```fish
set X research/audit/discovery_engine_v3_corrections/codex_search_s1
sha256sum -c $X/REPORT_SHA256SUMS
and .venv/bin/python -B research/run_lock.py --out $X/recount2 --log $X/recount2.log --tag recount2 -- env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B $X/recount.py
and .venv/bin/python -B research/run_lock.py --out $X/literal2 --log $X/literal2.log --tag literal2 -- .venv/bin/python -B $X/exact_forms.py
and .venv/bin/python -B research/run_lock.py --out $X/trace3 --log $X/trace3.log --tag trace3 -- .venv/bin/python -B $X/trace.py
```

## Storage check results

Aryan completed the [prespecified descriptive check](../research/audit/discovery_engine_v3/strictness_s1.log) in 239 seconds. [The runner](../research/audit/discovery_engine_v3_corrections/integration_v1/inputs/research/discovery_engine_v3/studies/strictness.py) compared each saved choice against a new selection from the same ledger with both entry and final storage checks disabled. Both choices faced the same 200 fresh box probe worlds for that task and seed. The [independent audit](../research/audit/discovery_engine_v3_corrections/codex_search_s1/storage1.log) verified all 288 rows and reproduced the 12 printed summaries without rerunning any program. The averages below weight all four arms equally. Positive differences mean higher regret with the check.

| Task | Choices changed | Checked mean regret | Unchecked | Difference in points |
|---|---:|---:|---:|---:|
| scaled | 74/96 | .17816 | .11890 | +5.93 |
| scaled_noisy | 69/96 | .13783 | .06675 | +7.11 |
| decoy | 58/96 | .02856 | .03061 | −0.21 |

**Post hoc decomposition.** Across the two targets the mean difference was +6.52 points. Eleven comparisons returned a program only without the check. With absent choices scored as regret 1 those cases contributed +5.45 points, or 83.6% of the gap. Two returned nothing either way. The 179 comparisons with both programs contributed +1.07 points to the overall mean. Within that subset the difference averaged +1.15 points, with the checked program ahead 67 times, behind 64 and tied 48 times. In the largest single cell, designed on scaled_noisy, the +11.19 points comprised +8.18 from two missing choices and +3.01 from the remaining 22 pairs.

[Tracing the 13 absent checked choices](../research/audit/discovery_engine_v3_corrections/codex_search_s1/storage_trace1.log) found ten ledgers where all 18 finalists failed certification and three where all 18 failed numerical validity. Only six of the eleven unchecked selections that filled a gap were explicitly refused at the original final gate. The check also changes who enters development. No claim about false refusals follows. These four arms exclude v2, which accounts for the fourteenth missing choice in the full study.

The diagnostic measures mean regret on box probes. The primary endpoint measures worst-group regret on a separate battery. Keep the certification requirement and all frozen decisions. No unchecked selection is cleared for use. Any new confirmatory study needs fresh seeds and a new battery.

To verify the saved comparisons from the repository root with unused audit tags, run

```fish
set X research/audit/discovery_engine_v3_corrections/codex_search_s1
sha256sum -c $X/STORAGE_SHA256SUMS
and .venv/bin/python -B research/run_lock.py --out $X/storage2 --log $X/storage2.log --tag storage2 -- .venv/bin/python -B $X/strictness_check.py
and .venv/bin/python -B research/run_lock.py --out $X/storage_trace2 --log $X/storage_trace2.log --tag storage_trace2 -- .venv/bin/python -B $X/strictness_trace.py
```

The original diagnostic command below is retained for provenance. The s1 destination is complete.

```fish
set ROOT /home/aryan/Repos/concept-writing-lab
set I $ROOT/research/audit/discovery_engine_v3_corrections/integration_v1
set PY $ROOT/.venv/bin/python
set A $ROOT/research/audit/discovery_engine_v3
set OUT $A/s1
cd $I/final_tree
and $PY -B $ROOT/research/run_lock.py --out $OUT --log $A/strictness_s1.log --tag s1 -- env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 $PY -B -m research.discovery_engine_v3.cli strictness --out $OUT --tag s1 --arms base,box,fresh,designed --jobs 2
```
