# Discovery Engine V3 · recognition s1 · 27 December 2026

**Two of five prespecified comparisons passed.** V3 made fewer errors than V2 on ordinary changes and on harmful traps. Neither comparison establishes that reading a program improves recognition. V2 lacked the declared range of inputs. Two simple decision comparisons that had access to that range made fewer errors than V3 in both samples. Those comparisons are descriptive.

[Score](../research/audit/discovery_engine_v3/recognition/s1/s1.report.json) · [Failures](../research/audit/discovery_engine_v3/recognition/s1/s1.failures.json) · [Log](../research/audit/discovery_engine_v3/recognition_s1.log) · [Independent recount](../research/audit/discovery_engine_v3_corrections/codex_recognition_s1/recount2.log) · [Checksums](../research/audit/discovery_engine_v3_corrections/codex_recognition_s1/SHA256SUMS)

## What was tested

The [protocol](../research/audit/discovery_engine_v3_corrections/integration_v1/inputs/research/phase_protocols/discovery_engine_v3_study.md) and [first](../research/audit/discovery_engine_v3_corrections/integration_v1/inputs/research/phase_protocols/discovery_engine_v3_study_amendment_1.md) and [second amendments](../research/audit/discovery_engine_v3_corrections/integration_v1/inputs/research/phase_protocols/discovery_engine_v3_study_amendment_2.md) fix the generator, counts and interpretation. This is synthetic evidence about generated programs under known reference rules. Development had already exposed the look-alike failure on 144 of 144 examples. The expected pattern was recorded before the scored draw. No detector data or reserved search worlds were needed.

With seed 730151 the 322 units produced 1,282 draws. Counting the first occurrence of a program within each task left 1,266 distinct task-program pairs. The three tested tasks account for 1,202 of them. Offset and shell contribute 32 each outside the tests. V3 gave no verdict on all 32 shell programs.

| Sample | N | V3 errors | V2 errors | 80 random worlds | V3's fixed list |
|---|---:|---:|---:|---:|---:|
| Ordinary changes and correct rewrites | 375 | 4 | 43 | 3 | 0 |
| Harmful traps and the same rewrites | 674 | 4 | 94 | 1 | 0 |
| Rare faults and harmless look-alikes | 432 | 216 | 210 | 181 | 11 |

Rows one and two share all 279 correct rewrites and all four V3 errors. Do not add them. In each of the five tests, the larger of two one-sided paired sign-test p values entered Holm correction. Both the overall comparison and the comparison on different programs had to pass. The observed excess error on either label could be at most five percentage points. No recorded crashes changed the decisions.

- **Ordinary changes against V2** passed, adjusted p = 5.56 × 10⁻⁹. V3 explicitly rejected 41 of V2's 43 mistaken acceptances and gave no verdict on two. Of the 43, only one met the prespecified harm threshold. V3 added four abstentions on correct rewrites.
- **Harmful traps against V2** passed, adjusted p = 5.95 × 10⁻²³. V3 explicitly rejected all 395 traps, including all 94 that V2 accepted. The same four abstentions count as errors.
- **Rare conditions against V2, 80 random worlds and the fixed list** failed all three comparisons, each adjusted p = 1. V3 was not shown to do better than a judge comparing decisions on its fixed list. What reading the program adds was not measured. Against that judge, V3's error rate difference was −5.1 percentage points on rare faults (95% interval −8.9 to −2.9) and +100.0 points on harmless conditions (+96.5 to +100.0).

## Why zero false acceptances can mislead

| Actual label | V3 accepted | Explicitly rejected | No verdict |
|---|---:|---:|---:|
| Rare fault | 0 | 160 | 56 |
| Harmless look-alike | 0 | 29 | 187 |

A look-alike contains a branch that cannot activate on any allowed input. Under the frozen scoring rule abstention is correct on a faulty program and an error on a correct one. A judge that always abstained would also score 216 errors here. Explicit rejection alone cannot show that the judge located a failing input.

The saved records reveal a gap between execution evidence and acceptance. In this descriptive recount, V3 recorded agreement on 201 look-alikes, yet explicitly rejected 28 of those and abstained on 173. All 216 had a stored note mentioning a dormant branch. These notes do not establish which internal check caused each verdict. Conversely, nine faulty programs agreed over the execution checks despite stored witnesses elsewhere.

The fixed-list comparison accepted 11 faulty programs. Ten involved ordered conditions. V3 explicitly rejected five of the 11 and abstained on six. With two and four lists, the comparison judge accepted nine and four faulty programs respectively and all 216 look-alikes each time. This is a descriptive check on the same draws. There is no isolation of a causal effect of extra worlds or program analysis.

## Numerical limits and verification

The report flags two of 536 equivalent-labelled draws in the fresh check on 2,800 worlds per draw (0.37%, 95% interval 0.045% to 1.34%). All four judges accepted both. The fresh check is a diagnostic. The labels and scored tests remain frozen.

- **scaled, true 9** had one fresh world with a reversal. V3 accepted it on tests with execution unknown. Its original site check saw seven reversals and zero clear reversals.
- **scaled_noisy, true 20** had two fresh worlds with reversals and one lost world. These counts can overlap. V3 accepted the ideal rank proof despite 66 clear reversals among 67 original reversals and recorded execution as contradicted.

The [independent script](../research/audit/discovery_engine_v3_corrections/codex_recognition_s1/recount.py) verified all unit checksums, identities, plan, specification binding, error identities, duplicate treatment, outcome tables, paired sign tests, Holm decisions, allowance checks and paired interval endpoints. It cross-referenced the reported fresh failures against the original units. It did not regenerate fresh worlds or rerun the judges. The log has 12 endpoint median warnings. The saved units passed numerical serialization checks and no judge crash was recorded.

## Decision and replay

Keep the frozen recognition result. Evaluate the separate search question unchanged. Its primary outcomes concern worst-group regret. The judge's recovery label is secondary and can include a contradicted execution. The search has not started. Aryan owns initialization in [LAUNCH section 2](../research/audit/discovery_engine_v3_corrections/integration_v1/LAUNCH.md). Record the commitment before continuing and follow the [additional saved-record checks](DISCOVERY_ENGINE_V3_INTEGRATION_CODEX.md#launch-sequence).

From the project root, the following reproduces the recount under a new tag without scoring again.

```fish
sha256sum -c research/audit/discovery_engine_v3_corrections/codex_recognition_s1/SHA256SUMS
.venv/bin/python -B research/run_lock.py --out research/audit/discovery_engine_v3_corrections/codex_recognition_s1/recount3 --log research/audit/discovery_engine_v3_corrections/codex_recognition_s1/recount3.log --tag recount3 -- .venv/bin/python -B research/audit/discovery_engine_v3_corrections/codex_recognition_s1/recount.py
```
