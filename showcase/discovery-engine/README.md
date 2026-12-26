# Discovery Engine

**Aryan Sinha** · Synthetic experiments · 26 December 2026

Can a program search recover the rule behind a task, or does it just find a formula that scores well on the examples it sees?

**The strongest result so far is a gap between performance and understanding.** On two synthetic tasks, evolutionary search beat random search by roughly 20 percentage points. Across all search strategies at the larger budget, 91 selections passed the performance test. A separate diagnostic flagged 85 of them as shortcuts.

[Results by seed](v2-seeds.csv) · [Main study](m1__report.json) · [Transfer study](m1t__transfer_report.json)

## How the search works

The long-term goal is to add a new class to a pretrained network from a few examples without running an optimizer at enrollment or changing existing outputs. The engine searches for small programs that could implement such a rule. Search itself takes computation.

1. Generate artificial feature vectors for a target class and for scenes where that class is absent. A synthetic “world” is one instance of this task with its own examples and test scenes.
2. Build candidate formulas from operations such as means, variances and dot products. Evolution modifies promising candidates. The random baseline samples candidates independently.
3. Score each candidate by how often a target beats the strongest competing location in an absent scene. Screen the finalists for stored examples and choose a formula on separate development worlds.
4. Test that choice on fresh worlds. Then probe whether the formula behaves like the intended rule when the inputs change. These probes do not influence selection.

For example, in the `scaled` task, background noise varies by feature channel. In seed 216, the combined search strategy recovered this familiar diagonal discriminant rule, with the division applied channel by channel.

$$
w = \frac{\mu_{+}-\mu_{-}}{\sigma_{-}^{2}}, \qquad s(h)=w^\top h
$$

The rule discounts noisy channels. Recovering it is a useful control because the intended solution is known. It establishes no claim of originality.

## What V2 found

The table compares plain evolution with random search at 24 search worlds and 20,000 candidate evaluations per seed. Each row uses 16 matched seeds. The first two tasks form the main study. The second two test the same search strategies on other synthetic problems.

| Task | Random win rate | Evolution win rate | Difference in points | Adjusted p |
|---|---:|---:|---:|---:|
| Unequal channel noise (`scaled`) | 66.28% | 85.94% | +19.66 | 0.00073 |
| Additional noise and corrupted examples (`scaled_noisy`) | 63.29% | 85.23% | +21.94 | 0.00073 |
| Common offset (`shift`) | 95.34% | 98.56% | +3.22 | 0.01660 |
| Misleading feature (`decoy`) | 95.66% | 99.97% | +4.31 | 0.02344 |

The differences use unrounded confirmation win rates. The one-sided paired sign-flip tests assume symmetric differences under the null. Holm correction covers 16 win-rate contrasts in the main study and four in transfer. Binary pass counts were tested separately.

**Reliability remained below the target.** A selected formula had to finish within five percentage points of a reference on 100 confirmation worlds and within ten points on 60 worlds from another generator. Its score also had to drop by at least 20 points when given unrelated positive examples. No strategy reached the required 12 passes in 16 seeds on either main task. The best counts were 10 and 11 respectively.

## What the score missed

Of the 91 passing selections in the main study at 20,000 evaluations, 85 showed shortcut behavior, four failed additional behavioral checks and two behaved consistently with the intended mechanism. These are selections across repeated, related runs. They can include the same formula more than once. Passing a limited set of checks cannot prove equivalence.

The transfer study illustrates the distinction. On `shift`, all 42 passing selections at the larger budget were sensitive to where the coordinate origin was placed. On `decoy`, 35 of 42 passing selections agreed with the intended mechanism on the checks used.

## Why V3 is on hold

V3 seeks counterexamples where competing formulas disagree. In a development check, all 85 previously flagged shortcuts scored within five points of the reference under the narrow setting. Only 35 did so under a broader range of allowed conditions.

Review also found a flaw in the evaluator. A formula that preserved rankings in exact arithmetic reversed all 14,850 tested pairs in one numerical example because the implementation imposed a minimum denominator. Two reporting rules could also overstate what the comparisons showed. The planned V3 studies remain unscored pending corrections and review.

**Scope.** These experiments use invented features. They establish neither a new learning rule nor performance on real detectors.

## Check the results

The [CSV](v2-seeds.csv) contains 640 checkpoint rows from 320 runs. Each run contributes two budgets, 5,000 and 20,000 evaluations. The budgets share a search trajectory. Both JSON reports are original aggregate outputs from V2 code identifier `b7dcd96678ef981d`.

- To reproduce the table, filter to `worlds = 24`, `evals = 20000` and arms `random` and `evolve`. Average `confirm` by control and arm, then multiply by 100.
- To check the shortcut count, start again with all arms and both world counts. Keep `scaled` and `scaled_noisy` at `evals = 20000`, filter to `solved = True` and count by `mechanism`.
- The columns `ref_confirm` and `ref_second` give reference scores. Compare them with `confirm` and `second`. The foreign-positive score is `swapped`. The stored `solved` field records the performance test alone.

This release includes the V2 results needed to check the summaries. The engine implementation and private evaluation material remain outside this release.
