# Discovery Engine

**Aryan Sinha** · Research report · 26 December 2026

**Can program search recover a learning rule from examples when several formulas make nearly identical predictions?** The Discovery Engine searches over executable scoring programs. Its central experiment separates two questions. Does the selected program rank new examples correctly? Does it still behave like the intended rule when the data change in a controlled way?

On two synthetic tasks, evolution beat random search by **19.66 and 21.94 percentage points** in mean confirmation win rate. Across all main-study strategies at 20,000 evaluations, 91 of 224 selections passed the performance test. Of those 91, **85 were flagged as shortcuts** by a separate set of tests. Only two passed the diagnostic as mechanism-consistent.

[Worked example](#a-high-scoring-shortcut) · [Study design](#study-design) · [Results](#results) · [Evidence and reproducibility](#evidence-and-reproducibility)

## The research problem

The long-term application is adding a new class to an ordinary pretrained detector. Given a frozen network and a few labelled examples, the goal is to compute new parameters in one enrollment step, with no optimizer, stored exemplars or second detector. A single forward pass should return the old outputs exactly and a useful new class score.

Before testing a rule on real detectors, there is a measurement problem. A candidate can predict well for the wrong reason. Synthetic tasks let us specify a known reference rule, vary the conditions that distinguish it from alternatives, and measure how often a search selects a shortcut. **These experiments test the search procedure. Real detector transfer and exact preservation in that setting remain open.**

## A high-scoring shortcut

In the `shift` task, both classes share a large offset. A candidate from plain evolution at seed 204 used the mean positive support vector and a normalized query. For a query feature vector $h$ its score is

$$
s(h) = \mu_+^\top \frac{h}{\lVert h\rVert_2+10^{-9}}.
$$

| Evaluation | Candidate | Reference | Performance criterion |
|---|---:|---:|---|
| Fresh examples | 95.72% | 99.91% | Within 5 points |
| Second generator | 98.54% | 99.98% | Within 10 points |
| Unrelated positive support | 21.93% | — | Drop of at least 20 points |

It passed all three. Now translate every feature by the same vector $t$. For a stock linear head with weights $W$, replacing its bias $b$ with $b-Wt$ preserves its outputs because $W(h+t)+b-Wt=Wh+b$. The class mean difference also stays unchanged. The candidate instead compares directions from the new origin, which can reverse a ranking.

**A one-dimensional illustration.** Take a positive support mean of 1, a target at 2 and an absent site at −1. The scores are approximately 1 and −1. Subtract 1.5 from all three inputs. The support mean is now −0.5, the target is 0.5 and the absent site is −2.5. Their scores become roughly −0.5 and 0.5. A win became a loss. This toy calculation illustrates the failure mode separately from the recorded experiment.

The recorded selection failed `translate`, `between_origin` and `overshoot`. Across the three transfer strategies, all 42 passing `shift` selections at the larger budget failed both the translation and between-origin probes. A high score alone gave little evidence of invariance.

## Study design

### What a program sees

A synthetic world contains a new target class, support features, simulated stock class weights and biases, stored channel statistics, and unseen query features. A program can combine these inputs using a typed expression language with reductions, vector arithmetic, nonlinearities and matrix operations. The evaluator holds the query labels. Search consumes compute offline, independently of the cost of evaluating the selected formula.

| Per world | Main generator | Second generator |
|---|---:|---:|
| Feature dimensions | 10 | 14 |
| Stock classes | 5 | 6 |
| Positive / absent support examples | 8 / 8 | 10 / 6 |
| Test target boxes / absent scenes | 10 / 10 | 12 / 8 |
| Sites per box / absent scene | 2 / 8 | 3 / 12 |

### What counts as a win

For each test box $B_i$ and absent scene $A_j$, the evaluator compares their strongest sites. For a program $s$ the score of a world is

$$
R(s)=\frac{1}{mn}\sum_{i=1}^{m}\sum_{j=1}^{n}
\mathbf{1}\left[\max_{h\in B_i}s(h)-\max_{h\in A_j}s(h)>\epsilon\right].
$$

Here $m$ and $n$ count boxes and absent scenes. The numerical tolerance is $10^{-9}$ times the largest absolute query score in that world, plus $10^{-300}$. Ties and invalid worlds earn zero. The reported win rate averages over worlds. Box locations are given, so this metric cannot measure localization or detection average precision.

### How a formula is selected

1. **Search.** Random search draws fresh programs. Evolution mutates an aging population and selects parents using subsets of worlds. Both use the same language and scoring rule. The main study also tests periodic restarts, insertion of small precomputed expressions, and their combination.
2. **Choose.** Keep up to eight distinct high-scoring programs that pass a screen for stored examples. On 40 development worlds choose the smallest program within one percentage point of the best.
3. **Confirm.** Apply the three performance criteria above on 100 fresh worlds, 60 worlds from the second generator, and a repeat of the first set with unrelated positive support. The CSV calls this binary result `solved`.
4. **Probe.** Repeat the behavioral check and test task-specific invariances or counterexamples after selection. Each probe uses 40 worlds. For example, `shift` requires at least 99% agreement on pairwise decisions under translation. A repeat performance failure takes precedence. Otherwise, failing any required probe yields a shortcut flag. The diagnostic reports the most frequent verdict across three randomizations, with the first verdict breaking a three-way tie.

The main study compares random search and evolution at 24 and 96 worlds. At 24 worlds it also tests restarts, precomputed expressions and both together. Transfer uses random search, evolution and the combined approach at 24 worlds.

The two main controls vary background noise by channel. `scaled_noisy` adds observation noise and corrupts one in eight support positives. The transfer study uses a shared offset (`shift`) and a misleading stock-class feature (`decoy`) that becomes strong in absent scenes. Transfer here means testing the **search strategies** on different tasks. Each task gets its own search.

## Results

### Better search scores

At 24 search worlds and 20,000 evaluations per seed, each strategy spends 480,000 world evaluations on search. The comparison pairs 16 seeds, 201–216. The two methods see the same evaluation worlds within each seed.

| Task | Random win rate | Evolution win rate | Difference in points | Adjusted p |
|---|---:|---:|---:|---:|
| `scaled` | 66.28% | 85.94% | +19.66 | 0.00073 |
| `scaled_noisy` | 63.29% | 85.23% | +21.94 | 0.00073 |
| `shift` | 95.34% | 98.56% | +3.22 | 0.01660 |
| `decoy` | 95.66% | 99.97% | +4.31 | 0.02344 |

Differences use unrounded rates. The unit of analysis is the seed. One-sided paired sign-flip tests assume symmetric differences under the null. Holm correction covers 16 win-rate contrasts in the main study and four in transfer. Binary pass counts use a separate family of paired sign tests.

### How often did a pass survive the probes?

These counts pool the 20,000-evaluation selections across strategies and world counts. Each main task has seven search configurations, each transfer task three. Multiple runs can select the same formula.

| Task | Selections | Passed performance | Shortcut | Failed repeat behavior | Mechanism-consistent |
|---|---:|---:|---:|---:|---:|
| `scaled` | 112 | 39 | 34 | 4 | 1 |
| `scaled_noisy` | 112 | 52 | 51 | 0 | 1 |
| `shift` | 48 | 42 | 42 | 0 | 0 |
| `decoy` | 48 | 42 | 7 | 0 | 35 |

No strategy reached the prespecified threshold of 12 behavioral passes in 16 seeds on either main task. The best counts were 10 and 11 respectively. The distinction between `shift` and `decoy` also shows how much mechanism recovery depends on the task and its diagnostic.

### A known rule recovered

At seed 216 on `scaled`, combining restarts and precomputed expressions selected a diagonal discriminant rule. With positive and absent feature means $\mu_+$ and $\mu_-$ and channel-wise absent variance $\sigma_-^2$, it computes

$$
w=\frac{\mu_+-\mu_-}{\sigma_-^2}, \qquad s(h)=w^\top h .
$$

Division is elementwise, with a numerical floor of $10^{-9}$ on the variance. This discounts channels with high background variance. The candidate matched the reference at 92.88% on confirmation and 96.91% on the second generator. Its score fell to 25.23% with unrelated positive examples. This is a recovery of a known control. The study has yet to establish a new learning rule.

## Limits and the next experiment

- **Finite probes can miss alternatives.** An audit program using background variance to the power $7/8$ also passed the mechanism diagnostic. Consistency only means that the tested probes failed to distinguish a program.
- **The storage screen is limited.** Structured support data can sometimes be reconstructed from aggregate statistics. The current screen cannot certify deletion in general. Invalid evaluations can also produce a low swapped-support score, so that drop alone cannot prove support dependence.
- **What prompted the V3 review.** V3 searches for inputs on which competing formulas disagree. In development, all 85 flagged shortcuts came within five points of the reference under narrow conditions and only 35 did so over a broader range. Review found that a numerical denominator floor could reverse 14,850 pairwise rankings despite an exact-arithmetic equivalence argument. It also found reporting errors involving missing selections and interpretation of diagnostic improvements.

The revised engine now reports proof and execution separately and accounts for missing selections. The [V3 recognition study](V3.md) has started. A separate study will test whether deliberately choosing counterexamples improves search at equal cost. Neither study has a final result yet.

## Evidence and reproducibility

[Seed-level CSV](v2-seeds.csv) · [Main report with all 16 contrasts](m1__report.json) · [Transfer report with all four contrasts](m1t__transfer_report.json)

The CSV has 640 checkpoint rows from 320 runs of V2, code identifier `b7dcd96678ef981d`. The 5,000 and 20,000 checkpoints share a search trajectory. The JSON files are original aggregate outputs. The following checks use only Python’s standard library. Run them in this directory.

```python
import csv
from collections import Counter
from statistics import mean

with open("v2-seeds.csv", newline="") as file:
    rows = [r for r in csv.DictReader(file) if r["evals"] == "20000"]

for task in ("scaled", "scaled_noisy", "shift", "decoy"):
    group = [r for r in rows if r["control"] == task]
    scores = {}
    for arm in ("random", "evolve"):
        scores[arm] = mean(float(r["confirm"]) for r in group
                           if r["worlds"] == "24" and r["arm"] == arm)
    gain = 100 * (scores["evolve"] - scores["random"])
    passes = [r for r in group if r["solved"] == "True"]
    print(task, round(gain, 2), len(passes), Counter(r["mechanism"] for r in passes))
```

The `both` arm combines restarts and precomputed expressions. The columns `ref_confirm` and `ref_second` store the corresponding reference scores. `swapped` uses unrelated positive support. `failed_probes` lists the union of failed cases across the three diagnostic repetitions, while `mechanism` records their voted verdict. Filter by `arm=evolve`, `control=shift` and seed 204 for the worked example.

This release supports rechecking the V2 tables. Repeating the search, replaying individual probes and verifying the V3 development observations require additional code and evaluation materials outside this release.
