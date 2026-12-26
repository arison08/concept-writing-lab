# Why a ten-point gain didn’t survive the full test

**Aryan Sinha** · Computer vision research · 26 December 2026

[Research decisions](DECISIONS.md) · [Downloadable fold results](folds.csv)

A detector has to choose **where to look** and **how to score what it sees**. Changing the first step improved a ranking test by about ten percentage points on two YOLO models. Changing both steps together made performance worse. Separating those steps explains why the apparent improvement was misleading.

## The comparison

For a target such as Guitar, take a labelled guitar box and a photo verified to contain no guitar. Pick one location eligible for that box and one location anywhere in the absent photo. The box wins if its score is higher. A tie earns half a win. An unreachable box earns zero.

The original probe is a fitted classifier on frozen detector features. The adjustment uses variation estimated from examples of seven other classes, grouped by label. The shuffle control randomly reassigns the donor labels and repeats the comparison 32 times.

| Which part changed? | YOLOv8n win rate | YOLO11n win rate |
|---|---:|---:|
| Original probe | 34.59% | 35.44% |
| Location choice only | **44.40%** | **46.42%** |
| Location choice only, shuffled labels | 44.32% | 46.56% |
| Both location choice and scoring | 30.01% | 28.03% |

## Where did the gains come from?

The original probe already chose its highest score on each side. Keeping its scoring rule and picking another location cannot raise the target score. A new win therefore requires the **absent photo’s selected score to fall**. The strongest distractor can still be present elsewhere in that photo.

Two selectors could reach the same average by winning entirely different comparisons. To check that, the follow-up measured how much newly gained credit they shared **on the same pairs**. An average shuffle recovered **80.86%** of the genuine grouping’s gross gains on YOLOv8n and **76.46%** on YOLO11n. Omitting one target class at a time while keeping the donor banks fixed gave minimum shares of 79.75% and 72.67%, respectively.

There was still a smaller effect of grouping. At the original locations, scoring with genuine groups beat scoring with shuffled groups by 0.71 and 0.50 percentage points. This is a different comparison from changing where the detector looks.

**Research decision** — Retire this adjustment as a practical candidate. When it controlled both steps, win rates fell by 4.58 and 7.40 percentage points from the original. The project’s goal of adding classes without optimization remains open.

## What the numbers cover

These are descriptive results on eight previously studied Open Images classes and four folds per class. Each target probe used 12 positive and 12 absent training photos. The adjustment had access to 48 nonheld positive photos per other class before filtering. Target boxes restricted which locations could compete. This test cannot establish detection accuracy on unlabelled scenes or transfer to fresh classes.

## Reproduce the numbers

Run the [calculation](check_folds.py) from the repository root with Python 3. It uses only the standard library. Differences use the original fractions before rounding.

```sh
python3 showcase/check_folds.py
```

### Check the arithmetic in a spreadsheet

Open [folds.csv](folds.csv) and filter by detector. Each detector has 32 equally weighted rows. Columns D through L use fractions. Within a fold, the study averaged over absent photos, then boxes in each photo, then photos with boxes.

1. Average columns D through G separately and format as percentages to reproduce the four table rows. The shuffle column averages the outcome of each shuffle after scoring.
2. Subtract the average of I from the average of H to check the effect of grouping at the original locations.
3. For each row, E minus D equals gross gain J minus gross loss K, up to rounding. Gross gain counts newly won credit before losses.
4. Divide the sum of L by the sum of J for the shared fraction. L averages the smaller of the two gains on each pair across shuffles, using the same photo and box weights. The CSV contains these aggregates. Recomputing the pair matches requires the original archives.

### Source records

The table extracts the saved fold rates from G5 and the gain accounting from G6. The full workspace stores both under `research/audit/phase_runs/`. The SHA-256 values identify the exact input files.

| Record | SHA-256 |
|---|---|
| `novel_class_g5_selector/score_v1.json` | `3e618f6d3c127a25de6ad5c635f19b2a0d8d397a8bd441abaa4f167eca89e7a2` |
| `novel_class_g6_reverse/score_v1.json` | `c2b03deeb9610c6281c58c2d53a9c7c507e9dd709cc4ad70a356dc5c32591cb4` |
