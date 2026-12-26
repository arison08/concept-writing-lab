"""Recompute the published G5 and G6 summaries from the fold table using Python 3."""
import csv
import math
from pathlib import Path
from statistics import mean


def check(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(detector, rows):
    classes = {r["target"] for r in rows}
    keys = {(r["target"], r["fold"]) for r in rows}
    check(len(classes) == 8 and len(keys) == len(rows) == 32, "Expected 8 classes and 32 unique folds")
    check(keys == {(c, str(i)) for c in classes for i in range(4)}, "Check fold numbers")
    for r in rows:
        gain = r["gross_gain"]
        loss = r["gross_loss"]
        check(math.isclose(gain - loss, r["changed_selector"] - r["original"], abs_tol=1e-12),
              f"Credit mismatch in {detector} {r['target']} fold {r['fold']}")
        check(r["shared_gain"] <= gain + 1e-12, "Shared credit exceeds gross gain")

    def overlap(omit=None):
        kept = [r for r in rows if r["target"] != omit]
        return sum(r["shared_gain"] for r in kept) / sum(r["gross_gain"] for r in kept)

    def rate(column):
        return mean(r[column] for r in rows)

    print(detector)
    for name in ("original", "changed_selector", "shuffled_selector", "changed_both"):
        print(f"  {name:25s} {rate(name):.2%}")
    for name in ("changed_selector", "changed_both"):
        print(f"  {name} vs original  {100 * (rate(name) - rate('original')):+.2f} pp")
    print(f"  Grouping effect at original sites  {100 * (rate('changed_scorer') - rate('shuffled_scorer')):+.2f} pp")
    print(f"  Shared gross gain  {overlap():.2%}")
    print(f"  Lowest share after omitting one class  {min(map(overlap, classes)):.2%}")


if __name__ == "__main__":
    with Path(__file__).with_name("folds.csv").open(newline="", encoding="utf-8") as f:
        data = list(csv.DictReader(f))
    for row in data:
        for name in row.keys() - {"detector", "target", "fold"}:
            row[name] = float(row[name])
            check(0 <= row[name] <= 1, f"Invalid fraction in {name}")
    check({r["detector"] for r in data} == {"YOLOv8n", "YOLO11n"}, "Check detector names")
    for model in ("YOLOv8n", "YOLO11n"):
        summarize(model, [r for r in data if r["detector"] == model])
