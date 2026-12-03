# FCOS 1.20x resize versus matched-FP lower threshold (research/audit/fcos_threshold_match)

Records-only and descriptive. The 300 evaluation images were already scored for the locked 1.20x test; the threshold was frozen on tuning before these records were opened.

- **Tuning selection:** 1.20x at 0.50 spent 184 false positives on 277 images. The original-size threshold 0.4829 gave 846 true positives and 183 false positives (FP gap 1), against 854 true positives for 1.20x.
- **Evaluation (300 images):** 1.20x minus threshold: ΔTP/image +0.037 [-0.030, +0.107], ΔFP/image -0.060 [-0.147, +0.023]. Totals: TP 839 vs 828, FP 175 vs 193 (realized FP gap -18).
- **Who is found:** 48 people only by 1.20x, 37 only by the lower threshold, 791 by both.
- **Original low-confidence cohort (150 matches, baseline score in [0.30, 0.50)):** 1.20x recovered 35.3% [27.4, 42.8], the lower threshold 12.7% [7.1, 18.8]; difference 22.7% [14.4, 31.1]. Both 14, 1.20x only 39, threshold only 5, neither 92.
- **Support:** thresholds apply to the saved capped output. Every image hit the 100-detection cap; 5 images at the frozen threshold and 3 for 1.20x at 0.50 cannot be shown identical to a rerun with that score_thresh. Top-k boundaries are not recorded.

Intervals are 95% paired image bootstraps (5000 resamples, seed 0).
