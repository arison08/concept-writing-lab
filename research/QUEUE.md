# Experiment queue (not yet run). Run one at a time, in this order.
Do NOT run while random_search_baseline.py or weight_edit_search.py is still running (GPU/CPU contention).
Each step writes its own result file in the folder shown. Tuning split only, except the final comparison.

## 0. Highest priority (ready, not run)
0a. DISCOVERY TEST: can the search find a planted direction without being told which one?
    .venv/bin/python research/discovery_test.py      (~40 min)
    -> research/results/discovery_test.json
    Read: "found the planted component" rate over 3 seeds, and held-out recovery of the selected edit.
0b. Planted-fault repair, harder version (outlier x3 on 32 channels; dead channels 32)
    .venv/bin/python research/planted_fault_repair.py   (~70 min)
    -> research/results/planted_fault_repair_tune.json

## A. Paper-derived tests (new, ready)
1. Direction removal on features.0 (Fan et al. operator; BN folded, exact check first)
   .venv/bin/python research/direction_removal_features0.py
   -> research/results/direction_removal_features0_tune.json
   Check: folded AP must equal original AP.
2. Planted-fault repair (known fix; recovery vs random controls)
   .venv/bin/python research/planted_fault_repair.py
   -> research/results/planted_fault_repair_tune.json
3. Right-sizing curve and depth test (no training)
   .venv/bin/python research/right_sizing.py
   -> research/results/right_sizing_tune.json
4. Flow map including the detection heads (features.0 feeds the heads directly)
   .venv/bin/python research/flow_with_heads.py
   -> research/results/flow_with_heads_tune.json

## B. Earlier plan, not yet run
5. Shifted-null labels, features.0, tuning
   .venv/bin/python detector/dissect.py --layer features.0 --data tune --tag shiftnull
6. features.1 labels and specificity, tuning
   .venv/bin/python detector/dissect.py --layer features.1 --data tune --causal 20 --controls 20
7. MOT17-02 extract (motmetrics already installed)
   cd ~/data/mot17 && unzip -q MOT17.zip "train/MOT17-02-FRCNN/*"
8. Tracking: cache detections, then evaluate
   .venv/bin/python tracking/cache_dets.py --seq ~/data/mot17/train/MOT17-02-FRCNN
   .venv/bin/python tracking/evaluate.py --seq ~/data/mot17/train/MOT17-02-FRCNN

## C. Matched-budget comparison (after the edit search has finished)
9. Head fine-tune arm (30 min)            .venv/bin/python comparison/finetune_head.py --minutes 30
10. Editability-training arm (30 min)     .venv/bin/python comparison/finetune_editable.py --minutes 30
11. Held-out comparison, once
    .venv/bin/python comparison/compare_heldout.py --finetune comparison/results/finetuned_head.pt \
        --finetune-editable comparison/results/finetuned_editable.pt --edit-channel <C> --edit-factor <F>
    (<C>, <F> from detector/results/edit_search_result.json)

## D. Housekeeping
12. Delete the 0-byte file: rm ~/data/video/shibuya_crossing.webm   (ask first)

## E. Atlas of features.0 (requested order: 3, 4, 1, 2). Run one at a time.
E3. Intervention atlas, 672 channels, per-category AP and head changes (~5-6 h, resumable)
    nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="atlas stage 3" .venv/bin/python research/atlas_intervention.py > research/results/atlas_intervention_log.txt 2>&1 &
    -> research/results/atlas_intervention.jsonl
E4. Composition: pairs among the 15 most important channels + 10 controls (~1 h; needs E3 finished)
    nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="atlas stage 4" .venv/bin/python research/atlas_composition.py --top 15 --controls 10 > research/results/atlas_composition_log.txt 2>&1 &
    -> research/results/atlas_composition.jsonl
E1. Weights atlas (CPU only, minutes)
    .venv/bin/python research/atlas_weights.py
    -> research/results/atlas_weights.json
E2. Activation patches (light GPU, minutes)
    .venv/bin/python research/atlas_patches.py
    -> research/results/atlas_patches/ch_000.png ... ch_671.png, research/results/atlas_patches_index.json
