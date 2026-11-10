#!/usr/bin/env bash
F=$(python3 -c 'import ultralytics.utils.loss as m; print(m.__file__)')
echo "$F"
grep -nE 'class v8DetectionLoss|class v8SegmentationLoss|def __call__|def loss|self\.bce|bce\(|target_scores_sum =|im_file|def init_criterion' "$F" | head -50
T=$(python3 -c 'import ultralytics.nn.tasks as m; print(m.__file__)')
grep -nE 'def init_criterion|v8SegmentationLoss|def loss' "$T" | head -20
