# Candidate selection

Saved Large stage recall at 640, IoU 0.50, from the immutable stage-recall file:

| Stage | Recall | Drop from the previous stage |
| --- | ---: | ---: |
| Pre-topk | 0.886633 | |
| Post-topk | 0.691635 | 0.194997 |
| Post-NMS | 0.590371 | 0.101264 |

The locked protocol has no confidence floor. Top-k is 300 per class inside each pyramid level. NMS then keeps 300 per class at IoU 0.50. The larger loss is the per-level top-k. A different global NMS cannot restore a box that top-k already dropped.

`evaluation_decode_config` is unchanged: selection `flat`, 300, 300, IoU 0.50. Official AP uses that object.

`diagnostic_area_reserved_config` uses the same 300 and 300 budgets. Inside a class it reserves one quarter of the budget for boxes whose area is at most 32², then fills the rest by score. Equal scores keep the earlier index. When the current box is small, suppression uses IoU 0.70 instead of 0.50, so a neighboring small object is not removed by the large-object threshold. A synthetic case with two high-score large boxes and one low-score small box keeps the small box under this allocator and drops it under a flat budget of 1.

This diagnostic is not a locked-protocol result. Prediction caches are already decoded, so they cannot measure a new pre-NMS allocator. No new AP50 is claimed.

Factorized inference already multiplies semantic probability by localization quality inside `decode_detections` when quality logits exist. That can change which boxes win the existing top-k. It is a training hypothesis. The historical caches are joint scores and were not re-decoded.
