# AirportVisionNet v1.0 — Evaluation protocol

No airport image was scored.

Detection AP uses the existing 101-point interpolation: at each recall `k/100`, take the maximum precision at that recall or higher, then average the 101 values. Matching is per class. A prediction is paired with a ground-truth box of the same class at the requested IoU, greedily by score. The operational threshold of 0.05 is not applied. `confidence_floor` is null, and a score of 0.01 still ranks.

An image with ground truth and no predictions adds those boxes to the recall denominator, so AP is 0 rather than a skipped class. An image marked `supervision: missing` is omitted. Its predictions are not false positives, and the missing boxes are not treated as verified negatives. After matching, an unmatched prediction whose center lies in an ignore region is dropped. A matched prediction stays a true positive.

The precision-recall field is the score-sorted curve, one point per retained prediction, plus the per-class AP50. Precision at a recall target is the maximum precision among points that have reached that recall. Recall at a precision target is the maximum recall among points that still hold that precision. Size bins use area: below `32²`, below `96²`, and the rest. A true positive is filed under the matched ground-truth box. Per-source AP uses the same class-aware matches, restricted to that source. It does not match across classes.

Segmentation ignores pixels equal to 255. Class ids outside `0 .. num_classes-1` on a valid pixel raise. Mean IoU and Dice average only classes whose union is non-empty. An all-ignore mask returns `unsupported`.

Tracking associates each frame by class and box IoU. Objects that merely swap list order and keep their boxes do not count as identity switches. A ground-truth box with no overlapping same-class prediction is a miss. An unmatched prediction is a false positive. Fragmentation counts a truth id that was missed and later matched to a different hypothesis. Frames without identity annotations return `unsupported`.

Events match one-to-one on type, object id, and a timestamp tolerance. Two entries of the same type at different times stay two events. Missing event truth returns `unsupported`.

These checks used synthetic tensors only.
