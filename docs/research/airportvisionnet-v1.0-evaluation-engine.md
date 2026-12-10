# AirportVisionNet v1.0 — Evaluation engine

Training is prohibited, and so is a dataset evaluation. These functions score tensors the caller already has. They do not read airport images.

## Detection

`detection_scores` ranks every supplied score. `confidence_floor` is null. The operational threshold of 0.05 is not applied, so a true box with score 0.01 still matches.

AP50 is the mean, over classes that have ground truth, of the 101-point interpolated average precision at IoU 0.5 from `metrics.average_precision`. AP50–95 repeats that mean at IoU 0.50, 0.55, …, 0.95 and then averages those means. A class with no ground truth contributes `None`, not a zero that looks perfect.

Size bins use box area: small below `32²`, medium below `96²`, large otherwise. False positives per image count unmatched predictions. Per-source AP uses the truth record's `source` string. The precision-recall list is the per-class AP50 values, not a plotted curve from the airport set.

## Segmentation

`segmentation_scores` expects class-index maps. Pixels equal to 255 are ignored. Per-class IoU and Dice skip classes with an empty union. Mean IoU and mean Dice average the classes that remain. Pixel accuracy is computed on valid pixels. The confusion matrix is `num_classes` square. An all-ignore mask returns `unsupported`.

## Tracking and scene

`tracking_scores` counts an identity switch when the hypothesis id for a truth id changes between frames, and it counts that change as a fragmentation. Missing identity lists return `unsupported`.

Activity, occupancy, and event helpers return `unsupported` when ground truth is absent. When both lists exist, activity and occupancy report accuracy, and events report set precision and recall. These are not operational alert scores. `certified_alert` stays false on the event objects themselves.

No AP, mIoU, or tracking number in this file comes from the airport validation split.
