# AirportVisionNet v0.5.0 — Failure analysis

The spatial detector learns image-conditioned boxes on sixteen aircraft images and transfers part of that recall to the development validation split. It does not beat the Medium control under the same aircraft-only protocol, and its score fires on the wrong places in the training set itself.

## What failed

On 1,439 validation images and 2,490 aircraft, after 960 updates:

- Spatial AP50 is 0.112. Medium AP50 is 0.164.
- Spatial precision is 0.058, with 19,498 false positives, 13.5 per image. Medium precision is 0.578, with 461 false positives, 0.32 per image.
- Spatial recall is 0.484, against Medium recall 0.254. The extra recall does not compensate for the false positives in AP50 or AP50–95 (0.0338 against 0.0574).
- Small-object AP50 is about 0 for both.
- Median matched center is 31.0 px for spatial and 31.4 px for Medium. Neither is a 50 px success, and neither is a localization win.
- The 128-image checkpoint's peak score on a blank image is 0.110, and on noise it is 0.112. Both are above the 0.05 decode threshold.

The sixteen-image checkpoint is a different regime. Its blank peak is 0.0298, a flip moves the nearest box by 0.037 px, and a 16 px shift moves it by 0.020 px. Its noise peak is still 0.348. Memorizing sixteen images did not produce a score that is silent on noise.

## What did not fail

The geometry path is not the v0.1 interior-cell failure. A large box is assigned only inside its center radius and its size range. The repeated oracle, with the half-cell residual for boxes that contain no cell center, scores AP50 1.0 with every one of the 57 aircraft placed. On the sixteen-image model, the median IoU at the assigned cells is 0.962 and the decoded median center is 1.08 px. On sixteen of the 128 training images, assigned-cell median IoU is still 0.793.

The training/validation gap is therefore not "the head cannot represent a box." On the 128 training images themselves, decoded AP50 is 0.711 and the false-positive rate is already 12.7 per image. Validation keeps a similar false-positive rate, 13.5, and loses center accuracy from 10.1 px to 31.0 px.

## Mechanism

Three measurements point at the score, not at the distance formula.

1. Validation emits 313,644 cells above 0.05, about 218 per image, before the top-100 cap and NMS. The cap is why the saved detections are not a v0.1-scale cloud. It is not why the precision is 0.058. The same cap is in the official protocol, and the false positives that survive it are enough to lose AP50 to Medium.
2. Quality is supervised only on positive cells. A background cell can keep a high quality logit. The decoded score is the product of class probability and quality, so a modest class score is enough to pass 0.05. That product is the same quantity used in training and in decoding, so this is not a train/inference formula mismatch. It is a background class score that the focal term did not hold down.
3. Silencing P2 at inference, without retraining, drops the 256-image false-positive rate from 14.37 to 9.03 per image and drops recall from 0.590 to 0.521. AP50 falls from 0.206 to 0.179. P2 adds true positives and false positives. Removing it does not leave a precise detector. This probe is 256 images, not the full 1,439.

The ground-operations slice of that probe, 18 images and 37 aircraft, has recall 0. The 128-image subset contains only 6 ground-operations images, against 105 diploma-2 images. A zero on that slice is not evidence that the head cannot represent a large aircraft. The sixteen-image model does represent the aircraft it trains on. It is evidence that six images do not carry that source.

Gradient clipping fired on every spatial update. The last 128-image norm was 4.64 under a clip of 1, so the update was scaled by 0.215. The loss still fell and the sixteen-image center reached 1.08 px, so the clip did not prevent learning. Raising it to 10 was already worse for Medium and was not repeated.

## What was not changed after seeing the scores

The 0.05 threshold, the 0.5 NMS, and the clip of 1 stayed put. No second seed was run. Capacity was not increased. The 1,024-image run was not started. The absolute gate of AP50 0.05 would have allowed it, and that flag remains true in `comparison.json`. The matched control is the stronger rule: a larger run of a model that is already less precise than Medium would not identify the score failure more clearly.

## Next experiment

Supervise localization quality on background cells, or otherwise stop a background cell from crossing 0.05, and repeat the same 128-image split against the same Medium checkpoint. The success test is validation AP50 above the Medium value 0.164 with a false-positive rate that is not an order of magnitude worse than 0.32 per image. If that single change does not move precision, the following measurement is the class-score histogram at positive cells versus ordinary cells, before any new backbone.

Do not add motion, a larger encoder, or the full 6,825-image split until that precision gap moves. Stationary aircraft are already the case this model has to solve, and a blank image still produces a score above the operating threshold.
