# AirportVisionNet v1.0 — Campaign B design

Campaign A is finished. These configurations are prepared and unauthorized. Nothing in this note starts an optimizer update.

The primary recommendation is Campaign B1. B2 and B3 are alternatives. Only one of them should be authorized, and only by an explicit decision after this package.

## Why the next run is not a larger network

Base already represents aircraft. Aircraft AP50 reached 0.342 at update 8000. Large-object AP50 reached 0.240 at update 9000. The classes that stayed near zero are either rare diploma-2 labels, or frequent labels whose geometry already has stride-4 cells and whose verified negatives already exist. Cone is the second case: 3,394 objects, mean 7.9 interior cells, 5,087 verified negatives, AP50 about 0.0005.

A wider profile would add capacity on top of a classification term that averages easy background cells, a uniform shuffle in which 6,370 of 6,835 images come from one source, and a cosine schedule that has already reached 1e-06. Those are learning-system failures. The Base weights are the initialization, not the thing to discard.

## Checkpoint

| Checkpoint | Why it is or is not the initializer |
| --- | --- |
| update 7000 | Best AP50–95, 0.013097. Best safety-vest AP50, 0.134. |
| update 8000 | Best official AP50, 0.038944. Best aircraft AP50, 0.342. Large-object AP50 0.227. |
| update 10000 | End of the budget. AP50 0.038678. Learning rate 1e-06. AdamW moments belong to the old objective. |

B1 initializes from `runs/airportvisionnet-v1/campaign-a-base/update-8000.pt` because the campaign's selection metric is AP50. Update 7000 remains the checkpoint to revisit if a later decision optimizes AP50–95 instead. Update 10000 is a valid resume point for the original objective and a poor fine-tune point for a new one.

## Continuation modes

| Mode | Weights | Optimizer | Scheduler | RNG and sampler | When it is the right mode |
| --- | --- | --- | --- | --- | --- |
| Exact resume | Restored | Restored | Restored, including the step counter | Restored | The objective, the sampler, and the resolution are unchanged. Campaign A from update 1000 used this mode. |
| Warm start | Restored | Reinitialized | Restarted at step 0 | Reseeded, cursor 0 | The loss or the sampling distribution changes. Campaign B uses this mode. |
| Fresh | Random | New | New | New seed | A new profile or a discarded run. Not used here. |

Restoring AdamW moments from Campaign A would scale updates for the mean of hundreds of thousands of easy negatives. The new background term uses a few hard cells per class, so the gradient magnitude changes. The moments are the wrong curvature estimate. The warm start loads the 297 finite parameter tensors and builds a new AdamW.

Exact resume still rejects a resolution change. Warm start may change resolution only when `allow_resolution_change` is set, because the Base network is convolutional. B1 keeps 640, so that flag stays off. B3 sets it because the canvas becomes 960.

## Learning-rate schedule

Do not continue at 1e-06. Ranked AP stopped improving once the Campaign A cosine passed about 1e-05. The last productive AP50 checkpoint sits at 1.14e-05.

B1 uses a new warmup-cosine:

| Item | Value |
| --- | --- |
| Peak learning rate | 1e-05 |
| Warmup | 100 updates |
| Budget | 2,000 updates |
| Floor ratio | 0.1 |
| Floor | 1e-06 |
| Rate after 0 completed updates | 1e-07 |
| Rate after 100 completed updates | 1e-05 |
| Rate after 1,000 completed updates | 5.87e-06 |
| Rate after 1,999 completed updates | 1.00e-06 |

The peak revisits the last rate that still moved AP50. It does not return to the original 1e-04. The 2,000-update budget is long enough for four validation checks at a stride of 500 and short enough that a failed objective is visible before another 10,000-update run. Early stop patience is 4 on AP50, with minimum delta 0.

Weight decay stays 0.05. Betas stay (0.9, 0.999). Clip norm stays 1.0. Loss weights stay classification 1, IoU 2, distribution focal 0.5, auxiliary 1. Seed stays 4101. Batch 1 and accumulation 8 stay. BF16 stays. The test split stays unread.

## Campaign B1 — primary

File: `backend/app/research/airportvisionnet/v1/campaigns/b1-balanced-continuation.json`.

| Switch | Value | Evidence |
| --- | --- | --- |
| Continuation | Warm start from update 8000 | Best AP50. New objective, so new AdamW. |
| Background | `hard_negative_per_class`, ratio 3 | Classification loss fell below 0.01 at update 560 while false positives stayed near 4,000 per image. The negative term is a mean over every supervised background cell. Each class keeps its own hard-negative budget, including a class with no positive cell in that image. |
| Class balance | `inverse_sqrt` | Aircraft has 16,938 boxes and ramp-loader has 4. Weights are `min(8, sqrt(n_ref / n_c))` with `n_ref` the lower median, 66. Fuel-truck is 1. Aircraft is 0.062. Ramp-loader is 4.06. The positive term divides by the sum of weights, so equal cell losses still average to the same value. |
| Sampler | `class_balanced` | Diploma-2 is 126 of 6,835 images. Each image is repeated by the rarest class it contains, at most 4 times, and at least once. This is a fixed multiset, not a searched sampling rate. |
| Small-object zoom | Off | Cone, worker, and safety-vest already have stride-4 interior cells at 640. Zoom would change the size distribution in the same run as the supervision change. |
| Resolution | 640 | Keeps the comparison on the learning system. |

The Base architecture, the 18-class head, the ontology, the split, and the ranked-AP protocol stay as they were. No confidence floor is added to the evaluator.

## Campaign B2 — not recommended next

File: `backend/app/research/airportvisionnet/v1/campaigns/b2-aircraft-emphasis.json`.

B2 is a warm start from the same checkpoint with the same hard-negative rule, uniform sampling, and no class weights. The 18-class head stays. It does not train an aircraft-only detector and it does not drop the other classes.

The forensics argue against running it before B1. Aircraft is the class that already learned, and 6,803 training images already contain one. Further aircraft emphasis would spend the next budget on the class with 22 verified negatives and would leave diploma-2 at 126 images.

## Campaign B3 — the small-object follow-up

File: `backend/app/research/airportvisionnet/v1/campaigns/b3-small-object.json`.

B3 keeps the B1 supervision changes and adds two representation changes: canvas 960, and small-object zoom with probability 0.5. Zoom selects one box smaller than 32 squared pixels and scales it until its long side approaches 48 pixels, capped at 3, then places that box's center on the canvas center. The flip draw stays the first random number, so the geometric sequence stays reproducible.

Warm start from update 8000 is allowed to change resolution only because the network is convolutional and the optimizer is reinitialized. Memory at 960 was not measured. Official validation would have to be repeated at 960; the stored 640 predictions cannot be reused as a 960 score.

Run B3 only if B1 leaves small-object AP50 near 0.010. Cone's cells already exist at 640, so a resolution change is not the first experiment.

## What an authorization would run

The prepared B1 command, not executed here:

```text
python -m app.research.airportvisionnet.v1.train --authorize-training --execute --profile base --stage A --manifest data/external/unified/airport-unified-v1.0.0/manifest.json --resolution 640 --batch-size 1 --accumulation 8 --epochs 16 --max-updates 2000 --learning-rate 1e-5 --weight-decay 0.05 --warmup-steps 100 --seed 4101 --device cuda --amp bf16 --workers 0 --validate-every 500 --checkpoint-every 500 --early-stop-patience 4 --init-checkpoint runs/airportvisionnet-v1/campaign-a-base/update-8000.pt --background-strategy hard_negative_per_class --hard-negative-ratio 3 --class-balance inverse_sqrt --sampler-policy class_balanced --small-object-focus 0 --min-lr-ratio 0.1 --recovery-every 250 --output-dir runs/airportvisionnet-v1/campaign-b1-base
```

`--init-checkpoint` without `--resume` is the warm start: weights are loaded, and the optimizer, scheduler, RNG, and sampler restart. The output directory is new, so Campaign A checkpoints are not overwritten.
