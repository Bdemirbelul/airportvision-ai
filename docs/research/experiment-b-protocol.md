# Experiment B protocol

Experiment B is not started. This protocol defines the only runs that the failure analysis supports, in an order where each change can be accepted or rejected. AirportVisionNet stays a standalone PyTorch model. No YOLO checkpoint is loaded. The production detector stays YOLO11m at 960 px.

## What is already measured

- Epoch-3 macro AP50 is 0.00716. Aircraft AP50 is 0.129. Seventeen classes are 0.
- The failure is reproduced on training images. One cone image, 160 steps, decoded AP50 0.356, 74 boxes, three unsupervised classes in the output. Sixteen ground images, decoded AP50 0.014.
- A mean prior that pulls unsupervised logits toward -4 does not clear that one-image output at coefficient 1 or 100. `class_prior` remains available and defaults to 0. Turning it on is not Experiment B.
- Assignment covers every validated box. The 0.05 threshold is not hiding dead logits. Do not move the threshold to manufacture a passing score.
- The Experiment A loader over-weights ground mates and withholds diploma vehicle boxes. A replacement fold is specified below and is not applied yet.

## Safety gates

- Do not write into `backend/data/external/runs/airportvisionnet/experiment-a-640/`.
- Do not edit the unified manifest or the frozen test split. `ground:02` and every `split == test` image stay out of every loader.
- Do not train on quarantined person or ground-support-equipment boxes.
- Do not start a 640 or 960 epoch run until the sanity gate below passes.
- Do not score the frozen test split, and do not compare a new fold against the Experiment A 930-image number as if the images were the same.
- Do not describe a training loss as detection quality.

## Sanity gate, before any full run

Run training-only, 320 px, AdamW, learning rate 0.001, no augmentation, seed 4101, score threshold 0.05, no YOLO initialization. Change one thing at a time.

**S0, already recorded.** Current loss. One cone image fails the gate: decoded AP50 0.356, foreign classes present. Four cone images reach AP50 0.407. Sixteen ground images reach AP50 0.014.

**S1, the only next run.** On the same one cone image, add a penalty on negative cells whose objectness exceeds 0.05. Keep the class loss, the GIoU loss, and the threshold unchanged. Pass requires all of:

- decoded class indexes are only compact class 8 (cone)
- decoded box count is at most twice the number of verified cones on that image
- cone AP50 is at least 0.75
- mean IoU of positive-cell boxes is at least 0.75

Fail S1 and stop. Do not add focal-loss changes, a new stride, EMA, or a longer schedule to rescue it. Inspect the negative-objectness histogram instead.

**S2.** Repeat S1 on the four cone images. Same pass rule, using the four-image cone count.

**S3.** Repeat the passing loss on 16 ground training representatives and on the 32-image balanced subset. Pass requires aircraft, worker, and cone AP50 each at least 0.50 on the 16-image subset, and no class that has zero ground truth in an image may be the majority of that image's decoded boxes. This is still memorization. It is not a validation score.

## Full run, only after S3 passes

One change from the passing sanity loss. Call it B0.

- Data: `proposed_development_fold` in `backend/app/research/airportvisionnet/failure_audit.py`. Proposed train is 7452 files (4435 stems): 6146 ground, 820 diploma-2, 486 turnaround. Proposed development val is 848 files (637 stems): ground:04, the Airberlin diploma video, and turnaround screenshots. Shared stems: 0. Test excluded.
- Samples: one representative per stem, then `round_robin_by_source` with seed 4101.
- Input: 640 px, the same resolution as Experiment A. Not 960.
- Optimization: the S3 loss, AdamW 0.001, clip 1.0, cosine schedule, patience 3, batch 16 if it fits, FP32, seed 4101.
- Selection: stop on the mean of the three per-source validation losses, and publish per-source AP50 beside the mean. Do not stop on the pooled loss alone. Experiment A did that, and the pool is mostly one source.
- Report per-class AP50, precision, recall, and the decoded-label census. A class with fewer than 20 training representatives is reported and is not averaged into the headline as if it had been taught.
- `class_prior` stays 0 unless a separate one-image run, after S1, shows a coefficient that removes foreign classes without dropping cone cell IoU below 0.75. That run is not combined with S1.

## Later ablations, each its own run after B0

Do not start these with B0.

| Id | Single change | Why it is not first |
| --- | --- | --- |
| B1 | Class-balanced sampling inside the round-robin | Useful for diploma vehicles. It does not fix background objectness on one image. |
| B2 | Linear warmup for 100 steps | Experiment A diverged in validation after epoch 3. Warmup is a second-order schedule change. |
| B3 | EMA of the weights | Same. It averages whatever the loss learned. |
| B4 | A stride-4 detection head | Cone cell IoU already reaches the 0.5–0.8 range at stride 8. Add a finer stride only if S3 shows small-object recall stuck while large aircraft memorization passes. |
| B5 | Focal γ or α | The current focal loss does train positive-cell labels. Changing γ would confound the objectness result. |

## Explicit non-goals

- No initialization from `yolo11m.pt`.
- No production switch, no change to the 960 px YOLO11m confidence of 0.20, and no edit to the live detector config.
- No person head and no ground-support-equipment head.
- No segmentation and no joint multi-task loss. Background pixels remain 0, and the training CLI still refuses those tasks.
- No frozen-test evaluation.

## Decision

Launch of full Experiment B: **NO-GO**.

The sanity gate S0 failed. S1 is the next permitted training-only run. B0 stays blocked until S3 passes. The fold, the round-robin sampler, and the optional class prior are implemented and tested so that a passing S1 has a place to go. They are not a license to train.
