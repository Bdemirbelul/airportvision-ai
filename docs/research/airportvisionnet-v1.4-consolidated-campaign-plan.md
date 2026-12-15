# AirportVisionNet v1.4 — consolidated campaign plan

This plan is not authorized to run. `v14_campaign_plan()` raises if `executes`, `training_authorized`, `production_promotion`, or `checkpoint_writes` is true, and it raises if a winning mode is set. Constructing the plan does not build an optimizer.

## Candidate

- Architecture: `v14_large_config()`, Large, 23,450,241 parameters.
- Score: factorized. Quality exponent 1. Quality is supervised on positives with detached IoU and on selected negatives with target 0.
- Negatives: `hybrid_background`, floor 32, cap 64, ratio 3.
- Assignment: `task_aligned`, transition `geometry_dominant`. The transition is config. It is not read from a checkpoint.
- Localization: CIoU plus the existing distribution focal loss and offset term.
- Decoder for the reported metric: `evaluation_decode_config`. No confidence floor. 300 candidates per class. 300 detections. Class-wise NMS at IoU 0.5.

## Initialization

Start from the factorized initialization already in `initialization.py`. Class bias is `log(0.01 / 0.99)`. The quality convolution is normal with standard deviation `1e-4` and bias 0.

Do not strict-load a joint checkpoint. `heads.cls.weight` matches and could be copied later by an explicit step. The dropped GroupNorm affine has no destination, and the quality convolution has no source. A partial copy would not be a trained factorized detector. `loads_as_trained_factorized_detector` stays false. Random components if a later copy is written: the quality convolution, and any tensor whose shape does not match.

## Data

- Manifest: `airport-unified-v1.0.0`. The published audit is the dataset version used here. The live manifest was not in the workspace when this plan was written, so it was not re-counted and it was not edited.
- Splits: unchanged. Test stays closed.
- Eligible validation images on the locked protocol: 1,439 of 1,465.
- Seed: 4101.

## Optimization, if a later authorization exists

| Setting | Value |
| --- | --- |
| Optimizer | AdamW. Decay 0.05 on matrix weights. No decay on bias or normalization parameters. The groups are a description. This plan does not construct AdamW. |
| Peak learning rate | 1e-5. v1.1 used 1e-4 from scratch and left false-positive scores high. B1 used 1e-5 from a warm start. The v1.4 rate matches the lower one and is still a hypothesis. |
| Warmup | 200 updates |
| Batch | 1 micro-batch, accumulation 8, effective batch 8 |
| Precision | bf16 autocast, FP32 loss |
| Gradient clip | The historical clip. Do not retune it on the test set. |
| Resolution | 640 for the whole campaign. Do not repeat the confounded 960 schedule. |
| Updates | 8,000 |
| EMA | Not selected. There is no measured reason to add it inside the same budget. |

Hardware: RTX 5070 Ti Laptop, 12 GB, 32 GB system RAM. One measured Large detection loss at 640 and batch 1 peaked at 2.41 GiB. That measurement includes the forward, the target build, the loss, and the backward. It does not include optimizer state. Two FP32 AdamW copies of 23,450,241 parameters are about 0.17 GiB, and that figure is an estimate.

## Schedule of checks, not of extra training campaigns

- Validate every 1,000 updates on the locked 640 protocol.
- Write a research checkpoint every 1,000 updates into a new run directory. Do not overwrite `update-8000.pt`, the B1 file, or the v1.2 recovery file.
- Stop if the loss is non-finite, if the gradient norm is non-finite, or if class scores saturate (a large fraction of logits above 8) for two validations in a row.
- Recovery: resume from the last finite research checkpoint. The assignment transition is re-supplied by config. It is not inside the file.
- Report AP50 and AP50–95, per-class AP50, pre-topk / post-topk / post-NMS recall, and false positives per image at score 0.50. Compare with B1 (AP50 0.045924) and v1.1 Large update 8000 (AP50 0.019736). The v1.2 recovery (AP50 0.023082) is the third reference.

## If the candidate misses

One campaign first. If it misses, the attribution order is the order of the measured gaps, not a grid of small runs:

1. Ranking: class score histograms and score–IoU correlation, because false-positive scores are the measured Large failure.
2. Candidate coverage: stage recall at the locked budgets, especially cone, worker, vest, and tug. The Large pre-topk to post-NMS drop is mostly the top-k (about 0.195) and then NMS (about 0.101).
3. Assignment: fraction of objects placed, fallback cells, and unrepresentable objects, on the training distribution.
4. Localization: IoU of matched positives. CIoU is a hypothesis, so this is the check that would retire it.
5. Data: classes with fewer than 40 training boxes cannot be expected to carry overall AP50. Aircraft AP50 alone cannot reach an overall 0.50.

Do not open the test split to choose among those checks.

## Authorization

Training authorization: locked. Production promotion: no. AP50 ≥ 0.50: not yet validated.
