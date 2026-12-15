# Initialization and the training recipe

This recipe is not running. No optimizer is constructed by the plan.

## Why not the v1.1 schedule

v1.1 Large used a peak learning rate of 1e-4 from scratch. Its class bias at update 8000 stayed near the prior (mean −4.589771 versus −4.595120) while aircraft false-positive scores were high, so the score shift was in the convolutional weights. B1 used 1e-5 from a warm start and is still the strongest 18-class checkpoint. Copying 1e-4 onto a new factorized head is the setting that inflated scores. The candidate uses 1e-5.

The factorized head has new parameters: the quality convolution starts at normal(0, 1e-4) with bias 0, so its sigmoid is about 0.5. The class bias is `log(0.01 / 0.99)`. A short warmup of 200 steps is small next to a randomly initialized quality head. The plan uses 500 warmup steps. That is a hypothesis, not a tuned result.

## Initialization

Default: scratch `v15_large_config()`.

Optional: `load_shape_matched_initialization` copies tensors whose names and shapes match a joint checkpoint. It leaves the quality convolution and any dropped norm affine at the factorized initialization. The caller must pass `acknowledge_untrained_factorized=True`. The report flag `loads_as_trained_factorized_detector` stays false. `load_research_weights` still rejects the joint file. The trainer does not call the copy.

## Optimization, if a later authorization exists

| Setting | Value | Basis |
| --- | --- | --- |
| Optimizer | AdamW, decay 0.05, no decay on bias or norm | Description only. Not constructed. |
| Learning rate | 1e-5 | The B1 peak, not the v1.1 scratch peak |
| Warmup | 500 updates | Longer than v1.4 because the quality head is new |
| Batch | 1, accumulation 8, effective 8 | Fits the measured 640 activation budget |
| Precision | bf16 autocast, FP32 loss | |
| Updates | 12,000 | One campaign, longer than the 8,000 that did not rank |
| Resolution | 640 only | Do not repeat the confounded 960 schedule |
| EMA | Off | No measured reason to spend the extra state |
| Seed | 4101 | |
| Sampler | `sequence_capped` | Thins sequences longer than 400 without dropping rare-class frames |
| Clip | Historical clip of 1 | Not retuned |

Validate every 1,000 updates on the locked 640 protocol. Write checkpoints every 1,000 updates into a new directory. Stop if the loss or the gradient is non-finite, or if a large fraction of logits stay above 8 for two validations. Resume from the last finite file. The assignment transition is config, not a checkpoint field.

Hardware is an RTX 5070 Ti Laptop with 12 GB. One measured v1.5 detection loss at 640 and batch 1 peaked at 2,630,283,264 bytes (2.45 GiB). The loss was finite and assignment received predictions. Optimizer state is not in that peak. Two FP32 AdamW copies are about 0.17 GiB, and that figure is an estimate. A second canvas was not measured.

## Milestones, not extra campaigns

1. Update 1,000: finite loss, class-score histogram, false positives per image at 0.50.
2. Update 4,000: locked AP50 and AP50–95, per-class AP, stage recall. Compare with B1 0.045924 and Large 0.019736.
3. Update 12,000: the same metrics. If the eight scarce classes are near zero, the next action is data acquisition, not another architecture pass.
