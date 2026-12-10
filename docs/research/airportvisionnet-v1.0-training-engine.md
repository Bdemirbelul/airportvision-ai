# AirportVisionNet v1.0 — Training engine

Training is prohibited. The engine is implemented and locked. `python -m app.research.airportvisionnet.v1.train` calls `require_training_authorization` before it parses a stage into a message. It does not load a dataset, allocate a model, construct AdamW, start workers, or run a step. With `--authorize-training` it still stops after that message.

`assemble_optimizer` would build AdamW, and it calls the same lock first. Nothing in this package calls it.

## Stages

| Stage | Trainable modules | Objective |
| --- | --- | --- |
| A | detector | detection |
| B | segmentation | segmentation |
| C | detector and segmentation | multitask |
| D | evidence adapter | detection |
| E | temporal fusion | temporal |
| F | every attached module | multitask |

`apply_stage` sets `requires_grad` and reports the trainable count. A stage whose module is missing raises. `parameter_group_specs` returns a name, a learning rate, and the live parameters. It does not wrap them in an optimizer. Bias and norm decay are not split yet; a trainable group uses weight decay 0.05 in the spec.

## Optimization math

Warmup step `t`, before `warmup_steps` updates have finished:

```text
lr(t) = lr_base × (t + 1) / warmup_steps
```

After warmup, with progress `p` from 0 to 1 across the remaining updates:

```text
lr(t) = lr_base × (min_ratio + (1 - min_ratio) × 0.5 × (1 + cos(π p)))
```

Gradient clipping multiplies the gradient by `max_norm / norm` when the global norm is larger, and by 1 otherwise. A non-finite norm is not clipped into a finite update; the controller skips it.

`UpdateController.observe` increments a micro-batch only when the batch has at least one valid supervised sample and the caller reports finite values. The optimizer flag and the scheduler flag both become true only when `pending` reaches `accumulation_steps`. A skipped batch does not advance the scheduler and does not consume an accumulation slot.

An all-ignore detection batch already returns a connected zero from the detection loss. A temporal term without flow returns a connected zero. Those zeros keep the graph connected and are not an update by themselves; the controller still needs `valid_samples > 0` from the caller.

Reported counters, when a future loop exists, are the controller's updates and skipped counts, the scheduled learning rate, the loss parts already returned by `multitask_loss`, and the per-sample availability list. They are not filled from a run.

## Evidence and temporal gradients

`F_enhanced = F_rgb + g × (W E + b)` with `W = 0`, `b = 0`, and `g = 1`. The forward value matches RGB. `W` and `b` have a nonzero gradient when `E` is not degenerate. `g` waits until `W` or `b` moves.

`TemporalFusion` keeps a zero residual and a gate bias of −4, so the forward map matches the current features. The residual convolution has an immediate gradient because the gate is about 0.018, not zero. The gate and the motion projection have a zero gradient at that initialization because the residual they pass through is zero. After the residual weights move, those paths conduct. Confidence below `min_confidence` skips fusion for that step; the module is not permanently disconnected.

The temporal loss is a masked L1 between the current map and `warp(previous, forward_flow)`. Pixels with a zero validity or confidence mask are excluded. No flow means no penalty. Sampling at `current - forward` is exact for translation and an approximation for other fields.

## Memory estimate

`estimate_training_memory` is analytical. AdamW is counted as 12 fp32 bytes per RGB parameter. Activations are `12 × batch × fused_channels × (resolution / 32)²`, in 2 bytes when AMP is requested and 4 otherwise. Checkpointing halves that activation term. The result is marked `measured: false`. It is not a batch-size limit.

On Windows the loader plan uses spawn and zero workers unless the caller sets a count. It does not start a process. CUDA and BF16 are reported by capability flags, not by a matmul benchmark.

## Batching

`collate_samples` stacks images and keeps boxes, masks, and `TaskAvailability` per sample. `supervised_indices` selects one task. `sample_order` is reproducible from a seed. Source balancing is round-robin. A sample with a small object may be appended once. It is not copied further.
