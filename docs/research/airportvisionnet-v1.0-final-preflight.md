# AirportVisionNet v1.0 — Final preflight

Training remains unauthorized. This document records the control fixes, the preflight result, and the tests. It is not an accuracy report.

## Control fixes

AMP. `GradScaler.step` returns `None` both when AdamW runs and when overflow skips the step. The loop records `get_scale()` before `step` and again after `update`. A scale that stays the same or grows is a successful update. A scale that drops is overflow: gradients are discarded, the accumulation window is aborted, and the scheduler does not advance. FP16 gradients are unscaled before the clip. BF16 does not use an FP16 scaler. A scaler object without `get_scale` still treats an explicit `False` return as a skip, which is how the older mock behaves. Tests cover a `None` return on a successful step and a `None` return on a skipped step that halves the scale. No real `GradScaler.step` or AdamW update was executed.

Resume. A resume restores the model, the optimizer state, the AMP scaler state when `amp_state` is a dict, the successful-update counter, the scheduler step, `epochs_completed`, and the full Python, NumPy, and PyTorch CPU RNG states. CUDA RNG state is restored when it was captured. The sampler record stores the seed, the epoch, and `cursor: null`. The DataLoader cursor and worker RNG are not in the file. The supported exact boundary is the start of an epoch after `epochs_completed`, with the update counter already advanced. A mid-epoch checkpoint (`boundary` = `update`) restores those counters and then restarts that epoch's loader at the first sample. Resume does not rewrite the checkpoint. Profile, stage, and resolution must match when those fields are present. `init_checkpoint` loads weights only and leaves the counters at zero.

Fingerprint. Checkpoints store `content_fingerprint` of the manifest, not the path string. See the dataset report for what that digest covers.

Validation. `validate_every` of 0 leaves the callback uncalled. A positive interval builds the val dataset with purpose `evaluate`, so the training flip policy is not applied, and a DataLoader with sampler `none` and zero workers. The callback sets eval mode, runs under `inference_mode`, pools the batches, scores detection for stages A, C, D, and F, and can attach a segmentation report for stages B, C, and F when a mask was produced. It restores the previous train or eval mode, writes `val-<update>.json`, and writes `best.json` when the configured metric improves. The metric is AP50. The test split is not used. The callback was tested with synthetic boxes and a stub predict. It was not run on airport images.

Augmentation and sampling. The training factory passes `AugmentPolicy` with horizontal flip probability 0.5. That value is a fixed contract, not a tuned result. Photometry stays identity. The policy is applied only when purpose is `train`, and it is seeded by seed, epoch, and index. Flip, scale, and translation update the image, boxes, masks, ignore boxes, and the padding mask, and they mark the coordinate system `canvas-augmented` so a stale letterbox inverse is not applied. Validation purpose does not use the policy. Epoch shuffling uses `torch.randperm` seeded by seed plus epoch. Stage E asks for sequence order. Sequence order is `(sequence_id, timestamp, frame_index)`. Rows missing those fields stay in file order. The current airport manifest has sequence ids and no timestamps, so that order does not create temporal pairs.

Stage supervision. Stages A and D count detection. Stage B counts segmentation. Stages C and F count a sample that has detection or segmentation. Stage E counts temporal only when the batch also carries `temporal_flows`. A count of zero skips the forward and leaves the open window in place. A non-finite micro-batch still clears it. A short window at the end of an epoch is one update, with gradients rescaled from `1/K` to `1/M`. The scheduler advances only after `commit()`, which happens only after a successful optimizer step. Checkpoint evidence uses that successful-update counter.

Warmup. `TrainConfig.warmup_steps` defaults to 100 and is the value the cosine schedule uses. The prepared campaign sets 500. The previous loop had the schedule hardcoded to one warmup step.

## Preflight result on the training release

Command, from `backend`, which was run:

```text
python -m app.research.airportvisionnet.v1.train --preflight --manifest data/external/unified/airport-unified-v1.0.0/manifest.json --stage A --device cuda --amp bf16 --profile base
```

| Section | Result |
| --- | --- |
| Dataset | Compatible. Train rows 6,835, suffix `.jpg`, missing files 0, images opened 2, split isolation accepted, class mapping `airportvision-ontology-0.5.0`. |
| Stage eligibility | Stage A available. |
| Hardware | CUDA BF16 plan accepted. No FP16 scaler. |
| Numerical correctness | `not-executed-by-preflight`. The synthetic suite is separate. |
| Resources | Output directory writable. |
| Execution | No checkpoint was supplied, so the checkpoint check is vacuously compatible. |
| Authorization | `training_authorized` false. `execute` false. |

`accepted` true means those checks passed. It does not authorize training. The 10 train rows without detection supervision do not fail this check, because stage support is true when any row is supervised. Those rows are skipped later by the stage-aware counter.

Preflight refuses a report of accepted when the split is empty, no image decodes, a required task is absent, the class mapping disagrees, `validate_groups` reports leakage, a required image is missing, the device or precision plan raises, the output directory is not writable, or a supplied checkpoint's profile or stage disagrees. The test split raises before any decode. Unit tests cover the empty split, a missing file, and a foreign ontology version.

## Tests

`pytest` on the seven v1 modules reported 53 passed:

| Module | Tests |
| --- | ---: |
| `test_airportvisionnet_v1.py` | 16 |
| `test_airportvisionnet_v1_systems.py` | 10 |
| `test_airportvisionnet_v1_integration.py` | 8 |
| `test_airportvisionnet_v1_preflight.py` | 7 |
| `test_airportvisionnet_v1_engine.py` | 5 |
| `test_airportvisionnet_v1_executable.py` | 4 |
| `test_airportvisionnet_v1_multitask.py` | 3 |

The new tests cover the content fingerprint, a scaler that returns `None`, overflow that halves the scale, stage-valid sample counts, RNG and resume round trip without rewriting the file, preflight rejections, validation mode restoration with a persisted report, and epoch versus sequence order. No test constructed AdamW or passed `--execute`.
