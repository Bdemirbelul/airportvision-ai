# AirportVisionNet v1.0 — Integration hardening

The findings below were checked against the source on `fa424ca`. Training was not run, and no optimizer step was taken.

## Confirmed defects

| Finding | What the code did | What it does now |
| --- | --- | --- |
| A. Image formats | `load_image` accepted PPM and `.pt` only. | JPEG, JPG, and PNG decode through Pillow. PPM and tensor fixtures remain. EXIF orientation is applied, and the manifest height and width must match the oriented image. |
| B. Device and AMP | The model moved to the device. Batch tensors stayed where the loader left them. AMP was a string check. | `move_batch` moves images, boxes, labels, masks, ignore boxes, and class supervision. `amp_plan` enables CUDA autocast. FP16 uses a gradient scaler and unscales before the clip. BF16 does not use that scaler. CPU mixed precision raises. |
| C. Partial labels | The real loss factory built `torch.ones` for every class and an empty ignore list. | `compute_batch_loss` reads `class_supervision` from the batch. A missing detection state is an all-false vector. |
| D. Accumulation | Each micro-batch backward used the full loss. An invalid batch cleared gradients and left `pending` unchanged. The scheduler counter moved inside `observe`, before `optimizer.step`. | Each finite micro-batch contributes `grad(L) / K`. An invalid batch sets `pending` back to 0 and clears gradients. `commit` runs only after a step that was not an AMP overflow. |
| E. Stages | `_real_factories` built the RGB detector for every stage, and the loss was detection-only. | `build_stage_model` returns the RGB detector for stage A and a `MultiTaskModel` with the stage's heads after that. The loss follows the stage and the sample flags. |
| F. Checkpoints | The loop accepted a callback and the real factory did not pass one. Resume fields were not on the CLI. | `--resume`, `--init-checkpoint`, and `--checkpoint-every` reach `TrainConfig`. A successful update calls the checkpoint callback. A trained label still requires `readiness_allowed`. This run did not write one. |
| G. Letterbox | `decode_detections` inverted the letterbox, then the predictor inverted it again. | The decoder is the only inversion. The predictor keeps those coordinates. Segmentation crops the padding before a nearest resize to the source size. |
| H. Runtime | A provider with `predict` returned before the classical pipeline. | RGB-only skips motion. Every other mode runs the stream pipeline and passes the evidence dict into `predict`. One `forward_tasks` call serves detection and segmentation. |

## Normalization

Equal micro-batches use `g = (1/K) Σ grad(L_i)`. `L_i` is already the mean over that micro-batch, with `Z+` and `Z-` defined in `losses.py`. Sample counts do not reweight the micro-batches. An unequal-count policy is not implemented.

## What is still blocked

There is no authorized training run. Stage B and stage E are executable on synthetic masks and flows. A real manifest that lacks masks or frame indexes still makes those stages unavailable in preflight. No checkpoint in this change is marked trained. Production promotion still raises.
