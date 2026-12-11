# AirportVisionNet v1.0 — Executable training

Training was not executed. No AdamW object was constructed by the tests or by the command that was run.

## What the entry does

`python -m app.research.airportvisionnet.v1.train` with no flags raises `TrainingNotAuthorized` before a dataset, a model, an optimizer, or a worker exists.

`--plan` prints a JSON plan and does not ask for authorization. The plan does not open the unified corpus. It reports the profile, the measured parameter counts, the stage, the annotation requirement, the manifest reference or an explicit statement that none was supplied, the resolution, the batch size, the accumulation count, the effective batch size, the AdamW settings, the update cap, the checkpoint policy, the validation policy, the output directory, the analytical memory estimate, and `authorization: false`.

`--authorize-training` without `--execute` prints that same plan with `authorization: true` and returns. The loop does not start.

`--authorize-training --execute --manifest <path>` is the path into `execute_training`. That function checks authorization again, refuses a missing manifest, checks the AMP plan, opens the dataset, builds the stage model, moves the batch, and runs the stage loss, scaled backward, accumulation, unscale, clipping, `optimizer.step`, and a scheduler commit. The loss reads class supervision from the batch. A successful update can write `trained-unvalidated` only when `readiness_allowed` sees that update. This command was not issued.

`--preflight --manifest <path>` checks suffixes, a couple of images, split isolation, and stage support. It is not training authorization, and it rejects `--execute`.

## Loop rules

A micro-batch with no valid supervision is skipped. It does not clear gradients already accumulated and it does not fill a slot. A non-finite loss or gradient still clears the open window and does not advance the scheduler. Finite micro-batches contribute `grad(L) / K`. A full window of `K` steps at that scale. A leftover window of `M` micro-batches at the end of an epoch is one update, rescaled by `K/M`. `commit` runs only when that step is not an AMP overflow. The learning rate is written onto the optimizer only after a successful step, using the warmup-then-cosine formula in `optimization.py`.

Stage A can run on the RGB detector alone. Stages B through F require the matching module on `MultiTaskModel`. `stage_support` marks a stage unavailable when the supplied records do not contain the needed supervision. It does not create masks or boxes.

The synthetic test drives the loop with a one-parameter module and a recorder that counts `step` calls. That recorder is not AdamW. Two finite micro-batches with accumulation 2 produce a gradient of 1 and one recorded step. A non-finite batch clears the open window. A scaler that reports overflow does not advance the scheduler. A single micro-batch with accumulation 2 produces zero steps.

## Commands that remain unused

```text
python -m app.research.airportvisionnet.v1.train --plan --profile base --stage A --resolution 640 --batch-size 2 --accumulation 8
python -m app.research.airportvisionnet.v1.train --authorize-training --execute --profile base --stage A --manifest <development-manifest> --resolution 640 --batch-size 2 --accumulation 8 --max-updates 1000 --device cuda --amp bf16
```

The second command is not authorized by this change. Large and XL use the same entry with `--profile large` or `--profile xl`. The profile is not chosen from the parameter count. No measured batch size is claimed. The memory figure stays analytical and `measured: false`.
