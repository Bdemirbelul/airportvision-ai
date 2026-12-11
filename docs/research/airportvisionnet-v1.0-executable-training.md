# AirportVisionNet v1.0 — Executable training

Training was not executed. No AdamW object was constructed by the tests or by the command that was run.

## What the entry does

`python -m app.research.airportvisionnet.v1.train` with no flags raises `TrainingNotAuthorized` before a dataset, a model, an optimizer, or a worker exists.

`--plan` prints a JSON plan and does not ask for authorization. The plan does not open the unified corpus. It reports the profile, the measured parameter counts, the stage, the annotation requirement, the manifest reference or an explicit statement that none was supplied, the resolution, the batch size, the accumulation count, the effective batch size, the AdamW settings, the update cap, the checkpoint policy, the validation policy, the output directory, the analytical memory estimate, and `authorization: false`.

`--authorize-training` without `--execute` prints that same plan with `authorization: true` and returns. The loop does not start.

`--authorize-training --execute --manifest <path>` is the path into `execute_training`. That function checks authorization again, refuses a missing manifest, then opens the dataset, builds the model, applies the stage, builds AdamW through `default_optimizer`, and runs forward, loss, backward, accumulation, clipping, `optimizer.step`, the cosine schedule, logging, checkpoints, and the optional validation hook. This command was not issued.

## Loop rules

A micro-batch with no valid supervision, a non-finite loss, or a non-finite gradient is skipped. The skip does not advance the scheduler and does not count toward the accumulation window. `optimizer.step` runs only when the window is full. A leftover window at the end of an epoch is not flushed. The learning rate is written onto the optimizer only after a successful step, using the warmup-then-cosine formula in `optimization.py`.

Stage A can run on the RGB detector alone. Stages B through F require the matching module on `MultiTaskModel`. `stage_support` marks a stage unavailable when the supplied records do not contain the needed supervision. It does not create masks or boxes.

The synthetic test drives the loop with a one-parameter module and a recorder that counts `step` calls. That recorder is not AdamW. One accumulation window produced one recorded step. A single micro-batch with accumulation 2 produced zero steps and zero scheduler updates.

## Commands that remain unused

```text
python -m app.research.airportvisionnet.v1.train --plan --profile base --stage A --resolution 640 --batch-size 2 --accumulation 8
python -m app.research.airportvisionnet.v1.train --authorize-training --execute --profile base --stage A --manifest <development-manifest> --resolution 640 --batch-size 2 --accumulation 8 --max-updates 1000 --device cuda --amp bf16
```

The second command is not authorized by this change. Large and XL use the same entry with `--profile large` or `--profile xl`. The profile is not chosen from the parameter count. No measured batch size is claimed. The memory figure stays analytical and `measured: false`.
