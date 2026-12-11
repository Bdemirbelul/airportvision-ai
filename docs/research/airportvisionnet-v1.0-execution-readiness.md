# AirportVisionNet v1.0 — Execution readiness

These columns are separate. A synthetic pass is not a measured airport score and not a production approval.

| Component | Source | On the execution path | Synthetic check | Real dataset checked | Hardware measured | Empirically validated | Production approved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RGB profiles | Yes | Stage A factory | Toy forward and loss | No | No | No | No |
| JPEG and PNG loader | Yes | Dataset and preflight | Temporary files | No | No | No | No |
| Class supervision | Yes | `compute_batch_loss` | Unsupervised class gradient is zero | No | No | No | No |
| Stages B–F construction | Yes | `build_stage_model` | Seg, adapter, and temporal grads on the toy net | No | No | No | No |
| Accumulation and AMP plan | Yes | `execute_training` | Scale, window reset, mock overflow | No | No | No | No |
| Checkpoints | Yes | Resume and the execute callback | Initialized round trip; shape mismatch raises | No | No | No | No |
| Inference coordinates | Yes | Decoder, predictor, runtime | One inverse; mask crop | No | No | No | No |
| Research runtime | Yes | `VideoRuntime.step` | Motion runs with a predictor; one forward | No | No | No | No |
| Production YOLO path | Unchanged | Existing service | Not this package | Historical | Historical | Historical | Separate from v1 |

## Readiness words

Architecture readiness: the profiles and the heads exist. RGB counts remain 14,358,116, 23,449,904, and 40,880,624. Complete counts remain 14,955,189, 24,168,385, and 41,740,993. This change did not add parameters.

Software integration readiness: the dataset, loss, device move, stage factory, checkpoint callback, and runtime call each other. The synthetic tests exercise those calls on the toy network.

Data readiness: not established. Preflight can inspect a manifest the caller names. The airport release was not scanned, so stage eligibility on that release is not claimed here.

GPU execution readiness: the CUDA branch exists and refuses a missing device or an unsupported BF16 request. No throughput or memory measurement was taken. The analytical memory estimate is still `measured: false`.

Training readiness: the loop can run after the owner sets authorization and passes `--execute`. Neither happened.

Model accuracy and production readiness: unchanged. There is no new AP, mIoU, or approved checkpoint.

## Commands that remain unused

```text
python -m app.research.airportvisionnet.v1.train --preflight --manifest <development-manifest> --stage A --device cuda --amp bf16
python -m app.research.airportvisionnet.v1.train --plan --profile base --stage A
python -m app.research.airportvisionnet.v1.train --authorize-training --execute --profile base --stage A --manifest <development-manifest> --resolution 640 --batch-size 2 --accumulation 8 --checkpoint-every 100
```

The last command is the training entry. It is not authorized by this change.
