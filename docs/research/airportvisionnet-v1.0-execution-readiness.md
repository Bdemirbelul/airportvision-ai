# AirportVisionNet v1.0 — Execution readiness

These columns are separate. A synthetic pass is not a measured airport score and not a production approval.

| Component | Source | On the execution path | Synthetic check | Real dataset checked | Hardware measured | Empirically validated | Production approved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RGB profiles | Yes | Stage A factory | Toy forward and loss | Manifest audited | Synthetic 640 batch-1 memory | No | No |
| JPEG and PNG loader | Yes | Dataset and preflight | Temporary files | 32 train/val images, 0 failures | No | No | No |
| Class supervision | Yes | `compute_batch_loss` | Unsupervised class gradient is zero | Class counts recorded | No | No | No |
| Stages B–F construction | Yes | `build_stage_model` | Seg, adapter, and temporal grads on the toy net | B, C, E, F lack full supervision | No | No | No |
| Accumulation and AMP plan | Yes | `execute_training` | Scale comparison, window reset, mock overflow | No | BF16 plan accepted | No | No |
| Checkpoints | Yes | Resume and the execute callback | Full RNG round trip; file not rewritten | Fingerprint stored | No | No | No |
| Inference coordinates | Yes | Decoder, predictor, runtime | One inverse; mask crop | No | No | No | No |
| Research runtime | Yes | `VideoRuntime.step` | Motion runs with a predictor; one forward | No | No | No | No |
| Production YOLO path | Unchanged | Existing service | Not this package | Historical | Historical | Historical | Separate from v1 |

## Readiness words

Architecture readiness: the profiles and the heads exist. RGB counts remain 14,358,116, 23,449,904, and 40,880,624. Complete counts remain 14,955,189, 24,168,385, and 41,740,993. This change did not add parameters.

Software integration readiness: the dataset, loss, device move, stage factory, checkpoint callback, and runtime call each other. The synthetic tests exercise those calls on the toy network.

Data readiness: `airport-unified-v1.0.0` was audited. Stage A is the eligible first stage. The fingerprint and the counts are in `airportvisionnet-v1.0-dataset-readiness.md`. Image bytes were not re-hashed.

GPU execution readiness: the RTX 5070 Ti Laptop GPU is visible to PyTorch 2.11.0+cu128, and BF16 is supported. Synthetic peaks for Base, Large, and XL at 640 and batch 1 are in `airportvisionnet-v1.0-hardware-readiness.md`. The analytical estimate in `estimate_training_memory` is still `measured: false`. Throughput was not measured.

Training readiness: the loop can run after the owner sets authorization and passes `--execute`. Neither happened. The prepared command does not count as a run.

Model accuracy and production readiness: unchanged. There is no new AP, mIoU, or approved checkpoint.

## Commands that remain unused

```text
python -m app.research.airportvisionnet.v1.train --preflight --manifest data/external/unified/airport-unified-v1.0.0/manifest.json --stage A --device cuda --amp bf16
python -m app.research.airportvisionnet.v1.train --plan --profile base --stage A
python -m app.research.airportvisionnet.v1.train --authorize-training --execute --profile base --stage A --manifest data/external/unified/airport-unified-v1.0.0/manifest.json --resolution 640 --batch-size 1 --accumulation 8 --epochs 16 --max-updates 10000 --learning-rate 1e-4 --weight-decay 0.05 --warmup-steps 500 --seed 4101 --device cuda --amp bf16 --workers 0 --validate-every 1000 --checkpoint-every 1000 --early-stop-patience 5 --early-stop-min-delta 0 --output-dir runs/airportvisionnet-v1/campaign-a-base
```

The first command was run and returned accepted with training still unauthorized. The last command is the training entry. It was not run.
