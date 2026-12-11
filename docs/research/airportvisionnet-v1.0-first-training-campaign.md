# AirportVisionNet v1.0 — First training campaign

This campaign is prepared and was not started. No optimizer update ran. `--execute` was not passed. The test split stays unread until model selection is finished.

The objective of the first run is a reliable detection model on the verified training release, at a scale of thousands of images. It is not a 1, 4, 16, or 128 image memorization experiment.

## Recommendation

Start with Configuration A, the Base RGB detector, stage A, 640 pixels, physical batch 1, accumulation 8, BF16.

Base has 14,358,116 parameters. The measured synthetic forward-and-backward peak at batch 1 was 1,622,900,736 bytes, and the reserved pool was 1,753,219,072 bytes. The estimated AdamW state is a further 114,864,928 bytes. That estimate was not measured. Together they sit far inside the 12,227 MiB card, with the physical batch that was actually profiled.

The training release has 6,825 detection-eligible training images and 1,439 detection-eligible validation images. Base is already the full stride-4 detector. XL has 40,880,624 parameters and also fit at batch 1, with a measured peak of 3,142,775,808 bytes. Extra capacity is not the selection rule. The first question is whether this data contract and this loss generalize. Base is the profile that answers that question with the least unused capacity. Large, at 23,449,904 parameters, is the prepared step if Base underfits. XL stays written down and unselected.

Batch sizes above 1 and resolutions above 640 were not measured. The physical batch stays at the measured value. Accumulation produces an effective batch of 8 without a second concurrent micro-batch on the card.

## Configurations

Files:

- `backend/app/research/airportvisionnet/v1/campaigns/a-base-rgb-detection.json`
- `backend/app/research/airportvisionnet/v1/campaigns/b-large-rgb-detection.json`
- `backend/app/research/airportvisionnet/v1/campaigns/c-xl-rgb-detection.json`

Shared settings, all `execute: false`:

| Setting | Value |
| --- | --- |
| Dataset | `airport-unified-v1.0.0` |
| Fingerprint | `1a6a1ee4c7a3df6f7f0316dbaf13c149a75ad35b1de2739288618f1ab1784727` |
| Class mapping | `airportvision-ontology-0.5.0` |
| Stage | A |
| Resolution | 640 |
| Physical batch | 1 |
| Accumulation | 8 |
| Effective batch | 8 |
| Precision | BF16, no FP16 scaler |
| Optimizer | AdamW, lr `1e-4`, weight decay `0.05`, betas `(0.9, 0.999)`, clip norm `1.0` |
| Schedule | Linear warmup for 500 updates, then cosine down to `0.01` of the base lr |
| Epochs | 16 |
| Max updates | 10,000 |
| Checkpoint interval | 1,000 successful updates |
| Validation interval | 1,000 successful updates, val split only, metric AP50 |
| Seed | 4101 |
| Augmentation | Horizontal flip probability 0.5. Photometry unchanged. |
| Workers | 0 |
| Early stopping | If val AP50 does not improve for 5 validation checks, stop and keep the best update. The loop does not enforce this automatically. |

Ten thousand updates at an effective batch of 8 are about 80,000 image presentations, roughly 11 to 12 passes over the 6,825 eligible training images. The 16-epoch cap is there so a shorter epoch does not end the run first. The 10 train images without detection supervision are skipped and clear the open accumulation window. They are few relative to the eligible set.

## Future command

Run from `backend`, only after a separate owner decision. This command was not executed.

```text
python -m app.research.airportvisionnet.v1.train --authorize-training --execute --profile base --stage A --manifest data/external/unified/airport-unified-v1.0.0/manifest.json --resolution 640 --batch-size 1 --accumulation 8 --epochs 16 --max-updates 10000 --learning-rate 1e-4 --weight-decay 0.05 --warmup-steps 500 --seed 4101 --device cuda --amp bf16 --workers 0 --validate-every 1000 --checkpoint-every 1000 --output-dir runs/airportvisionnet-v1/campaign-a-base
```

A preflight without `--execute` remains the check to run first. A passing preflight still leaves `training_authorized` false until the owner adds authorization and `--execute` together.

## Evaluation protocol, frozen before training

Detection, on the validation split, using `evaluation_decode_config` so the operational threshold of 0.05 is not applied before ranking:

- AP50
- AP50–95
- The precision-recall curve
- False positives per image
- Per-class AP
- Per-source AP
- Small, medium, and large boxes, with the existing area bins below `32²`, below `96²`, and the rest
- The gap between the training objective and the validation scores

The operational threshold stays a deployment setting. It is not the ranking cutoff for AP.

Segmentation mean IoU and the temporal association metrics stay off for this campaign. Stage A has no mask target and no ordered temporal pairs. They turn on only for a later stage that actually has that supervision.

Medium and the production YOLO path remain the comparison baselines when their predictions are scored with this same protocol. Older numbers that used a different score floor, a different class set, or a memorization subset are not interchangeable with these figures.

The test split, including `ground:02`, is not opened for selection.

## Remaining blockers

- The owner has not authorized training, and this package does not pass that authorization.
- Stages B, C, E, and F do not have the masks or the ordered frames their full objectives need. Stage D is possible later and is not this campaign.
- Near-duplicate screening still needs `average_hash` or `photometric_group`. Those fields are empty.
- Optimizer memory, batch sizes above 1, and resolutions above 640 are estimates or untested.
- Early stopping is a written rule. The loop will run to the update cap unless the owner stops it.
- There is still no v1 AP, mIoU, or production approval. Synthetic memory is not accuracy.
