# Sprint 8.1 — Scientific baseline and dataset foundation

Sprint 8.1 is an engineering and documentation sprint. It does not train AirportVisionNet, and it does not publish detection accuracy. The production runtime is still YOLO11m, ByteTrack, AirportVision-Seg v2, and Scene Intelligence 1.1.

## 1. Repository and runtime

The working tree at the start of the sprint was commit `1966fa5`, with no uncommitted changes. Health, runtime, and contract still share one resolved configuration. Automatic analysis is unchanged.

The audit is `docs/research/current-model-audit.md`.

## 2. Active model

Frozen baseline `yolo11m-960-v1`.

| Field | Value |
| --- | --- |
| File | `backend/data/models/yolo11m.pt` |
| SHA-256 | `d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95` |
| Parameters | 20,114,688 |
| Input | 960 px |
| Confidence / NMS IoU / max detections | 0.20 / 0.50 / 300 |
| Device | NVIDIA GeForce RTX 5070 Ti Laptop GPU, CUDA, FP16 |
| Mean latency | 0.0953 s on a 1440×1080 zeros image, ten repeats after one warmup |
| Throughput | 10.49 frames/s for that single-image predict |
| Peak GPU allocation | 147,441,152 bytes |

This latency is not the full video pipeline. The record is `docs/research/baselines/yolo11m-960.json`. The live hash matches it. YOLO11m is pretrained. It is not custom-trained and it is not AirportVisionNet.

AirportVision-Seg v2 remains a second network. SHA-256 `10e8a40a08e6f5eab4d852b5b7be4c35cdaeeaf105ea85adc3b272cc75f62384`. It is custom-trained on AeroScapes. Its classes are not airport surfaces.

## 3. Dataset inventory

Details are in `docs/research/dataset-inventory.md` and `docs/research/airport-ontology.md`.

| Set | Images | Approved labels | Training |
| --- | ---: | ---: | --- |
| airport-recall-eval | 24 | 0 | not applicable |
| aircraft-v1 | 21 | 0 | unset, split unassigned |
| AeroScapes | 3,269 JPEG and 3,269 masks | semantic masks, not detection boxes | allowed for AeroScapes |
| AVSS export | 2,596 paired frames | unresolved names | blocked, training use unresolved |

No archive was downloaded. Ambiguous source classes were not merged. Background is not a detection class.

## 4. Verified frames

`airport-recall-eval`: 0 approved, 24 remaining, all 24 still `detector-prelabel`. Eighteen are the validation group and six are held out. `aircraft-v1`: 20 unlabeled, 1 negative, 0 approved.

Dataset Studio can draw and edit boxes, remove a box that is not an aircraft, drop duplicate boxes when the operator asks, mark occlusion and difficult, save a verified empty frame, and approve a saved human label. A prediction cannot be approved. Saving clears approval. COCO export writes only approved human labels and refuses a dataset with none.

## 5. Baseline metrics

Not measurable. Precision, recall, F1, AP50, AP75, and mAP50–95 are withheld. The evaluation endpoint returns `metrics: null`.

The metric implementation is tested on synthetic boxes: IoU, confidence-ranked one-to-one matching, precision, recall, F1, AP, empty images, an absent class, invalid boxes, and difficult boxes. Definitions are in `backend/app/research/detection/metrics.py`.

## 6. Failure analysis

No comparison images were generated. Every requested failure category is `unavailable`, because there is no approved ground truth to compare with a prediction. Sampling notes on four recall frames are not scores.

## 7. AirportVisionNet

Proposed only, in `docs/research/airportvisionnet-architecture.md`. The network would keep a YOLO11m backbone, add multi-scale fusion, a detection head, and a segmentation head, with an optional explicit temporal state. Sobel, Laplacian, texture, optical flow, RANSAC, homography, and Theil–Sen are written up with their formulas. Theil–Sen, RANSAC, and homography stay outside the network. None of these contributions is implemented or trained.

Experiment configs A–F are in `docs/research/experiments/matrix.json` with `"trainingRun": false`. B is the fine-tune. C is compared with B so the architecture is not credited for the fine-tune.

## 8. Tests and files

Backend: 234 passed, 0 failed, 0 skipped. The Sprint 8.0 count was 220. Frontend: 41 passed in 12 files. The Sprint 8.0 count was 39.

The Evaluations page shows the frozen baseline, the 24 remaining frames, unavailable metrics, and the training blocker. Dataset Studio shows the new annotation controls. The production detector was not switched.

## 9. Blockers

- 24 recall frames still need a person to correct and approve them.
- `aircraft-v1` has no assigned split and no approved boxes.
- AVSS training use is unresolved and training is blocked.
- AirportVisionNet has no weights.
- Detection AP on airport video does not exist yet.

## 10. Sprint 8.2 readiness

Sprint 8.2 can score the frozen baseline when at least the approved validation frames exist, and it must still leave the held-out frames out of any configuration choice. It can start Experiment B only with approved labels and a split that keeps each camera, video, and image hash in one side. Experiment C waits on a finished B, so the comparison is architecture against fine-tuning. Production stays on `yolo11m.pt` until a later experiment has a real checkpoint and a held-out score. This sprint does not start 8.2.
