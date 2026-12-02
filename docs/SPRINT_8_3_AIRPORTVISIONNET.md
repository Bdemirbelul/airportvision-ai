# Sprint 8.3 — AirportVisionNet and dataset rehabilitation

Production remains YOLO11m, ByteTrack, AirportVision-Seg v2, and Scene Intelligence 1.1. AirportVisionNet was not given those weights. No full training run was started. The 16-image loss curve is a memorization check.

## Dataset reconciliation

`airport-unified-v1.0.0` contains 9,764 image files and 9,761 SHA-256 values. The detection split 6,825 / 1,439 / 1,444 sums to 9,708. The other 56 files are diploma-2 images with no verified detection box: 48 have no annotation, and 8 contain only quarantined person boxes. All 56 remain in a sequence split. They are not detection samples.

Ground Operations has 6,892 files and 4,054 source stems. 2,838 stems have two files and 1,216 have one. The pair stays in one sequence, and no stem crosses train, validation, and test. The filename does not say which copy is the photometric original. Evaluation uses the lexicographically first file of each stem. The other copy stays in the same split and is held out of the metric: 2,705 train, 523 validation, and 734 test copies.

Ground sequence assignment, without cutting a sequence:

| Sequence | Files | Split |
| --- | ---: | --- |
| ground:03 | 3,320 | train |
| ground:05 | 2,752 | train |
| ground:04 | 298 | train |
| ground:01 | 74 | validation |
| ground:02 | 448 | test |

Sequence `ground:02` is frozen with the rest of the test split. It is not a development sequence. Leave-one-sequence-out, if used for model selection, can rotate only `ground:03`, `ground:04`, and `ground:05`.

## Person and equipment

| Source | Boxes | Geometry | Training use |
| --- | ---: | --- | --- |
| Ground worker | 18,644 boxes on 6,348 images | median area 569 px² on 640×640; 13,731 below 32²; none at or above 96²; 673 images have an overlapping worker pair | verified as worker, not as person |
| diploma-2 person | 2,566 boxes on 1,076 images | 2,566 valid, 0 invalid; median area 3,337 px²; 112 images overlap | quarantined; coverage is not documented |
| AVSS person polygons | 2,926 pending | not re-audited | excluded; license unresolved |
| safety-vest | 12,296 boxes | sampled crops include the garment | separate class, not a person |
| ground support equipment | unmapped polygons 11,934 | sampled crops show a cart, a truck, and a catering truck | quarantined; no subclass and no parent logit |

Occlusion is not a field in these exports. The operator file is `docs/research/operator-review-airport-unified-v1.1.json`. No question is approved.

## Polygon supervision

`airport-unified-v1.1.0` does not replace v1.0.0 and does not copy the images. It records rasterization of the Ground Operations polygons.

| Quantity | Measured |
| --- | ---: |
| Images rasterized | 6,892 |
| Images with at least one supervised pixel | 6,892 |
| Painted polygons | 52,512 |
| Invalid polygons | 2 |
| Box-only annotations | 2,099 |
| Unmapped polygons, including ground-support-equipment | 11,934 |
| Supervised pixels | 278,273,047 |
| Ignored pixels | 2,544,690,153 |
| Pixels labeled background | 0 |

Supervised pixels by class: aircraft 271,458,444, worker 6,232,993, cone 424,243, tug 87,807, safety-vest 69,560. Overlapping different classes become ignore. Pixels outside a verified polygon stay ignore.

## Model

AirportVisionNet 0.1 is documented in `docs/research/airportvisionnet-v0.1.md`.

`L = m_det L_det + m_seg L_seg`, with focal classification, GIoU localization, binary objectness, and ignore-masked cross-entropy. Those formulas are established. The airport-specific part is the mask.

Measured on the RTX 5070 Ti: 414,138 parameters, 455,904,000 convolution multiply-adds at 320×320, and 69,201,920 peak allocated bytes during the micro run. End-to-end throughput was 3.75 images per second over 40 steps. That figure includes target assignment, not a kernel-only benchmark.

## Micro-training

Sixteen training images, one file per stem, from Ground Operations sequences already assigned to train. Forty AdamW steps, batch 4, 320×320.

| Step | Total | Classification | Localization | Objectness | Segmentation |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 7.075 | 0.951 | 0.992 | 3.771 | 1.360 |
| 40 | 2.593 | 0.489 | 0.891 | 1.205 | 0.008 |

Gradients stayed finite. The segmentation term fell on supervised pixels. The saved preview's argmax paints ignored apron pixels as aircraft, because those pixels have no target and the head has no background class. That picture is not a mask accuracy. Localization moved only from 0.992 to 0.891, so the boxes were not memorized. This is not a test score.

## Decisions

| Gate | Decision |
| --- | --- |
| AirportVisionNet architecture | GO |
| Detection training on verified classes, grouped split, test untouched | GO |
| Person training | NO-GO |
| Segmentation training on the five polygon classes with ignore | GO |
| Full multi-task training | NO-GO |
| Production deployment | NO-GO |

## Commands

```powershell
cd backend
.\.venv\Scripts\python -m app.research.unified.rehabilitate
.\.venv\Scripts\python -m app.research.airportvisionnet.micro
```

There is no full-training command. The checkpoint `airportvisionnet-0.1.0-micro.pt` stays under `backend/data/external/runs` and is not committed.
