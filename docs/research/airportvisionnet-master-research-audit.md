# AirportVisionNet master research audit

Audit date: 2026-12-14. Branch `research/v1.0-architecture`. Results commit reviewed: `11f5c6a`. This audit did not train, did not change the network, and did not open the test split.

Companion documents:

- `docs/research/airportvisionnet-complete-experiment-register.csv`
- `docs/research/airportvisionnet-v1.0-vs-v1.1-architecture-diff.md`
- `docs/research/airportvisionnet-root-cause-matrix.md`
- `docs/research/airportvisionnet-current-checkpoint-inventory.md`
- `docs/research/airportvisionnet-next-research-strategy.md`
- `docs/research/airportvisionnet-ranking-diagnostic.json`

## 1. Executive summary

AirportVisionNet is a custom 18-class detector for airport ground imagery. The production service still runs YOLO. The custom line has a real training system, a real dataset contract, and a sequence of models whose validation average precision has stayed below a useful detector.

The strongest custom checkpoint under the current protocol is Campaign B1 `update-2000.pt`, a 14,358,116-parameter stride-frame Base model. Source-space ranked AP50 at 640 is **0.045923793407148646**. Aircraft AP50 is **0.3321192345220738**. This audit rehashed that file: SHA-256 `ca768ade6929881e36e019c2d901809f107831b63cace0f5847b49fdacbfc32a`, 172,687,781 bytes.

v1.1 Large, 23,450,432 parameters, trained from scratch for 8,000 updates, finishes at source-space AP50 **0.019735836292842947**. The best checkpoint is the final checkpoint, `v11-large-reference/update-8000.pt`, SHA-256 `2e5f50e6a391186cde1e9aecc49b63d5d0429fd8eb9e1cc01d25fbfb344f9ab8`. The engineering run succeeded. The research gates failed.

The AP gap is a score gap. On the saved 640 predictions, aircraft post-NMS recall is 0.761847 for Large and 0.807631 for B1, while aircraft average precision is 0.142268 versus 0.332119. The median score of an aircraft box that misses IoU 0.50 is 0.478707 for Large and 0.111761 for B1. False positives per image at score 0.50 are 479.302 versus 16.080.

That pattern matches the loss that was optimized. v1.1 averages quality-focal loss over every background cell. B1 keeps a small set of hard negatives per class and started from Campaign A’s update-8000 weights at a tenfold lower learning rate. Those are different experiments. The architecture-only reading is not supported. The capacity reading is contradicted by the Base control.

The next authorized step, when the owner wants one, is a single 2,000-update v1.1 Base run that restores hard-negative-per-class supervision. It is specified in the strategy note. It was not started here.

## 2. What the project set out to build

The repository is an airport vision product: detection, review tools, and a path toward scene understanding. The research proposal, recorded with the YOLO11m baseline (`f937de6`, 2026-12-02), was a custom detector that does not load YOLO weights (`227774f`). The v1 architecture document states the package does not replace production and does not load v0.5 weights.

The detection contract that survived into v1 is an 18-class head, strides 4/8/16/32, distribution focal distances, a class logit used as the score, and ranked average precision without a confidence floor. The live analysis job does not call that detector. It runs YOLO11m, ByteTrack, AirportVision-Seg v2, and Scene Intelligence (`README.md`). The research copies of flow, tracking, and the scene graph were not trained on airport labels.

## 3. History

Dates are the git commit dates on this clone unless a report states a wall-clock time. Outcomes are copied from the cited reports. Missing numbers stay missing.

| Date | Commit | What was built | Parameters | Intended gain | Measured outcome | Failure | Next decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-02 | `f937de6` | YOLO11m baseline and the custom-detector proposal | YOLO11m | A learnable aircraft baseline | Aircraft AP50 0.824 at 640, confidence 0.05, on the same aircraft boxes used later for Experiment A (`detection-failure-analysis.md`) | Custom model did not exist yet | Build a detector that does not load those weights |
| 2026-12-02 | `53357cc` / Experiment A | First custom training on the unified split | Unavailable | Multiclass detection | Val AP50 0.00716, aircraft 0.129, other classes 0 | Decode flood and class collapse | Diagnosis, not a production swap |
| 2026-12-02 | v0.3.6 / v0.3.8 docs | Nano, then Medium, on 1,024 images | 822,407 then 5,301,735 | Capacity and a meaningful val bar | Nano AP50 0.011822. Medium 0.028928. Training AP50 0.434 | Val thresholds missed. Clip 10 was worse (0.012965) | No 6,825-image pilot |
| 2026-12-02 | `76abe07` | Spatial redesign ablations | Medium control plus variants | Better localization | 16-image Medium AP50 0.730. Variants 0.297 and 0.493 | NO-GO on the predeclared gates | No 1,024-image spatial run |
| 2026-12-10 | `0668d5f` and the v0.5 branch | Dense spatial detector, then confidence recovery | 4,709,724 | Aircraft detection without a query decoder | 128-image training, aircraft-only val AP50 0.112. Best confidence variant official AP50 0.153. Medium control on that protocol 0.164 | False positives, seed instability, small AP about 0 | v1 redesign. v0.5 weights not loaded |
| 2026-12-10–11 | `3bda2d4` through `fa424ca` | v1.0 stride detector, training engine, dataset preflight | Base 14,358,116; Large 23,449,904; XL 40,880,624 | A trainable multiclass detector | Engineering gates passed. No campaign yet | — | Campaign A |
| 2026-12-12 | `2461d2a` | Campaign A | 14,358,116 | 10,000 updates from scratch at 1e-4 | Canvas-space AP50 0.038944 at update 8,000 | Cone and most equipment near zero. Ranked FP/image about 4,000 | Campaign B, new objective, warm start |
| 2026-12-12 | `e90246e` | Campaign B1, 16:15–19:43 local | 14,358,116 | Hard negatives, class weights, LR 1e-5 | Canvas-space AP50 0.045821. FP/image at 0.50 is 16.05 | Aircraft AP slightly down versus A. Cone still ~0.00024 | Keep as baseline. B3 for 960 |
| 2026-12-12–13 | `dfba1df` | Campaign B3 | 14,358,116 | 960 canvas plus zoom, from B1 | AP50 0.025517. Init-at-960 was 0.013342 | Resolution drop not recovered | v1.1 reference frame, no B4 |
| 2026-12-13 | `078b955`–`5d568df` | v1.1 design and preflight | Large 23,450,432 | Resolution-stable distances | No training in those commits | — | Phase 6 authorized |
| 2026-12-13 | `d442cac` | Source-space B1 lock, before training | 14,358,116 | A comparable baseline | AP50 0.045924 at 640, 0.013278 at 960 | — | Train Base, then Large |
| 2026-12-14 | `11f5c6a` | v1.1 Base then Large | 14,358,644 and 23,450,432 | Beat the locked gates | Large AP50 0.019736 | Gates fail | This audit |

Query-based Nano and Medium, the spatial redesign, and v0.5 confidence recovery are documented on `research/v0.5.1-confidence` and in the v0.3/v0.4 reports that remain on this branch. Their metrics are not v1 source-space metrics.

## 4. Architecture as it exists

```mermaid
flowchart LR
  image[RGB canvas]
  stem[Stem stride 2]
  p2[Stage P2 stride 4]
  p3[Stage P3 stride 8]
  p4[Stage P4 stride 16]
  p5[Stage P5 stride 32]
  neck[Fusion neck]
  cls[Class logits]
  dist[Distance distribution]
  off[Half-cell offset]
  image --> stem --> p2 --> p3 --> p4 --> p5
  p2 --> neck
  p3 --> neck
  p4 --> neck
  p5 --> neck
  neck --> cls
  neck --> dist
  neck --> off
```

v1.1 adds a zero-initialized bias on the distance logits, one vector per level. The rest of the drawing is shared with B1. Width and fusion depth are the profile. The component diff is the companion architecture note.

## 5. Experiment register

The CSV is the register. Protocols are in the `protocol` column. Canvas-space Campaign A/B1 numbers, aircraft-only v0.5 numbers, 16-image memorization numbers, and source-space v1.1 numbers are different measurements.

Optimizer updates, counted once per training process:

| Run | Updates |
| --- | ---: |
| Nano v0.3.5 | 7,680 |
| Nano v0.3.6 | 7,680 (selected checkpoint is step 5,120) |
| Medium v0.3.8, clip 1 | 7,680 |
| Medium v0.3.8, clip 10 | 7,680 |
| v0.4 spatial ablations | 8,000 (five variants × 1,600; the failed fp16 attempts are not included) |
| v0.5 16-image | 800 |
| v0.5 spatial 128-image | 960 |
| v0.5 Medium 128-image | 960 |
| v0.5.1 B, D×2, C | 3,840 |
| Campaign A, including the resume from update 1,000 | 10,000 |
| Campaign B1 | 2,000 |
| Campaign B3 | 2,000 |
| v1.1 Base | 2,000 |
| v1.1 Large | 8,000 |
| **Sum of these stated runs** | **69,280** |

Experiment A states epochs and does not state an optimizer-update count. The four-image and sixteen-image memorization series state their own step counts in the v0.2 and v0.3 reports and are not in this subtotal. Checkpoint rows inside Base and Large are not added again. The abandoned first minute of B1 wrote no recovery checkpoint and is not counted. v0.5 figures are from `research/v0.5.1-confidence`, which is not the file set on this branch.

Documented training time, same rule:

| Run | Time |
| --- | --- |
| Campaign A training clock at update 10,000 | 38,999 s, including updates 1 through 1,000. The 9.0 hour resume is that same interval after update 1,000, whose clock was 7,025 s |
| B1 | 12,515 s |
| B3 | 11,175 s |
| v1.1 Base | 12,963 s |
| v1.1 Large | 33,077 s |

Those five clocks sum to 108,729 seconds, 30.20 hours. Nano v0.3.5, Nano v0.3.6, and Medium clip 1 add 9,751 s, 9,509.92 s, and 8,988 s. They are not included in the 30.20 hours.

## 6. v1.1 results, checked against the artifacts

Primary metric: source-space ranked AP50 at 640, 1,439 eligible images, no confidence floor.

| Checkpoint | AP50 | AP50–95 | Aircraft | Cone | Worker | Vest | Small | FP/image at 0.50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 source-space | 0.045924 | 0.015585 | 0.332119 | 0.000240 | 0.099901 | 0.138900 | 0.044151 | 16.080 |
| Base 1000 | 0.005795 | 0.001547 | 0.056811 | 0.000004 | 0.010424 | 0.013847 | 0.006936 | 554.958 |
| Base 2000 | 0.007547 | 0.002073 | 0.041986 | 0.000291 | 0.051329 | 0.011016 | 0.034678 | 511.224 |
| Large 1000 | 0.008689 | 0.002055 | 0.020333 | 0.001315 | 0.022769 | 0.065181 | 0.027282 | 589.197 |
| Large 2000 | 0.009844 | 0.002762 | 0.048290 | 0.000347 | 0.018730 | 0.062552 | 0.049289 | 446.028 |
| Large 3000 | 0.012307 | 0.003336 | 0.061091 | 0.005434 | 0.020212 | 0.079288 | 0.011351 | 527.945 |
| Large 4000 | 0.010318 | 0.002705 | 0.063419 | 0.003719 | 0.010149 | 0.069389 | 0.012538 | 694.947 |
| Large 5000 | 0.015838 | 0.005037 | 0.086469 | 0.001252 | 0.038019 | 0.077297 | 0.009518 | 554.094 |
| Large 6000 | 0.019486 | 0.006277 | 0.122030 | 0.004548 | 0.061282 | 0.064471 | 0.012785 | 556.997 |
| Large 7000 | 0.017434 | 0.004587 | 0.160381 | 0.002374 | 0.018250 | 0.051708 | 0.011873 | 506.703 |
| Large 8000 | 0.019736 | 0.005514 | 0.142268 | 0.002435 | 0.015474 | 0.051530 | 0.013659 | 479.302 |

Full floats are in `airportvisionnet-v1.1-phase6-metrics-summary.json`. The three rehashed checkpoints match that file. Historical canvas-space B1 AP50 is 0.045821 and is not this column. Campaign A best canvas-space AP50 is 0.038944. Campaign B3 best is 0.025517.

Large 960 AP50 at update 8,000 is 0.018376. The 960 peak is update 6,000 at 0.021064. B1 source-space 960 is 0.013278. The 960 edge is real and was not a selection metric. It does not reverse the 640 gates.

Large exposure at update 8,000: 63,937 eligible images, 64,028 images seen, 91 unsupervised skips. Base at update 2,000: 15,986 eligible, 16,008 seen, 22 unsupervised. Non-finite windows: 0. Learning rate at Large update 8,000: 1.0000003947841705e-05. At the matched update 2,000 both arms logged 9.141684104366056e-05.

Closing-window loss at Large update 8,000: total 0.684227, classification 0.005848, DFL 0.724410, GIoU 0.157273. Mean positive IoU and saturated side counts are null in `metrics.jsonl` because `multitask_loss` copies classification, localization, and distribution, and drops `positive_iou_sum` and `saturated_sides` (`objectives.py` lines 111–120, `losses.py` lines 218–231).

GPU memory after the step, not the forward peak: Base about 178–185 MB allocated, Large about 294–301 MB allocated. Reserved memory in the log is about 4.5 GB for Base and 6.6 GB for Large. No out-of-memory failure.

## 7. Which comparisons are valid

| Comparison | Valid? | Why |
| --- | --- | --- |
| Large update 2,000 vs Base update 2,000 | Yes | Same recipe, seed, exposure, learning-rate trajectory, and protocol. Width differs |
| Large update 8,000 vs Large update 2,000 | Yes | Same run, more updates and a lower learning rate |
| Either v1.1 arm vs source-space B1 | A result, not an architecture verdict | B1 is a warm start from 10,000 prior updates, LR 1e-5, hard-negative loss, class weights, one resolution |
| Source-space B1 vs canvas-space B1 | Protocol check | Difference is +0.000103 AP50 |
| v0.5 aircraft-only vs v1 multiclass | No | Different label set, score threshold, and training subset |
| Medium 0.028928 vs B1 0.045924 | No | Different architecture, 1,024-image protocol, different scorer |
| YOLO11m aircraft 0.824 vs B1 aircraft 0.332 | Not a replacement study | YOLO number is aircraft-only at confidence 0.05 (`detection-failure-analysis.md`). A matched 18-class YOLO run was not done in this audit |

The evidence supports three conclusions. v1.1 Large is a weaker 18-class detector than B1 on the locked protocol. The gap is not explained by capacity or by the scorer. The gap is not identified with the reference-frame distance, because that distance was never trained under B1’s objective and initialization.

## 8. Ranking failure

Diagnostic: `airportvisionnet-ranking-diagnostic.json`, computed from `predictions-0.pt`, `predictions-8000.pt`, and `predictions-2000.pt` with no forward pass. A positive label in the AUROC, AUPRC, Brier, and ECE columns is “best same-class IoU ≥ 0.50” before greedy suppression. That is not the soft IoU the loss trained against, and it is not a probability calibration of a quality head. The `all` bucket is class-agnostic because every box was pooled. Per-class rows are the ones to read. Greedy ranks are separate and are same-class.

Aircraft, 640, decoded boxes:

| | B1 | Large 8000 | Base 2000 |
| --- | ---: | ---: | ---: |
| Score median, all aircraft boxes | 0.112779 | 0.481731 | 0.490999 |
| Score median, best IoU ≥ 0.50 | 0.372957 | 0.782426 | 0.588452 |
| Score median, best IoU < 0.50 | 0.111761 | 0.478707 | 0.489413 |
| Pearson score vs best IoU | 0.290276 | 0.173683 | −0.001096 |
| AUROC | 0.847147 | 0.865686 | 0.743965 |
| AUPRC | 0.289524 | 0.149166 | 0.054468 |
| ECE, 10 bins, hard match | 0.125487 | 0.437642 | 0.432934 |
| Brier, hard match | 0.032194 | 0.243297 | 0.227729 |
| Objects with a same-class hit | 2,008 / 2,490 | 1,893 / 2,490 | 1,702 / 2,490 |
| Fraction whose first hit is rank 1 | 0.352610 | 0.124498 | 0.143373 |
| Median rank of the first hit | 2 | 3 | 11 |

Brier and ECE fall when scores sit near zero and almost every box is a negative. B1’s lower Brier is mostly that compression. Large’s aircraft mean score is 0.452 while 3,332 of 226,054 aircraft boxes have IoU ≥ 0.50. The scores claim matches the model does not have. AUROC staying high means the true boxes are still ranked somewhat above the false ones. AUPRC falling means the top of the list is full of false boxes. That is the average-precision failure.

Cone, same definition: B1 true-positive score maximum 0.156730, so no true cone reaches 0.50. Large true-positive maximum 0.479059, still below 0.50, while some false cones reach 0.723080. Neither model puts a correct cone at rank 1. Large finds a same-class box for 109 of 289 cones versus 74 of 289, and the median first-hit rank is worse (97 versus 59.5). Cone pre-topk recall from the canvas-frame audit is 0.577855 versus 0.667820. Cones fail twice: fewer candidates, and the candidates that exist are not the high-score boxes.

Worker and vest show the same score shift. Their post-NMS recall is in the same band as B1 (worker 0.445557 versus 0.483104, vest 0.467140 versus 0.492007) and their AP50 is several times lower.

Hypothesis order: score shift and negative-term dilution, then scratch IoU targets and the higher learning rate, then the assignment bonus for cones, then capacity and the scorer as rejected causes. The matrix has the evidence for each.

## 9. Loss

Notation follows `losses.py`. σ is the sigmoid. γ = 2. A positive cell of class c has target t equal to the detached IoU of the decoded box. A verified background cell has t = 0. Unsupervised classes, ignore regions, and object interiors used as background contribute nothing.

Quality focal loss on one logit:

`QFL(z, t) = |t − σ(z)|^γ · BCEWithLogits(z, t)`

Classification, with Z+ the number of supervised positive class-cells and Z− the number of supervised negative class-cells:

`L_cls = (Σ QFL_pos) / Z+ + (Σ QFL_neg) / Z−`

If positive weights w_c are set, the positive denominator is Σ w_c instead of Z+. Equal weights cancel. A single-class image cancels its weight. v1.1 set the weights to none.

Hard-negative strategies replace Z− with a top-k of the negative QFL values, k = ratio × positives, ratio 3, either pooled or per class. v1.1 did not use them. B1 used the per-class form.

GIoU and DFL are summed on positive cells and divided by max(Z+, 1). DFL is further divided by 4, one per side. The offset L1 is divided by max(Z+, 1) and by 2. Targets outside `[0, reg_max]` raise. They are not clamped.

`L = 1·L_cls + 2·L_GIoU + 0.5·L_DFL + 1·L_offset`

No positives and no negatives: a connected zero so the graph still reaches the heads. No positives and some negatives: L_cls is the negative mean only.

Expected scale: an easy negative has σ(z) ≈ 0 and t = 0, so QFL ≈ 0. Millions of those terms dominate Z− under `quality_focal`. A few high-score negatives barely move the mean, which is why a classification loss of 0.0058 can sit next to 479 false positives per image at score 0.50. Early in scratch training, t on positives is a small IoU, so the positive term also pushes probabilities down. B1 inherited boxes that already overlapped aircraft, so t was informative, and Z− was a few thousand hard cells rather than every cell.

There is no extra auxiliary detection loss in the v1.1 runs. The multi-task temporal and segmentation terms were off. `hard_negative_ratio` remained 3 and was unused.

## 10. Assignment and regression

`assign_image` samples a budget of 64 cells around each supervised object, keeps centers inside the box and inside a scale-aware radius, and refuses sides the 32-bin distribution cannot represent. The reference frame divides the object size by `canvas / 640` before picking a preferred stride, and adds 1.0 to that level’s score. The stride frame adds 0.01. At 640 the size rule matches. The bonus does not.

This audit cannot report positive IoU, saturation, or per-level assignment counts for v1.1. The loss computed them and the logger never received them. Campaign B1 did log assignment totals: across 2,000 windows, aircraft 240,743 positive cells, worker 272,868, vest 178,906, cone 52,840, and the rare equipment classes in the hundreds or low thousands (`airportvisionnet-v1.0-campaign-b1-results.md`). Those counts are B1’s, under a different objective. They are not reconstructed for v1.1.

Future logs, not implemented here, should record per update: positives per class and per stride, mean positive IoU per class, saturated sides, the fraction of objects with no cell, and the separate positive and negative classification means. The last pair is the one that distinguishes hypothesis 2.

## 11. Dataset

Manifest `airport-unified-v1.0.0`. Fingerprint `1a6a1ee4c7a3df6f7f0316dbaf13c149a75ad35b1de2739288618f1ab1784727`. Ontology code stamp `airportvision-ontology-0.5.0`. Counts below are from `dataset-distribution-audit.json` and `airportvisionnet-v1.0-dataset-readiness.md`. This audit did not recount pixels.

| Split | Files in the distribution audit | Detection-eligible |
| --- | ---: | ---: |
| Train | 6,835 | 6,825 |
| Val | 1,465 | 1,439 |
| Test | 1,464 | 1,444 |

Sources, files: ground train/val/test 6,370 / 74 / 448; diploma-2 126 / 856 / 888; turnaround 339 / 535 / 128. Training is a ground dataset. Validation is a diploma and turnaround dataset. Sequence `ground:02` is frozen out of the loaders.

Training boxes are dominated by aircraft (16,938), worker (15,432), vest (10,207), and cone (3,394). Ramp-loader has 4 training boxes, stairway 13, baggage-truck 14. Ground does not supervise diploma equipment. Diploma does not supervise worker, vest, or cone. A missing supervision bit is neither a positive nor a negative.

The 18 flagged validation images are exact 8×8 average-hash twins of training images (`airportvisionnet-v1.0-dataset-integrity.md`: 53 distance-0 pairs, 12 train images and 18 val images). They were kept in the split. Sensitivity AP drops them. Large update 8,000 sensitivity AP50 is 0.018552 against primary 0.019736, so the headline is not those 18 images. Near-duplicates that are not exact 8×8 matches were not removed. The integrity screen opened every train and val file and opened no test file.

The 18-class head is wider than the supervision. Aircraft, worker, vest, and cone are the classes with enough ground boxes to study. The equipment classes are a different dataset that happens to share a label list. Reporting one macro AP50 mixes those problems.

## 12. Training system

The v1 trainer loads manifests, applies the class-supervision mask, accumulates 8 micro-batches, uses AdamW with matrix decay, a warmup-cosine schedule, gradient clipping, BF16 autocast, and FP32 master weights. Recovery checkpoints store weights, optimizer, scheduler, RNG, sampler cursor, update index, and the distance-frame config. Resume refuses a mismatched schedule. Validation is FP32, writes a prediction cache, and selects on 640 AP50. The 960 file is a side report.

That machinery ran Base and Large to their budgets with finite gradients. Reliability is established. Learning is not. The missing series are mean positive IoU, saturation, per-level assignment, and a score histogram at validation time. Post-step GPU allocation is not the forward peak.

## 13. Product readiness

| Component | Status | What it actually uses |
| --- | --- | --- |
| Production detection | Production approved as the serving detector | Ultralytics YOLO11m at 960 in `build_yolo_detector` (`analysis_jobs.py`). `customTrained` is false. Airport AP is not published (`README.md`) |
| Production tracking | Production approved | Ultralytics ByteTrack in `services/tracker.py`. Association geometry, not a trained network |
| Production segmentation | Production approved on AeroScapes, not on airport surfaces | AirportVision-Seg v2, `airportvision-seg-aeroscapes-v2.pt`. Test mIoU 0.3937 on 648 AeroScapes frames. `benchmarkClaimed` is false (`README.md`) |
| Production activity | Runs on analysis jobs. Accuracy is not established | `scene-intelligence-1.1`, Theil–Sen trajectories and operator zones. The MiG-29K landing recall in the README is 0.0 |
| Custom RGB detector | Empirically validated, research gates failed | B1 or v1.1 weights. `promote_to_production` raises. `detector_trained` stays false in `schemas/research_v1.py` |
| Research 5-class segmentation head | Synthetically verified | `v1/segmentation.py`. The unified manifest has no segmentation supervision |
| Optical flow, differencing, background | Synthetically verified research modules | Classical code under `v1/motion` and `v1/imaging` |
| Camera compensation | Implemented in production activity | `estimate_video_motion`. Separate from the research Lucas–Kanade module |
| Temporal fusion and evidence adapters | Synthetically verified, untrained | `v1/temporal.py`, `v1/adapters.py` |
| Research Kalman tracker and scene package | Synthetically verified | `v1/tracking`, `v1/scene`. Not the production job |
| Review and dataset tools | Implemented | Operator labels. YOLO suggestions stay unverified until saved |
| Backend and frontend | Production approved for the YOLO job | The research card accepts a synthetic fixture only |
| Custom detector replacing YOLO | Not available | The accuracy gap and `promote_to_production` are both closed against a swap |

## 14. Baseline table

| Model | Protocol | AP50 | Aircraft | Small | Parameters | Train cost | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| YOLO11m | Aircraft boxes, conf 0.05, 640 | 0.824 aircraft | 0.824 | Unavailable | YOLO11m | Not this project’s trainer | Not an 18-class ranked AP |
| Medium v0.3.8 | 1,024-image multiclass | 0.028928 | 0.300906 | 0.001849 | 5,301,735 | 7,680 updates, 8,988 s | Different scorer |
| Spatial v0.5 | Aircraft-only, score 0.05 | 0.112 | 0.112 | ~0 | 4,709,724 | 960 steps | 13.5 FP/image |
| B1 source-space | 18-class ranked, 640 | 0.045924 | 0.332119 | 0.044151 | 14,358,116 | Warm start, 2,000 updates, plus Campaign A | Strongest fair custom result |
| v1.1 Base 2000 | Same as B1 source-space | 0.007547 | 0.041986 | 0.034678 | 14,358,644 | 12,963 s | Capacity control |
| v1.1 Large 8000 | Same | 0.019736 | 0.142268 | 0.013659 | 23,450,432 | 33,077 s | Best v1.1 |
| Inference speed | — | — | — | — | — | — | A matched speed table was not measured in this audit |

## 15. Completion

These are status labels, not percentages.

| Area | Label | Criterion used |
| --- | --- | --- |
| Software engineering of the trainer | Research usable | Frozen runs finished, hashes match, resume and finite-loss contracts held |
| Custom architecture | Research usable | Implemented, parameterized, and trained. Not shown to beat its own previous recipe |
| Detection accuracy | Below the project’s own B1 bar | Source-space gates failed |
| Generalization | Weak | Train/val source shift, sensitivity AP close to primary AP, equipment AP near zero |
| Dataset | Usable for aircraft, worker, vest, and cone studies | Equipment classes and the source split are not a balanced 18-class problem |
| Production segmentation and tracking | Production approved for AeroScapes mIoU and for ByteTrack association | Not an airport-surface or airport-MOT result |
| Research imaging, temporal fusion, Kalman tracking, research scene graph | Implemented | Synthetic tests. Not the analysis job |
| Product readiness of the custom net | Not a replacement | YOLO remains the serving detector |

Replacing YOLO requires a custom model that wins a predeclared comparison on the same images, the same classes, and the same operating points, and a serving path that loads that checkpoint. Neither exists. B1 is the checkpoint to beat. v1.1 Large is not that checkpoint.

## 16. Limitations of this audit

- Pre-v1 optimizer counts are incomplete where the reports say “epochs” or “steps” without a number this text repeats.
- v1.1 hashes other than B1, Base 2000, and Large 8000 were not recomputed.
- The ranking diagnostic uses best IoU before greedy suppression. Official AP uses matching and suppression. The two agree on the direction of the failure and are not the same number.
- Positive IoU during v1.1 training is unknown.
- No new predictions were generated. Cone and aircraft conclusions use the caches from Phase 6.

## 17. Verdict

Engineering: the v1 trainer can execute a frozen recipe, recover, and score without touching B1.

Research: v1.1 did not produce a better detector than B1. The measurements point at classification scores and at the decision to average the negative loss over all background cells, on a model that did not inherit B1’s weights. They do not point at adding capacity.

The owner’s next decision is whether to authorize the single Base objective run in `airportvisionnet-next-research-strategy.md`. This audit does not authorize it.
