# AirportVisionNet v0.3.0 — Sixteen-image learning

Gate 2 stays qualified. This run asked whether the same 822,407-parameter detector, trained from random weights on a frozen sixteen-image training subset, can assign and score a more varied airport scene. The architecture, loss, Gaussian sigma 0.01, and score threshold 0.05 were not changed. The four-image step-1000 checkpoints were not loaded.

No numeric Gate 3 floor exists for this detector. v0.2.2 through v0.2.10 left the sixteen-image gate unstarted, and v0.2.10 refused to invent one. Experiment B stage S3 is a different cell detector and was not applied. The official Gate 3 label is **UNDEFINED**. AP50, precision, and recall of 0.90 were used only as a provisional screen, written down before training, to decide whether seeds 4102 and 4103 would start.

Seed 4101 was trained for 4,000 updates. At the frozen endpoint the sixteen-image scores are AP50 0.777422, precision 0.928144, and recall 0.906433. Precision and recall clear the provisional reference. Macro AP50 does not. Seeds 4102 and 4103 were not trained.

## Dataset

The manifest is `backend/data/external/runs/sanity/v2/sixteen-image-learning/manifest.json`, rule `v0.3.0-sixteen-v1`, fingerprint `422e8d46190cdc0aae13b2ee72239e88e7465b85732a19c4b242f328b95ea454`. It was written before the first optimizer step. A later run refuses to train if the selector changes.

The sixteen images are train representatives only. Validation was not read. The development loader still refuses the test split. Frozen sequence `ground:02` is absent. Person is not a supervised class. Quarantine boxes are stored and are not training targets. No annotation was dropped to fit the query budget. Four boxes have a side under one source pixel; all four stayed in the loss.

The first four images are the existing Gate 2 set, in the original role order. The other twelve are the minimum SHA-256 train representative matching each fixed predicate: a dense `ground:03` frame, a dense `ground:04` frame, an extra cone frame, an extra worker frame, an extra tug frame, a sparse `ground:05` frame, a sparse `ground:03` frame, a large-aircraft `ground:04` frame, a diploma fuel-truck frame, a diploma support-truck frame, a turnaround frame with a boarding bridge and a loader, and a pushback frame from a different turnaround camera.

| Role | Cohort | Source | Objects | Narrow | Resolution | Pad |
|---|---|---|---:|---:|---|---|
| cone-anchor | original four | ground operations | 16 | 14 | 640×640 | 0, 0 |
| large-aircraft | original four | ground operations | 5 | 3 | 640×640 | 0, 0 |
| workers-and-vests | original four | ground operations | 13 | 12 | 640×640 | 0, 0 |
| tug | original four | ground operations | 17 | 7 | 640×640 | 0, 0 |
| dense-ground-03 | additional | ground operations | 21 | 14 | 640×640 | 0, 0 |
| dense-ground-04 | additional | ground operations | 12 | 5 | 640×640 | 0, 0 |
| extra-cones-05 | additional | ground operations | 13 | 7 | 640×640 | 0, 0 |
| extra-workers-03 | additional | ground operations | 8 | 1 | 640×640 | 0, 0 |
| extra-tug-05 | additional | ground operations | 27 | 19 | 640×640 | 0, 0 |
| sparse-ground-05 | additional | ground operations | 2 | 1 | 640×640 | 0, 0 |
| sparse-ground-03 | additional | ground operations | 1 | 0 | 640×640 | 0, 0 |
| large-aircraft-04 | additional | ground operations | 10 | 5 | 640×640 | 0, 0 |
| fuel-truck-diploma | additional | diploma-2 | 7 | 0 | 1280×720 | 0, 140 |
| support-truck-diploma | additional | diploma-2 | 3 | 0 | 1280×720 | 0, 140 |
| bridge-and-loader | additional | aircraft-turnaround | 14 | 0 | 1280×720 | 0, 140 |
| pushback-other-camera | additional | aircraft-turnaround | 2 | 0 | 1280×720 | 0, 140 |

171 supervised objects. Class counts: aircraft 72, worker 38, safety-vest 23, tug 17, cone 8, connected-boarding-bridge 3, connected-pushback-tug 2, and one each of tank-hose, fuel-truck, rolling-stairway, ground-power-unit, baggage-truck, jet-bridge, catering-truck, and cargo-loading-equipment. Source-pixel size bins, using area under 32² as small and area at least 96² as large: 107 small, 36 medium, 28 large. Narrow boxes, source width under 16 px: 88. Subpixel boxes: 4.

Camera groups are the sequence ids: five `ground:03`, four `ground:05`, three `ground:04`, and one still or video sequence for each of the four non-ground images. Each selected file is the representative of its duplicate group. Mate counts are stored on the manifest. Letterbox to 640 uses linear interpolation, keeps aspect ratio, and divides by 255. The twelve ground images and the original four are already 640×640, so their pad is zero. The four 1280×720 images receive 140 px of vertical pad.

Image hashes, annotation hashes, and quarantine hashes are in the manifest.

## Query capacity

The decoder has 64 queries. The densest selected image has 27 supervised objects. The densest eligible train representative in the same pool has 46. Both are inside the query budget, so every ground-truth box can receive a Hungarian assignment. Background queries at the selected maximum are 64 − 27 = 37. The decode cap is 100, which is above the query count, so the cap does not remove an assigned object. At every scored milestone the assignment covered all 171 objects.

Query capacity: **GO**.

## Budget

Gate 2 used batch 4 and 1,000 updates, and those four images were the whole batch, so each image was seen 1,000 times. This run keeps batch 4. Sixteen images then need four updates to complete one pass. An update-matched budget of 1,000 updates would give 250 exposures per image. An exposure-matched budget of 4,000 updates gives 1,000 exposures per image, which is the Gate 2 exposure. The declared budget is the exposure-matched one, and it is also the maximum written for this sprint.

The cycle is four fixed groups in SHA-256 order. There is no shuffle and no augmentation. One AdamW reset happens after update 300, with the historical generator re-seed, and the new moments are kept afterward. At the reset each image has been seen 75 times. There is no second reset. The scored checkpoint is step 4,000 for every seed that is trained. Earlier milestones are diagnostic.

Positive-object exposures at the endpoint: 171 × 1,000 = 171,000.

## Seed 4101

Initialization was `torch.manual_seed(4101)` and a new `AirportVisionNetV2`. AdamW used learning rate 1e-4, betas (0.9, 0.999), weight decay 1e-4, and gradient clip 1. The loss is the qualified matched objective with Gaussian sigma 0.01. A first process reached the step-1000 evaluation and stopped while writing attention maps, because the chunked forward had not kept the stride-8 feature map. The weights through step 800 were kept. The resumed process recomputed step 1000 and continued to step 4000. The scored file is `seed-4101-step-4000.pt`.

| Step | Exposures | AP50 | AP50–95 | Precision | Recall | TP | FP | FN | Narrow | Wide |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 300 | 75 | 0.243775 | 0.160764 | 0.109023 | 0.169591 | 29 | 237 | 142 | 0.0113636 | 0.385542 |
| 600 | 150 | 0.436992 | 0.287797 | 0.393939 | 0.456140 | 78 | 120 | 93 | 0.318182 | 0.734940 |
| 1000 | 250 | 0.639531 | 0.450094 | 0.754491 | 0.736842 | 126 | 41 | 45 | 0.647727 | 0.951807 |
| 1500 | 375 | 0.768335 | 0.626515 | 0.858824 | 0.853801 | 146 | 24 | 25 | 0.806818 | 0.987952 |
| 2000 | 500 | 0.787787 | 0.660011 | 0.881657 | 0.871345 | 149 | 20 | 22 | 0.829545 | 1.0 |
| 2500 | 625 | 0.791789 | 0.671380 | 0.915663 | 0.888889 | 152 | 14 | 19 | 0.875000 | 1.0 |
| 3000 | 750 | 0.772461 | 0.700494 | 0.916667 | 0.900585 | 154 | 14 | 17 | 0.920455 | 1.0 |
| 3500 | 875 | 0.771819 | 0.672932 | 0.910714 | 0.894737 | 153 | 15 | 18 | 0.909091 | 1.0 |
| 4000 | 1000 | 0.777422 | 0.697487 | 0.928144 | 0.906433 | 155 | 12 | 16 | 0.943182 | 1.0 |

Counts at step 4000 reconcile: 155 / 171 = 0.906433 and 155 / (155 + 12) = 0.928144. The assignment covered 171 / 171 objects at every milestone. Matched-query classification accuracy at step 4000 is 0.959064 (7 class mismatches). Mean attention NLL is 2.71086. Median center error is 0.367141 px. Median width and height ratios are 0.993552 and 0.990629. Mean foreground confidence on unmatched queries is 0.0168688. Blank-image box L1 is 0.14456, flip-center shift is 81.3946 px, and the spatial-mean center shift is 124.664 px, so the boxes still depend on the image. The last-step pre-clip gradient norm is 14.8118 and the parameter-update L2 is 0.0139648. The mean over the preceding 200 steps is 15.8305 and 0.013303.

Macro AP50 rose through step 2500 and then stayed between 0.772 and 0.792. The update-matched point, step 1000, is well below the endpoint on precision and recall. The extra 3,000 updates were required for those two, and they did not lift macro AP50 to 0.90.

### Original four, additional twelve, and all sixteen

| Split | Objects | AP50 | AP50–95 | Precision | Recall | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original four | 51 | 0.955248 | 0.805454 | 0.959184 | 0.921569 | 47 | 2 | 4 |
| Additional twelve | 120 | 0.774850 | 0.696515 | 0.915254 | 0.900000 | 108 | 10 | 12 |
| All sixteen | 171 | 0.777422 | 0.697487 | 0.928144 | 0.906433 | 155 | 12 | 16 |

The original four reproduce the Gate 2 seed-4101 detection counts: 47 true positives, 2 false positives, 4 false negatives, precision 0.959184, recall 0.921569. Gate 2 AP50 on that seed was 0.962376. This run’s four-image AP50 is 0.955248. Cone, tug, worker, and safety-vest AP50 on those four images are 1.0. Aircraft AP50 on those four is 0.776238.

On the twelve new images, precision and recall are both at least 0.90. Macro AP50 is 0.774850. Aircraft AP50 there is 0.940594, worker 0.942879, safety-vest 0.920792, cone 1.0, and tug 0.818482.

Per-class AP50 on all sixteen images at step 4000:

| Class | Ground truth | AP50 |
|---|---:|---:|
| aircraft | 72 | 0.890512 |
| tug | 17 | 0.858358 |
| worker | 38 | 0.961959 |
| safety-vest | 23 | 0.950495 |
| cone | 8 | 1.0 |
| connected-pushback-tug | 2 | 1.0 |
| catering-truck | 1 | 1.0 |
| fuel-truck | 1 | 1.0 |
| ground-power-unit | 1 | 1.0 |
| jet-bridge | 1 | 1.0 |
| rolling-stairway | 1 | 1.0 |
| tank-hose | 1 | 1.0 |
| connected-boarding-bridge | 3 | 0.0 |
| cargo-loading-equipment | 1 | 0.0 |
| baggage-truck | 1 | 0.0 |

Nine of the sixteen images have recall 1.0 at the endpoint. The seven that do not are the cone anchor (15/16), the large-aircraft anchor (4/5), the original tug image (15/17), the extra cone image (12/13), the extra tug image (24/27), the diploma fuel image (6/7), and the turnaround bridge image (7/14, with 5 false positives).

## What failed

The macro average treats a class with one box as equal to aircraft. Three classes are at AP50 0.0, and they account for the gap between the 0.777 macro and the 0.928 precision. Those failures are class confusions on boxes the matcher already placed:

| Image | Ground truth | Predicted class | IoU | Center px | Source size |
|---|---|---|---:|---:|---|
| bridge-and-loader | aircraft | catering-truck | 0.963729 | 0.811 | 523×408 |
| bridge-and-loader | cargo-loading-equipment | fuel-truck | 0.942259 | 0.815 | 82×56 |
| bridge-and-loader | connected-boarding-bridge | ground-power-unit | 0.943985 | 0.116 | 35×27 |
| bridge-and-loader | connected-boarding-bridge | worker | 0.876095 | 0.111 | 103×111 |
| bridge-and-loader | connected-boarding-bridge | worker | 0.904731 | 0.203 | 58×48 |
| fuel-truck-diploma | baggage-truck | worker | 0.963725 | 0.082 | 86×124 |
| extra-cones-05 | safety-vest | ground-power-unit | 0.933013 | 0.327 | 4.8×15.1 |

Replacing the matched class logits with the ground-truth class, and leaving the learned boxes in place, raises sixteen-image AP50 from 0.777422 to 0.978355. Bridge, cargo, and baggage-truck AP50 all become 1.0. Replacing the box with the ground-truth center and size, and leaving the learned class in place, only raises AP50 to 0.792039, and those three classes stay at 0.0. The rare-class misses are classified as a class the model saw more often. They are not unassigned, and they are not a broken box head.

Five other assigned boxes keep the right class and miss IoU 0.5. Four of them are the four subpixel annotations, all 0.5 px wide. The fifth is a 2×4.4 px worker at IoU 0.498575. This is the same subpixel residue Gate 2 left on the original aircraft boxes. Their centers are under one pixel. Their widths are several times the annotation. Giving the whole set the ground-truth center does not move macro AP50 at all (0.777422). Giving it the ground-truth size moves tug AP50 from 0.858358 to 0.937100 and macro AP50 to 0.784409.

Oracle results, kept separate from the learned detector:

| Edit | AP50 | Precision | Recall |
|---|---:|---:|---:|
| Learned detector | 0.777422 | 0.928144 | 0.906433 |
| Ground-truth center | 0.777422 | 0.928144 | 0.906433 |
| Ground-truth size | 0.784409 | 0.934524 | 0.918129 |
| Ground-truth geometry | 0.792039 | 0.958333 | 0.941520 |
| Ground-truth class | 0.978355 | 0.970060 | 0.947368 |
| Rank matched boxes first | 0.746865 | 0.928144 | 0.906433 |
| Drop duplicate matches | 0.774805 | 0.926829 | 0.888889 |
| Drop unmatched boxes | 0.779642 | 0.956790 | 0.906433 |

The cause is not query capacity: every object was assigned, and the maximum load was 27 of 64 queries. It is not a lack of exposure for the frequent classes: they plateaued after about 500 exposures, and another 500 did not lift macro AP50. It is not background suppression: 12 false positives remain, and unmatched queries sit at foreground confidence 0.017. It is not a seed effect, because only one seed was trained. The measured bottleneck is class identity on labels that occur one to three times, concentrated on the turnaround bridge image and one diploma baggage box, plus the four subpixel boxes that already miss IoU 0.5 under the correct class.

The smallest next intervention is a class-balance probe on this same frozen manifest and this same network. Up-weight classes with fewer than five boxes, or repeat the two images that hold the failing labels inside the same sixteen, and rescore seed 4101 at the same endpoint. Do not change the backbone, decoder, loss geometry, sigma, or threshold for that probe. Do not add a sixty-four-image run until that probe moves bridge, cargo, and baggage AP50 without pulling aircraft, worker, vest, or cone back down.

## Multi-seed

The screen required sixteen-image AP50, precision, and recall each at least 0.90 at step 4000. Seed 4101 missed AP50. Seeds 4102 and 4103 were not started, and their checkpoints were not given a different endpoint. Mean, standard deviation, and worst-seed figures are not available.

Multi-seed stability: **NOT RUN**.

## Hardware

Profiled on an NVIDIA GeForce RTX 5070 Ti Laptop GPU with a throwaway initialization, three warmup updates, then one synchronized forward, backward, and optimizer step on four 640 px images. Eval latency is twenty forwards of one image.

| Measurement | Value |
|---|---:|
| Parameters | 822,407 |
| Forward | 37.163 ms |
| Backward | 106.068 ms |
| Optimizer | 4.750 ms |
| Eval, one image | 26.127 ms |
| Throughput | 27.031 images/s |
| Profile peak allocated | 553,519,104 bytes |
| Profile peak reserved | 734,003,200 bytes |
| Training peak allocated | 573,537,280 bytes |
| Training peak reserved | 981,467,136 bytes |

The completed process recorded 2370.82 s from the step-800 resume through the oracle. The first process spent 601 s reaching the failed step-1000 overlay. These two timings are not a speed comparison with Gate 2.

## Next stage, not run

The verified unified manifest, counted by the development rules and without opening test images, is:

| Split | Count | Meaning |
|---|---:|---|
| Train | 6,825 | Detection supervision available, frozen sequences excluded |
| Validation | 1,439 | Same rule |
| Test | 1,444 | Detection supervision available, including 448 frozen `ground:02` files |

The development loader returns zero test images. The figure 1,444 includes files this research code must not read.

A 64-image run is not eligible yet. The sixteen-image plateau is a rare-class classification failure, and a larger subset would add more classes with the same one-example problem. A 256-image run is further away. Full training stays stopped.

When the class-balance probe clears the provisional screen on seed 4101, the next scale experiment is 64 train representatives, not 256 and not 6,825. Keep batch 4 until a new memory profile says otherwise. Exposure-matched training at 1,000 views per image would be 16,000 updates, because a pass over 64 images takes 16 batch-4 steps. Keep one reset at step 300 only if that probe still uses this recipe. Do not add augmentation until a larger run shows that the subset is being memorized rather than read. Do not early-stop on this sixteen-image set; it has no validation images. A later validation protocol can use the 1,439 development validation images and must leave the 1,444 test files unread until a final, predeclared test. A YOLO11m comparison, when it is run, uses the same images and the same 0.05 score, with no shared weights.

## Tests

`tests/test_sixteen.py` covers manifest identity, train-only selection, annotation counts after letterbox, query capacity, exposure arithmetic, the endpoint checkpoint rule, the single optimizer reset, exact checkpoint resume, multi-seed aggregation, the undefined Gate 3 label, the 822,407-parameter architecture, and the production detector’s three detection heads plus segmentation head.

The research backend suite, including those tests, finished with exit code 0: 118 tests. The existing warning in `tests/test_size_parameterization.py` remains. Frontend vitest finished with exit code 0: 12 files, 41 tests. Frontend source was not modified.

## Artifacts

Checkpoints, all schema `research-train-1`, under `backend/data/external/runs/sanity/v2/sixteen-image-learning/`:

- `manifest.json`
- `record.json`
- `seed-4101-step-300.pt` through `seed-4101-step-4000.pt` at 300, 600, 1000, 1500, 2000, 2500, 3000, 3500, and 4000
- `seed-4101-latest.pt` (step 4000)
- `seed-4101-trace.json`
- `overlays/seed-4101-step-1000-image*.jpg` and `overlays/seed-4101-step-4000-image*.jpg`

The step-300 file is the post-reset AdamW before update 301, so moment buffers are not allocated yet. Later files contain the moments. Gate 2 checkpoints were not overwritten.

Metrics and the curve also live at:

- `docs/research/airportvisionnet-v0.3.0-sixteen-image.json`
- `docs/research/airportvisionnet-v0.3.0-sixteen-image.svg`

Git commit recorded with the run: `76abe07a8237c307e18c754dea238d77bbb17bae`. The worktree was dirty.

Code added for this sprint: `backend/app/research/airportvisionnet/v2/sixteen.py` and `backend/tests/test_sixteen.py`.

- Gate 2 qualification preserved: GO
- Sixteen-image dataset: GO
- Query capacity: GO
- Sixteen-image training: NO-GO
- Multi-seed stability: NOT RUN
- Architecture scaling: INCONCLUSIVE
- Gate 3: UNDEFINED
- Intermediate-scale training eligibility: NO-GO
- Full dataset training: NOT RUN
- Generalization performance: NOT ESTABLISHED
- Production deployment: NO-GO
