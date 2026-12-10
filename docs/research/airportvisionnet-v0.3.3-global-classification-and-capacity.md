# AirportVisionNet v0.3.3 — 128-image Nano endpoint

The declared 128-image Nano run finished at step 32,000. One process trained it, from random initialization, with one AdamW reset after update 300. No second trainer was started. Architecture, loss, learning rate, batch size, manifest, score threshold, and reset policy stayed on the v0.3.2 recipe. S1, S2, Small, and Medium were not trained. No alignment loss was added to the criterion. Production YOLO11m was not modified. These scores are training-set memorization on the 128 images. No model was scored on the validation split.

## Protocol

Nano, 822,407 parameters. Rule `v0.3.2-coverage-128-v1`. Manifest fingerprint `fcf5198c081f8524ce2e8077d21478b6f9885b6212fd7fbb1bc99c54a0351be6`. Membership is the frozen `proposed-128.json` list: 128 train images, 795 supervised objects, 18 classes, at most 21 objects on one image. Batch size 4, 32 updates per pass. Endpoint 32,000 updates, 1,000 exposures per image. Seed 4101. Class weights off. Official score threshold 0.05, class-wise NMS 0.5, max detections 100. Learned inference uses the full 19-way softmax. Source masks and ground-truth labels appear only in diagnostics and oracles.

Full-state checkpoints:

`backend/data/external/runs/sanity/v2/intermediate-scale-learning/seed-4101-latest.pt`

`backend/data/external/runs/sanity/v2/intermediate-scale-learning/seed-4101-step-32000.pt`

The same directory holds steps 1000, 2000, 4000, 8000, and 16000. `status.json` records `globalStep` 32000, `resets` 1, `remainingUpdates` 0, and the fingerprint above. Wall time recorded by the trainer is 9,791.53 seconds.

Resume, from `backend`, loads that latest checkpoint and returns when the step is already 32,000. It does not draw a new initialization.

```text
.\.venv\Scripts\python -m app.research.airportvisionnet.v2.intermediate
```

## Learning trajectory

Loss stayed finite. Sampled training loss: 13.470 at step 100, 7.543 at the reset step 300, 4.897 at 1000, 4.054 at 2000, 3.360 at 4000, 3.202 at 8000, 2.926 at 16000, 2.925 at 24000, and 2.825 at 32000.

| Step | Exposures | AP50 | AP50–95 | Precision | Recall | Masked AP50 | Gap | Foreign-winner rate | Class accuracy | Masked class accuracy | Median center px | Narrow | Wide |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 31 | 0.121016 | 0.054488 | 0.206072 | 0.281761 | 0.220500 | 0.099484 | 0.206289 | 0.781132 | 0.963522 | 8.227 | 0.050 | 0.512 |
| 2000 | 62 | 0.410354 | 0.177107 | 0.487933 | 0.584906 | 0.638736 | 0.228382 | 0.115723 | 0.884277 | 0.997484 | 2.696 | 0.342 | 0.809 |
| 4000 | 125 | 0.580624 | 0.348178 | 0.652439 | 0.672956 | 0.781521 | 0.200897 | 0.084277 | 0.915723 | 0.998742 | 1.505 | 0.392 | 0.903 |
| 8000 | 250 | 0.667110 | 0.420672 | 0.756757 | 0.739623 | 0.923914 | 0.256804 | 0.134591 | 0.865409 | 1.000000 | 1.246 | 0.704 | 0.968 |
| 16000 | 500 | 0.688317 | 0.570209 | 0.753769 | 0.754717 | 0.987517 | 0.299200 | 0.187421 | 0.812579 | 1.000000 | 0.731 | 0.854 | 0.998 |
| 32000 | 1000 | 0.579692 | 0.491748 | 0.682519 | 0.667925 | 0.991645 | 0.411953 | 0.296855 | 0.703145 | 1.000000 | 0.482 | 0.908 | 1.000 |

Unrestricted AP50 on this training set peaked at step 16,000 (0.688317) and was lower at the declared endpoint (0.579692). Over that same interval the source-masked diagnostic rose from 0.987517 to 0.991645, masked matched-class accuracy stayed 1.0, and the foreign-winner rate rose from 0.187421 to 0.296855. Extra optimization widened the cross-source error. The scored checkpoint is the endpoint, as the recipe requires.

## Step 32,000

Unrestricted detector: AP50 0.579692, AP50–95 0.491748, precision 0.682519, recall 0.667925, 531 true positives, 247 false positives, 264 false negatives, mean matched IoU 0.615468.

Source-masked diagnostic: AP50 0.991645, AP50–95 0.816128, precision 0.971795, recall 0.953459, 758 true positives, 22 false positives, 37 false negatives, mean matched IoU 0.859617. Gap 0.411953 AP50.

Matched queries: 795. Foreign-class winners: 236 (rate 0.296855). Median correct-logit margin over the best out-of-source logit: +3.459. Median margin on the foreign-winner subset: −2.872. Mean foreground confidence on unmatched queries: 0.007039.

Localization on matched boxes: median center error 0.482 px, median width ratio 1.002, median height ratio 1.057, narrow recall 0.908, wide recall 1.0. On the 8-image visual sample, blank-image box L1 is 0.0778 and the horizontal flip moves the center by 64.3 px against the flipped target. The boxes follow the image.

Per-source unrestricted AP50: aircraft-turnaround 0.732673 (213 objects, precision 0.834906, recall 0.830986), diploma-2 0.828083 (157 objects, precision 0.872611, recall 0.872611), airport-ground-operations 0.388236 (425 objects, precision 0.530562, recall 0.510588).

### Per-class AP50

| Class | Objects | Unrestricted | Source-masked | Class oracle | Geometry oracle |
|---|---:|---:|---:|---:|---:|
| aircraft | 361 | 0.747719 | 0.881375 | 0.870401 | 0.801980 |
| tug | 19 | 0.360149 | 1.0 | 1.0 | 0.360149 |
| connected-boarding-bridge | 35 | 0.837949 | 1.0 | 1.0 | 0.837949 |
| cargo-loading-equipment | 19 | 0.785471 | 1.0 | 1.0 | 0.785471 |
| connected-catering-truck | 9 | 0.227723 | 1.0 | 1.0 | 0.227723 |
| connected-pushback-tug | 16 | 0.581612 | 1.0 | 1.0 | 0.581612 |
| worker | 127 | 0.774504 | 0.968238 | 0.966653 | 0.798254 |
| safety-vest | 81 | 0.0 | 1.0 | 1.0 | 0.0 |
| cone | 29 | 0.286843 | 1.0 | 1.0 | 0.286843 |
| baggage-truck | 6 | 0.663366 | 1.0 | 1.0 | 0.663366 |
| catering-truck | 9 | 0.796480 | 1.0 | 1.0 | 0.796480 |
| fuel-truck | 27 | 0.817423 | 1.0 | 1.0 | 0.817423 |
| ground-power-unit | 9 | 0.160714 | 1.0 | 1.0 | 0.160714 |
| jet-bridge | 13 | 0.880523 | 1.0 | 1.0 | 0.880523 |
| ramp-loader | 2 | 1.0 | 1.0 | 1.0 | 1.0 |
| rolling-stairway | 13 | 0.158416 | 1.0 | 1.0 | 0.158416 |
| stairway | 5 | 0.603960 | 1.0 | 1.0 | 0.603960 |
| tank-hose | 15 | 0.751612 | 1.0 | 1.0 | 0.751612 |

Aircraft and worker are the two classes below 1.0 inside the source mask (0.881 and 0.968). Every other class is AP50 1.0 once logits outside the source are removed from the diagnostic softmax.

### Oracles

Ground-truth class edit of the decoded boxes: AP50 0.990947, AP50–95 0.809472, precision 0.942786, recall 0.953459. Safety-vest, tug, both bridge classes, cargo-loading-equipment, baggage-truck, ground-power-unit, and rolling-stairway all become AP50 1.0.

Ground-truth geometry edit: AP50 0.584026, AP50–95 0.583641, precision 0.704604, recall 0.693082. Safety-vest stays 0. Center-only and size-only edits stay at AP50 0.579168 and 0.580844. Replacing the box does not close the gap. Replacing the class does.

### Where the foreign winners go

Margins are the correct-class logit minus the best logit outside the image's source, on the training-matched query. Learned decode does not see that source.

| Class | Matched | Foreign winners | Median margin | Predicted class counts |
|---|---:|---:|---:|---|
| safety-vest | 81 | 81 | −4.720 | ground-power-unit 60, tank-hose 21 |
| tug | 19 | 12 | −0.570 | tug 7, tank-hose 5, cargo-loading-equipment 4, rolling-stairway 2, connected-pushback-tug 1 |
| connected-catering-truck | 9 | 7 | −2.372 | fuel-truck 6, connected-catering-truck 2, worker 1 |
| connected-pushback-tug | 16 | 5 | +1.382 | connected-pushback-tug 11, fuel-truck 4, ground-power-unit 1 |
| connected-boarding-bridge | 35 | 3 | +3.241 | connected-boarding-bridge 32, cone 2, ground-power-unit 1 |
| baggage-truck | 6 | 2 | +1.189 | baggage-truck 4, connected-boarding-bridge 1, connected-pushback-tug 1 |
| jet-bridge | 13 | 1 | +11.244 | jet-bridge 12, cone 1 |
| catering-truck | 9 | 1 | +12.260 | catering-truck 8, worker 1 |
| cargo-loading-equipment | 19 | 0 | +4.857 | cargo-loading-equipment 19 |

Safety-vest is classified as diploma equipment on every matched query. The related object-state pairs are rare in this winner list: one tug query predicts connected-pushback-tug, and jet-bridge does not win any connected-boarding-bridge query. Connected-catering-truck loses to fuel-truck, not to catering-truck. Cargo-loading-equipment is the right class on all 19 matched queries; its unrestricted AP50 of 0.785 is the decoded set, and the class oracle lifts that class to 1.0 while the geometry oracle leaves it at 0.785.

## Cause of the remaining gap

The endpoint separates the five candidate causes:

- Incomplete cross-source supervision. This is the measured gap. Inside each source the matched-query class is correct on all 795 objects. Across sources, 236 of those queries prefer a class the source never supervised. The unrestricted-to-masked gap grew from 0.201 AP50 at step 4,000 to 0.412 at step 32,000 while loss was still falling.
- Insufficient optimization. Rejected for this gap. The last 16,000 updates lowered loss from 2.926 to 2.825 and lowered unrestricted AP50 from 0.688 to 0.580. The foreign-winner rate rose.
- Visual representation. Unconfirmed as the bottleneck. Masked AP50 is 0.991645, blank images do not reproduce the boxes, and a flip moves the centers. The class head already separates the supervised label set.
- Class ontology conflicts. The three unproven pairs are not the bulk of the winners. Vest versus worker is not the vest failure; vest loses to ground-power-unit and tank-hose. Those are different objects that training never placed in the same softmax.
- Persistent geometry errors. They do not account for the endpoint gap. Median center error is 0.48 px, wide recall is 1.0, and a ground-truth geometry edit leaves AP50 at 0.584.

## Prepared alignment probe

Not launched. `query_level_candidate_negatives` in `supervision.py` only names the constraint. The criterion is unchanged, and there is still no verified-negative state in the source matrix.

The probe that the endpoint makes eligible is query-level, on a matched verified object only. For that one object, classes other than its label may be negatives, except the three pairs that have no exclusivity fact: jet-bridge with connected-boarding-bridge, tug with connected-pushback-tug, and catering-truck with connected-catering-truck. An unannotated object elsewhere in the image stays unknown. Unmatched queries and ignore regions stay unsupervised. A 19-way image-level cross-entropy is not the probe.

If that probe is run later, start from `seed-4101-step-32000.pt`, keep Nano and the geometry loss, and compare unrestricted AP50, foreign-winner rate, safety-vest AP50, and median center error with this endpoint. Masked AP50 and center error are the degradation checks. Do not mask production inference by source id.

## Capacity

A larger model is not the next run. Masked detection is already at AP50 0.992 on this set, and a perfect box would leave the unrestricted score near 0.58. S1, S2, Small, and Medium stay untrained. The informative comparison, after a query-level alignment result exists, would be Nano against S1 only if the remaining errors sit inside the supervised label set. That condition is not met.

## Independent validation

Counted from the manifest. Images were not decoded. The test split was not opened. `development_samples(..., "test")` still raises.

| Split | Detection-available files |
|---|---:|
| Train, excluding the frozen sequence | 6,825 |
| Validation | 1,439 |
| Test, including 448 frozen `ground:02` | 1,444 |

Validation: 1,439 images, 930 representatives, 63 sequences, 7,436 supervised objects, 1,636 with area under 32². Sources: diploma-2 830, aircraft-turnaround 535, airport-ground-operations 74. The 18 class counts sum to 7,436. No validation sequence id is in the 128 training sequences. That is sequence-id separation, not a physical-camera guarantee. The validation protocol is ready to score. It has not been scored.

## Hardware

Device observed during the run: NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12,227 MiB. A live sample while loss was advancing showed about 7–8% utilization and 4,575–4,577 MiB in use. The trainer did not record a synchronized peak. Wall clock for the 32,000 updates, including the six milestone evaluations, was 9,791.53 seconds, which is 13.07 images per second at batch size 4. An earlier isolated Nano profile on the same GPU, three warmup steps and one timed step on four 640 px images, measured forward 10.944 ms, backward 32.329 ms, optimizer 1.871 ms, throughput 88.606 images/s, peak allocated 553,519,104 bytes, and peak reserved 734,003,200 bytes. That profile was not repeated for this run.

## Tests

`tests/test_supervision.py`: out-of-source classes stay unknown, the three related pairs stay out of the prepared query-level negative set, the default loss is unchanged, Nano remains 822,407 parameters, production still has three detection heads and a segmentation head, and the development loader refuses the test split. Four tests passed.

- 128-image training: COMPLETE
- Cross-source classification consistency: NO-GO
- Global classification alignment eligibility: GO
- Nano capacity limitation: UNCONFIRMED
- Larger-model training eligibility: NO-GO
- Independent validation readiness: GO
- Full dataset training: NOT RUN
- Production deployment: NO-GO
