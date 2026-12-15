# AirportVisionNet v1.4 — master architecture report

Date: 2026-12-15. Branch `research/v1.0-architecture`. No optimizer update was run for this report. No AP50 is claimed for the v1.4 candidate.

## 1. What was implemented

The candidate is `v14_large_config()`.

- Factorized classification and a quality logit, already introduced as an opt-in head, are the candidate's score.
- Selected negatives receive a quality target of 0 when `quality_on_selected_negatives` is true. The v1.4 config sets that flag. The default remains false.
- `hybrid_background` bounds each class by a floor and a cap, keeps a positive-relative term, and splits the selected set between hard cells and a deterministic stride sample. Gradients stay on the live logits through `index_select`.
- Task-aligned assignment receives detached decoded boxes and semantic probabilities from `compute_batch_loss` when the transition weight is above 0. Legacy and geometry-adaptive do not.
- CIoU is available and is selected only by the candidate. GIoU remains the default.
- The neck is unchanged. It already fuses P2–P5 in both directions with normalized weights.
- The locked decoder is unchanged.

## 2. Defects that were confirmed and closed on the candidate path

- The trainer built detection targets without the forward outputs, so `task_aligned` could not see predictions. The candidate path passes them.
- A sub-cell box can contain no grid center. The existing nearest-cell fallback is the representation when the sides fit. Sides outside the regression range stay unmatched. They are not clamped. A full-canvas box on the Large regression range can still be representable. An extended box such as `[-900, 200, 1500, 440]` is reported unrepresentable.

## 3. Hypotheses that remain open

- Factorized scores will rank better than the joint logit.
- Quality targets on selected negatives will stop background boxes from carrying an untrained quality value into the score.
- The hybrid budget will cover absent classes without copying the busiest class onto rare classes.
- Geometry-dominant task alignment will place small objects on fine levels without starving large objects.
- CIoU will reduce center and aspect error relative to GIoU.
- Peak learning rate 1e-5, effective batch 8, and a 640-only schedule will avoid the v1.1 score inflation. The class bias on `update-8000.pt` stayed near the prior (mean −4.589771 versus −4.595120) while aircraft false-positive scores were high, so the score shift in that run lived in the convolutional weights. That is an observation about a joint checkpoint. It is not a measurement of this candidate.
- Gradient interference in the fused maps is not established. The earlier synthetic cosines do not justify a new neck.

## 4. Parameters

| Module | Count |
| --- | ---: |
| Joint Large, historical | 23,450,432 |
| v1.4 Large candidate | 23,450,241 |
| Ceiling | 23,450,432 |

The difference is the factorized head: −384 GroupNorm affine parameters and +193 quality-convolution parameters. Hybrid selection, CIoU, and assignment add zero. Counted components: backbone 15,538,944, neck 6,319,512, heads 1,591,785.

## 5. Dataset

The published audit is the source of the counts. The live manifest file is present and was not re-counted, and no split was edited. Training boxes include aircraft 16,938, worker 15,432, safety-vest 10,207, cone 3,394, and tug 700. Several equipment classes have fewer than 40 training boxes (baggage-truck 14, ramp-loader 4, stairway 13). Training images in the published source counts are mostly the ground source (6,370 ground, 126 diploma, 339 turnaround). The locked loader uses 6,825 eligible training images. Validation is mostly diploma and turnaround. Cone, worker, and vest are supervised on the ground source. Learning aircraft is not enough for overall AP50 0.50. Stems do not cross splits in the published audit. The separate YOLO aircraft AP50 of 0.824 is a read-only aircraft check at 640 and confidence 0.05. It is not the 18-class protocol.

## 6. Diagnostics that this campaign measured

- Negative budgets, by arithmetic: hybrid on `[0, 80]` with ratio 3, floor 32, and cap 64 returns `[32, 64]`. `positive_relative` returns `[3, 240]`. `class_balanced_hard_negative` returns `[240, 240]`.
- An optimizer-free forward, target build, loss, and backward on the toy candidate. Task-aligned reports `predictions_received`. Legacy does not.
- Localization round trips in `airportvisionnet-v1.4-localization-diagnostics.json` reconstruct the encoded boxes with 0 pixel error on the sampled sizes at 640, 800, and 960. Identical-box CIoU is 0. These are synthetic. They are not detector AP50.
- One Large `compute_batch_loss` at 640, batch 1, on CUDA: finite loss, `predictions_received` true, peak 2,587,045,376 bytes (2.41 GiB). No optimizer was constructed. Optimizer state is not in that peak. A rough AdamW state for 23,450,241 FP32 parameters is two extra copies, about 0.17 GiB, and that figure is an estimate.

## 7. Candidate coverage, from saved files

These numbers belong to B1 and v1.1 Large. They are not v1.4 scores.

| | Pre-topk | Post-topk | Post-NMS | Lost at top-k | Lost at NMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| B1 | 0.897660 | 0.747041 | 0.654519 | 0.150619 | 0.092523 |
| v1.1 Large update 8000 | 0.886633 | 0.691635 | 0.590371 | 0.194997 | 0.101264 |

There is no score-filter stage. The locked protocol has no confidence floor. Large cone pre-topk recall is 0.577855. The v1.2 recovery has no stage-recall file. IoU 0.75 coverage is not in those files and is not invented here. Post-NMS oracle AP50 remains 0.556221 (B1), 0.488797 (Large), and 0.477456 (recovery). The two Large oracles do not reach 0.50. An oracle is not detector AP50.

## 8. Gradients

The toy candidate produces finite classification gradients, including on an empty image where the hybrid floor selects negatives and the quality head is trained toward 0. Historical gradient-cosine probes are unchanged: interference is not established. No optimizer step was taken, so there is no new training gradient statistic.

## 9. Tests

`tests/test_airportvisionnet_v14.py` covers the candidate wiring, the budget arithmetic, empty-image quality, the prediction handoff, sub-cell fallback, an unrepresentable box, CIoU, pyramid shapes at 640, 800, and 960, odd-size rejection, NMS of duplicates, a flip, bf16 forward with an FP32 loss, the training lock, production isolation, the parameter ceiling, and joint-checkpoint refusal. Twelve tests passed. The v1.2, v1.3, and historical phase suites passed. `test_checkpoint_resume_rejects_a_shape_mismatch` fails because it calls the trainer with `max_updates=0`, and `resolved_schedule_steps` has rejected a non-positive budget since the v1.2 learning core. `trainer.py` was not modified in this campaign.

## 10. Historical compatibility

`quality_focal`, `hard_negative_per_class`, `positive_relative`, and `class_balanced_hard_negative` keep their formulas. Default assignment is legacy. Default box loss is GIoU. Default score mode is joint. `evaluation_decode_config` is unchanged.

## 11. Checkpoints

The three research files named in the inventory were not modified. v1.4 has no checkpoint. A joint state dict does not load into the factorized module.

## 12. Blockers

- No trained v1.4 weights exist. AP50 cannot be reported.
- The Large saved pools do not contain an oracle path to 0.50. Coverage and ranking both have to move, and only training can show whether this candidate does that.
- Rare equipment classes have very few training boxes.
- The live manifest is present and was not re-counted. The published audit was used instead of a silent re-label.

## 13. Future validation

See `airportvisionnet-v1.4-consolidated-campaign-plan.md`. It is not authorized.

## 14. Decisions

| Decision | Result |
| --- | --- |
| Engineering correctness | GO |
| Integrated v1.4 architecture | READY |
| Consolidated campaign engineering readiness | GO |
| Training authorization | LOCKED |
| Production promotion | NO-GO |
| AP50 ≥ 0.50 | NOT YET VALIDATED |
