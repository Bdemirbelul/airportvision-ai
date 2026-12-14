# AirportVisionNet v1.2 — Large accuracy recovery

Audit date: 2026-12-14. Commit under inspection: `58f2689`, then this package. The project owner selected Large as the primary research model. The earlier `v12-base-reference-b1-objective` plan is a superseded reference. Base stays available for a capacity comparison. XL stays archived. No training step was run.

## Frozen capacity

The recovery model is reference-frame Large, 18 classes, **23,450,432** parameters. That count is the v1.1 Large module: stride Large 23,449,904 plus the 528 level-distance-bias parameters. `build_mode("large", "v1.1")` matches it. The stored checkpoint state dict also sums to 23,450,432. Width, depth, fusion repeats, and `reg_max` are unchanged.

## Checkpoint

| Field | Value |
| --- | --- |
| Path | `backend/runs/airportvisionnet-v1/v11-large-reference/update-8000.pt` |
| Bytes | 281,838,357 |
| SHA-256 | `2e5f50e6a391186cde1e9aecc49b63d5d0429fd8eb9e1cc01d25fbfb344f9ab8` |
| Profile | `large` |
| Updates | 8,000 |
| Distance frame | `reference` |
| Stored resolution | 640 |
| Stored resolution schedule | `reference-cost` |
| Stored background strategy | `quality_focal` |
| Stored class balance | `none` |
| Stored hard-negative ratio | 3, inactive under `quality_focal` |
| Scheduler in the file | peak `1e-4`, warmup 500, 8,000 steps, `min_lr_ratio` 0.1 |

The hash and the tensor layout were checked in this worktree. `assert_state_shapes` accepted the state dict on a freshly built reference Large module, and `load_state_dict` restored it. The file was not rewritten. Base weights were not copied in. The level-distance bias already present in the file is preserved. It is not zeroed.

`--init-checkpoint` loads those tensors and returns a fresh optimizer, scheduler, and step counter. `--resume` is the wrong switch: exact resume also requires the saved 8,000-step cosine, `min_lr_ratio`, decay groups, and the `reference-cost` canvas schedule. The recovery changes the objective and the schedule, so the command uses `--init-checkpoint`.

The stored resolution is 640, so the recovery does not pass `--allow-resolution-change`.

## What v1.1 left off, and what it did not

v1.1 Large trained with `quality_focal`, `class_balance none`, and the uniform sampler. The shared loss still contained the B1 switches. The recovery turns them on in the run configuration:

| Control | v1.1 Large checkpoint | Recovery run |
| --- | --- | --- |
| Background | `quality_focal` on every supervised background cell | `hard_negative_per_class` |
| Hard-negative ratio | 3, recorded and unused by the active strategy | 3, active |
| Positive class weights | none | `inverse_sqrt`, cap 8 |
| Sampler | uniform | `class_balanced`, repeat cap 4 |
| Partial labels, ignore regions, verified-background mask | active in the shared loss | active, unchanged |

Partial-label supervision, ignore-region protection, and the rule that an unsupervised class is not background were already active during v1.1. They are not a new restoration. The three switches above are the restoration.

B1 changed mining, weights, sampling, and the learning rate together. This package does not assign the canvas AP50 gain from 0.038943736925136904 to 0.0458207155173772 to any one of those switches.

## Reference-frame behavior that stays

Distance frame `reference`, reference canvas 640, and the preferred-level bonus stay as v1.1 implemented them. The bonus is `PREFERRED_LEVEL_BONUS` in `assignment.py`: 0.01 on the stride frame and 1.0 on the reference frame. The recovery campaign does not edit that table. At 640 the distance unit is 1, so bin indexes match the stride frame, and the bonus of 1.0 still changes which feature level is preferred. That bonus has no independent training measurement. Its potential effect is a different positive cell when several strides can represent the object. Cone pre-topk recall on Large update 8,000 is 0.5778546712802768 against B1 0.6678200692041523, which is one place a level choice could matter. It is not evidence that the bonus caused that gap.

## Known limits kept on purpose

Inverse-sqrt weights cancel inside a single-class micro-batch. The positive term divides by the sum of the weights on the positive cells, so a constant weight leaves the mean and its gradient unchanged. A bounded check reproduced that cancellation, and reproduced the opposite case: when two classes are positive in the same loss, weight 8 on one class increases that class's classification gradient and decreases the other class's. With physical batch size 1, most updates are a single image. Weights therefore act only on images that contain more than one supervised positive class. Changing the denominator would be a new objective. It is not part of this recovery.

The class-balanced sampler, on the B1 census, added 35 slots to 6,835 training images: 6,808 once, 23 twice, and 4 four times, for 6,870 draws. The reference count was the lower median, fuel-truck at 66, so only rarer classes repeat. Cone is more common than that median and is not repeated. That census was not recomputed from the manifest in this package. The formula and the cap of 4 are the ones the recovery will call.

The hard-negative ratio is applied on each feature level. On a 64×64 fixture with two supervised classes and no positive cell, the loss selected `4 levels × 2 classes × 3 = 24` background cells, not 6. An empty airport image at full resolution therefore contributes up to `4 × 18 × 3 = 216` hard cells when every class is supervised, plus `ratio` extra cells on levels that do not hold a class's positives. That is the B1 implementation. A single image-level top-k would be a different rule and is not in the recovery command.

## Objective

Detection accuracy on the locked source-space protocol at 640. The continuation reference is Large update 8,000, AP50 0.019735836292842947. The strongest historical custom reference is B1, AP50 0.045923793407148646. A warm start from Large is not a capacity comparison against B1 or against Base.
