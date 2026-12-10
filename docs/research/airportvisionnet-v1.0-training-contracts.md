# AirportVisionNet v1.0 — Training contracts

Training is prohibited. This file records the interfaces a later trainer would call. It does not start one.

`python -m app.research.airportvisionnet.v1.train` calls `require_training_authorization` before it returns. Without `--authorize-training` or `AIRPORTVISIONNET_V1_AUTHORIZE_TRAINING=AUTHORIZED` it raises `TrainingNotAuthorized`. With the flag it writes a refusal-to-optimize message and returns 0. It does not construct an optimizer, a scheduler, or a data loader.

`accept_future_trainer` calls that same guard before it reads the config into a manifest. The manifest sets `optimizer_constructed=False`, `dataset_loaded=False`, and `update_steps=0`. An unauthorized call raises and allocates no optimization state.

## Future config

`FutureTrainerConfig` accepts:

| Field | Contract |
| --- | --- |
| `stage` | `detection`, `segmentation`, `multitask`, or `temporal` |
| `weights` | fixed `TaskWeights`; detector-only zeros segmentation and temporal |
| `amp` | mixed precision is a flag, not a scaler that is built here |
| `accumulation_steps` | positive integer, unused until a trainer exists |
| `checkpoint_stages` | request for activation checkpointing, not a wrapper applied here |
| `optimizer` | the prepared name is `adamw`; any other name is rejected; no `AdamW` object is created |
| `learning_rate` | stored number, default `1e-4` |
| `scheduler` | name only, default `none` |
| `seed` | default 4101, for a future reproducibility record |

Stages are the intended order for a later authorization, not commands:

1. RGB detection.
2. Segmentation on samples that actually have masks.
3. Shared multi-task learning with one backbone pass.
4. Temporal learning on sequences, with `detach_memory=False` only in that stage.

## Batch contract a trainer would have to honor

These types are not loaded from the airport dataset by this package.

- A detection sample carries boxes, class ids, and an ignore mask. It sets `TaskAvailability.detection` and leaves segmentation off unless a mask exists.
- A segmentation sample carries a mask whose valid ids are 0..4 and whose ignored pixels are 255. It does not invent boxes.
- A single RGB frame sets temporal availability off. Temporal consistency requires a previous feature list and a matching shape. A resolution change is a reset, not a target.
- Geometric augmentation, when it exists, must apply one sample's boxes, mask, and flow with the same letterbox. Flow scales by the resize ratios documented in `airportvisionnet-v1.0-temporal-runtime.md`.
- Sequence sampling must keep stream ids separate and must not draw a pair across a scene cut.
- Annotation coverage is the ignore mask for segmentation and the ignore policy already implemented for detection. Unrepresentable boxes stay ignore. Unknown classes are not background.

Evaluation configuration stays the existing split: `operational_decode_config` for a 0.05 threshold, `evaluation_decode_config` with no threshold and no canvas clip. This package does not run either against the dataset.

## Checkpoint manifest

`save_detector` writes schema `airportvisionnet-v1`, the `ModelConfig` dictionary, and the RGB `state_dict`. It does not write an optimizer. New config fields have defaults so an older RGB file still loads. Segmentation, adapter, and temporal weights are not inside that RGB file. A future multi-task checkpoint would need its own manifest and must not be stamped with the production `VERSION` 0.2.1 schema. `load_checkpoint` on the research training format continues to refuse research files that are not this v1 schema.

## What remains unimplemented

- The optimization loop, gradient accumulation execution, mixed-precision scaler, and activation-checkpoint wrapping.
- Dataset adapters that open the development manifest. They must not be added in a way that loads the corpus during import.
- Empirical task-weight search. The weights stay the fixed fields above.
- Any measured accuracy, VRAM, or throughput number for these stages.

The authorization guard has to stay in front of the first allocation of an optimizer or a full-split loader. A future patch that builds `AdamW` before `require_training_authorization` would violate this contract.
