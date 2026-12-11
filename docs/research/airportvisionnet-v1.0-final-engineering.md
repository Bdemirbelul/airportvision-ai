# AirportVisionNet v1.0 — Final engineering status

Training was not executed. No optimizer step ran. The unified airport manifest was not opened. No airport image was inferred or scored.

The six levels below are not synonyms.

| Capability | 1. Interface | 2. Implemented | 3. On an executable path | 4. Synthetic check | 5. Empirically validated | 6. Production approved |
| --- | --- | --- | --- | --- | --- | --- |
| RGB detector profiles | Yes | Yes | `forward` and stage A | Yes | No | No |
| Segmentation head | Yes | Yes | Stage B when masks exist | Shape and loss | No | No |
| Evidence adapter | Yes | Yes | Stage D | Gradient, identity forward | No | No |
| Temporal fusion | Yes | Yes | Stage E when sequences exist | Warp and stream memory | No | No |
| Dataset adapter | Yes | Yes | `AirportVisionDataset` and the loader | Temporary PPM manifest | No | No |
| Augmentation | Yes | Yes | Applied inside `__getitem__` when configured | Flip, boxes, flow | No | No |
| Training loop | Yes | Yes | `--authorize-training --execute` | Mock recorder, not AdamW | No | No |
| Run plan | Yes | Yes | `--plan` and authorized plan | JSON fields | No | No |
| Checkpoints | Yes | Yes | Registry writer and references | Initialized file, shape check | No | No |
| Evaluation math | Yes | Yes | Callable on tensors | Synthetic boxes, masks, tracks, events | No | No |
| Checkpoint inference | Yes | Yes | `ResearchPredictor` | Initialized file withheld; toy diagnostic | No | No |
| Video runtime | Yes | Yes | `VideoRuntime.step` | Streams, class id, camera, empty list | No | No |
| Research UI | Yes | Yes | Overview card | Build and browser smoke on the fixture | No | No |
| Production YOLO path | Yes | Unchanged | Existing endpoints | Contract status 200 | Historical, not this package | Separate from v1 |

## Dataset

The adapter reads one JSON manifest and opens images in `__getitem__`. PPM and tensor files are supported. Detection boxes use the unified normalized `cx, cy, width, height` fields and the verified source class map. `available` with boxes is supervised. `available` with an empty list is a verified negative. A missing flag stays missing. Quarantine boxes are ignore regions. A manifest that places one sequence, camera, hash, or photometric group in two splits is rejected. `split="test"` with `purpose="train"` raises. The real `airport-unified-v1.0.0` file is not the default and was not read.

## Training boundary

The loop code builds AdamW only through `default_optimizer`, which is reached from `--execute`. The test substitutes a recorder. Gradient clipping uses `clip_grad_norm_`. AMP is a config value checked against `off`, `fp16`, and `bf16`. CUDA is refused when it was requested and is unavailable. Workers default to 0 on Windows. Pin memory stays off in that plan. None of those settings were benchmarked.

Checkpoint files of readiness `trained-unvalidated` still require `readiness_allowed` evidence: `authorized` and at least one optimizer update. The tests do not supply that evidence and do not write a trained file. `last` and `best` references refuse a trained label. Production promotion raises. Resumption restores the tensors, the counters, and the RNG bundle stored in an initialized file. Mid-epoch DataLoader worker state is not captured, so a resume is defined at an update boundary, not in the middle of a worker shuffle.

## Remaining blockers

There is no authorized training run, no evaluated checkpoint, and no research-approved checkpoint. Stage B and stage E stay unavailable until a manifest actually contains masks or frame indexes. The diagnostic decoder can emit boxes from random weights; those boxes are labelled `synthetic-diagnostic` and are not airport analysis. Physical speed, confirmed landing, and confirmed takeoff are still withheld without calibration and without the extra evidence the activity engine requires.
