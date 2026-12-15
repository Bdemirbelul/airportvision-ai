# Annotation assistants

Detector boxes in this file are provisional. Model agreement is not a reviewed label, and no successor training manifest was created.

- Images processed: 40
- Proposals: 340
- Accepted boxes: 0
- Successor manifest: not-created
- Training: locked

No reviewed box was admitted. The training counts and the rare-class deficit are unchanged. Grounding DINO, Florence-2, and SAM 2 each ran. SAM 2 refined 281 boxes and carried 2 rare-class seeds across a CC BY 4.0 frame span as provisional suggestions.

## Agreement

- conflict: 57
- multi-model: 2
- propagated: 2
- single-model: 279

## Boundaries

- box-only: 57
- sam2: 281
- sam2-propagated: 2

## Class counts

- aircraft: 30
- tug: 33
- cargo-loading-equipment: 29
- worker: 24
- safety-vest: 21
- cone: 34
- baggage-truck: 46
- catering-truck: 14
- fuel-truck: 36
- ground-power-unit: 15
- jet-bridge: 36
- rolling-stairway: 12
- stairway: 10

## Model status

```json
{
  "device": "cuda",
  "images": 40,
  "licenses": {
    "IDEA-Research/grounding-dino-tiny": "Apache-2.0",
    "microsoft/Florence-2-base": "MIT",
    "facebook/sam2-hiera-tiny": "Apache-2.0"
  },
  "precision": "float16",
  "vram_policy": "one model resident at a time",
  "grounding_dino": "ran",
  "florence": "ran",
  "sam2": "ran",
  "propagated_boxes": 2,
  "propagation": "ran"
}
```

## Commons extension

A later run appended Wikimedia Commons files. The queue now holds 147 images and 1,555 provisional boxes. Accepted boxes remain 0. Four Commons files were removed from the queue after an average-hash collision with locked validation or test frames. See `airportvisionnet-expansion-campaign.md`.
