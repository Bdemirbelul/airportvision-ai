# Operator review package

No decision in this file is an approval. `docs/research/operator-review-airport-unified-v1.1.json` still has `decision: null` on every question. Crops and overlays are generated under `backend/data/external/reviews/operator-8.4/` and are not committed.

## Decisions still required

| ID | Proposal | What is established | What is not |
| --- | --- | --- | --- |
| worker-as-airport-worker | `person` / `airport-worker`, keeping the raw label | 18,644 boxes. Twelve training crops from sequences 03, 04, and 05 include an unreadable tiny box, a high-visibility torso, a walking figure, and a larger person. That supports a human instance, including partial and occluded boxes. | Whether every visible person was boxed. Semantic mapping is not approved. |
| diploma-person-coverage | positive-only person | 2,566 boxes, 0 invalid. Sampled stills show people. Box geometry is separate from coverage. | The README does not say the boxes are exhaustive. Regions stay ignored. |
| ground-support-equipment | keep quarantined | Sampled crops include a catering truck and other vehicles. The label is mixed. | No subclass is approved, and no parent logit is trained. |

Bounding-box validity, semantic mapping, and annotation exhaustiveness are separate. Worker boxes can be valid human boxes and still be incomplete as a person class.

## Representative policy

Original versus augmented identity cannot be recovered. `extra.name` groups the Ground Operations pair. `date_captured` is identical for 2,171 pairs and one second apart for 667. That is an export clock. The metric representative is the copy with the smaller SHA-256. It is not claimed to be the unaugmented file.

The held-out counts 2,705 train, 523 validation, and 734 test are extra copies across every source: 2,630 / 29 / 179 from Ground Operations and 75 / 494 / 555 from diploma-2. They are not the Ground Operations sequence sizes. Those sizes are 3,320, 2,752, and 298 training files, 74 validation files in `ground:01`, and 448 frozen test files in `ground:02`. No stem crosses a split, so every representative policy has the same extra-copy counts per split.
