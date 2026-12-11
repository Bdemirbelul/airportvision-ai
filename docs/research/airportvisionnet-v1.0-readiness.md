# AirportVisionNet v1.0 — Readiness

Training is prohibited. The per-capability table is in `airportvisionnet-v1.0-final-engineering.md`. These levels are different, and nothing in v1 has been empirically validated or production approved.

| Level | Meaning here | Status |
| --- | --- | --- |
| Implemented architecture | The modules exist and the contracts are written down. | Yes, on `research/v1.0-architecture`. |
| Software correctness verified | Synthetic tests cover shapes, gradients without an optimizer step, splits, schedules, checkpoints, evaluators, and stream isolation. | Yes. The tests do not load the airport manifest. |
| Ready for authorized training | The lock, the run plan, and `execute_training` exist. `--execute` was not passed. AdamW was not constructed. | The command is documented and unused. |
| Empirically validated | A training run and a held-out evaluation exist. | No. No AP, mIoU, latency, or VRAM measurement was taken for this package. |
| Production approved | The production detector and the production analysis job use these weights. | No. `promote_to_production` raises. |

RGB parameter counts are unchanged: Base 14,358,116, Large 23,449,904, XL 40,880,624.

The complete configuration adds a width-64 depth-2 segmentation decoder, a nine-channel evidence adapter with sine and cosine angles, and temporal fusion: Base 14,955,189, Large 24,168,385, XL 41,740,993. Those counts are instantiations.

The research API exposes `/api/research/v1/fixture`, `/api/research/v1/readiness`, and `/api/research/v1/architecture`. The fixture kind is `synthetic-fixture`. Architecture readiness is `architecture-only`, and `training_authorized` is false. The overview card repeats that disclaimer and has no control that sets the authorization environment variable.

## What an authorized run would still have to add

The owner would have to pass `--authorize-training` or set `AIRPORTVISIONNET_V1_AUTHORIZE_TRAINING=AUTHORIZED`, and a later patch would have to call `assemble_optimizer` only after that guard. It would also have to load a development split through the existing frozen-test refusal, keep stage A on the RGB detector first, and write checkpoints with the registry schema without replacing historical files.

None of that ran for this change.
