# AirportVisionNet v1.0 — Readiness

Training is prohibited. The integration matrix is in `airportvisionnet-v1.0-execution-readiness.md`. Software integration on synthetic tensors is not empirical validation and not production approval.

| Level | Meaning here | Status |
| --- | --- | --- |
| Implemented architecture | The modules exist and the contracts are written down. | Yes, on `research/v1.0-architecture`. |
| Software correctness verified | Synthetic tests cover shapes, gradients without an optimizer step, splits, schedules, checkpoints, evaluators, and stream isolation. | Yes. 53 tests passed. The unit tests do not load the airport manifest. The separate audit did. |
| Ready for authorized training | The lock, the run plan, and `execute_training` exist. `--execute` was not passed. AdamW was not constructed. | The stage A campaign is written in `airportvisionnet-v1.0-first-training-campaign.md` and was not started. |
| Empirically validated | A training run and a held-out evaluation exist. | No. Synthetic VRAM at 640 was measured. No AP or mIoU was measured. |
| Production approved | The production detector and the production analysis job use these weights. | No. `promote_to_production` raises. |

RGB parameter counts are unchanged: Base 14,358,116, Large 23,449,904, XL 40,880,624.

The complete configuration adds a width-64 depth-2 segmentation decoder, a nine-channel evidence adapter with sine and cosine angles, and temporal fusion: Base 14,955,189, Large 24,168,385, XL 41,740,993. Those counts are instantiations.

The research API exposes `/api/research/v1/fixture`, `/api/research/v1/readiness`, and `/api/research/v1/architecture`. The fixture kind is `synthetic-fixture`. Architecture readiness is `architecture-only`, and `training_authorized` is false. The overview card repeats that disclaimer and has no control that sets the authorization environment variable.

## What an authorized run would still have to add

The owner would have to pass `--authorize-training` together with `--execute`. That is the path that builds AdamW, loads the training split, and writes a registry checkpoint. The prepared command is in `airportvisionnet-v1.0-first-training-campaign.md`.

That command was not run.
