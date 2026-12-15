# v1.5 consolidated campaign

`v15_campaign_plan()` raises if it would train, promote, write a checkpoint, or name a winner. Building the plan does not construct AdamW.

- Model: `v15_large_config()`, Large, 23,450,241 parameters, `learning_mode=v1.5`.
- Official metric: 18-class source-space AP50 at 640 through `evaluation_decode_config`.
- Diagnostic decoder: `diagnostic_area_reserved_config`, reported separately.
- Data: live `airport-unified-v1.0.0`. Test and validation labels stay as they are. `source_balanced` applies the sequence cap, then repeats a minority-source frame that contains a class with fewer than 200 training boxes at most four times. It does not create labels.
- Initialization: scratch, or an explicit untrained shape-matched copy.
- Recipe: the table in `airportvisionnet-v1.5-optimization.md`.
- Update budget: 12,000. One campaign.
- Authorization: locked.

The command, when a later authorization exists, is the research trainer with `--learning-mode v1.5 --profile large --distance-frame reference --resolution 640 --batch-size 1 --accumulation 8 --sampler-policy source_balanced`. This document does not pass `--execute`.
