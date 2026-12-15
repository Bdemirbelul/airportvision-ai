# Core3 final training plan

This plan is stored and not executed.

- Initialization: fresh-core3. No three-class checkpoint exists. The 18-class classification tensor is a different width, and YOLO weights are not loaded. initialize() draws the documented foreground prior.
- Learning rate: 0.0001. 1e-5 belongs to the frozen recovery plan for an already trained run. This schedule is a fresh initialization, so the prepared rate is 1e-4 with a 500-update warmup. It was not selected by a search.
- Sampler length: 27472.
- Updates per epoch: 3434.
- Prepared update budget: 27472.
- Executes: False. Training authorized: False. Optimizer updates: 0.

Command, without `--authorize-training` and without `--execute`:

`python -m app.research.airportvisionnet.v1.train --plan --variant core3 --learning-mode v1.5 --profile large --resolution 640 --batch-size 1 --accumulation 8 --amp bf16 --seed 4101 --learning-rate 1e-4 --weight-decay 0.05 --warmup-steps 500 --sampler-policy class_balanced --epochs 8 --max-updates 27472 --validate-every 1000 --checkpoint-every 1000 --recovery-every 200`

Validation is planned every 1000 updates. Recovery checkpoints are planned every 200 updates and major checkpoints every 1000. None were written.
