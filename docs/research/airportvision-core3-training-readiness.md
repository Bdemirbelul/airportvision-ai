# Core3 training readiness

Decision: NO-GO.

Engineering checks that passed with this build:

- Integrity accepted: True.
- Parameter count remains 23424306.
- The three-class loader is the dataset opened when the trainer variant is core3.
- Unknown person and truck supervision produced no classification gradient in the synthetic path test.
- Historical checkpoints and the production detector were not modified.

Scientific blockers:

- Airport training person positives: 0. Airport training truck positives: 0.
- The admitted ASS camera landed entirely in validation, so it does not train those classes.
- That validation camera is one scene. It does not meet the multi-scene evaluation target.
- Silver remains 0. Fewer than 10,000 truck boxes is not the blocker. Missing airport training supervision is.

Pending human review: 30 images. Completed human review: 0.
