# Dataset distribution audit

The counts below come from the unified manifest at `backend/data/external/unified/airport-unified-v1.0.0/manifest.json`. The manifest was read and not rewritten. Frozen sequence `ground:02` was counted and was not loaded as a training or development image. The machine-readable copy is `docs/research/dataset-distribution-audit.json`.

Reproduce:

```powershell
cd backend
.\.venv\Scripts\python -m app.research.airportvisionnet.failure_audit
```

## Inventory

| Quantity | Value |
| --- | ---: |
| Files | 9764 |
| Stems | 5802 |
| Stems that appear in more than one split | 0 |
| SHA-256 values shared by two sources | 0 |
| Training images used by Experiment A | 6825 |
| Training representatives | 4126 |
| Training augmentation mates | 2699 |
| Validation representatives scored by Experiment A | 930 |
| Images marked detection-available with no verified box | 0 |
| Supervised class ids outside the 18-class head | 0 |
| Supervised boxes outside the source policy | 0 |

Images by source and split:

| Source | Train | Val | Test |
| --- | ---: | ---: | ---: |
| Airport Ground Operations | 6370 | 74 | 448 |
| Diploma-2 | 126 | 856 | 888 |
| Aircraft Turnaround | 339 | 535 | 128 |

The validation representatives that produced the Experiment A score are 45 ground, 350 diploma-2, and 535 turnaround. Training files are 6370 ground, 126 diploma-2, and 339 turnaround. Experiment A therefore optimized a ground-dominated loader and was scored on a turnaround-dominated validation set.

## Sequences

No stem crosses a split, and no image hash is shared by two sources. Large sequences:

| Sequence | Split | Files |
| --- | --- | ---: |
| ground:03 | train | 3320 |
| ground:05 | train | 2752 |
| ground:02 | test, frozen | 448 |
| ground:04 | train | 298 |
| ground:01 | val | 74 |
| diploma Ryanair turnaround video | val | 556 |
| diploma videoplayback | test | 486 |
| diploma videop | test | 189 |
| diploma Airberlin Zurich video | val | 162 |
| turnaround screenshots | val | 388 |
| turnaround Haneda video | train | 122 |
| turnaround Paris CdG video | train | 84 |

The sequence name `diploma:video:Ryanair-turnaround-Bratislava_mp4` also occurs on 36 aircraft-turnaround validation images. Those 36 hashes are disjoint from the 556 diploma-2 hashes. Same title, different pixels, same split. It is not train/test leakage.

Diploma stills are stored as their own short sequences, usually one to three augmentation copies. Those copies stay inside one split because the stem is the filename before `.rf.`. The representative rule is the minimum SHA-256 inside a source stem. It is not an original-identity claim. `originalsIdentified` remains 0.

## Class matrices

Verified boxes in the whole manifest, by source. A zero means that source has no verified box of that class. It does not mean the object is absent from the pictures.

| Class | Ground | Diploma-2 | Turnaround |
| --- | ---: | ---: | ---: |
| aircraft | 17774 | 2225 | 2746 |
| tug | 863 | 679 | 0 |
| connected-boarding-bridge | 0 | 0 | 640 |
| cargo-loading-equipment | 0 | 0 | 332 |
| connected-catering-truck | 0 | 0 | 240 |
| connected-pushback-tug | 0 | 0 | 481 |
| worker | 18644 | 0 | 0 |
| safety-vest | 12296 | 0 | 0 |
| cone | 4497 | 0 | 0 |
| baggage-truck | 0 | 763 | 0 |
| catering-truck | 0 | 291 | 0 |
| fuel-truck | 0 | 773 | 0 |
| ground-power-unit | 0 | 584 | 0 |
| jet-bridge | 0 | 646 | 0 |
| ramp-loader | 0 | 1190 | 0 |
| rolling-stairway | 0 | 530 | 0 |
| stairway | 0 | 757 | 0 |
| tank-hose | 0 | 255 | 0 |

Training boxes, counting every train file including augmentation mates, against validation-representative boxes:

| Class | Train boxes | Of which on mates | Val representatives |
| --- | ---: | ---: | ---: |
| aircraft | 16938 | 6491 | 1855 |
| tug | 700 | 292 | 109 |
| connected-boarding-bridge | 242 | 0 | 361 |
| cargo-loading-equipment | 174 | 0 | 127 |
| connected-catering-truck | 93 | 0 | 119 |
| connected-pushback-tug | 179 | 0 | 241 |
| worker | 15432 | 6348 | 491 |
| safety-vest | 10207 | 4192 | 344 |
| cone | 3394 | 1419 | 174 |
| baggage-truck | 14 | 8 | 85 |
| catering-truck | 21 | 12 | 70 |
| fuel-truck | 66 | 39 | 121 |
| ground-power-unit | 19 | 10 | 144 |
| jet-bridge | 29 | 16 | 76 |
| ramp-loader | 4 | 2 | 163 |
| rolling-stairway | 33 | 20 | 107 |
| stairway | 13 | 8 | 130 |
| tank-hose | 36 | 21 | 56 |

Worker, safety-vest, cone, and tug are present in training in large numbers. Their Experiment A AP50 of 0 is not explained by an empty training class. Ramp-loader, stairway, baggage-truck, ground-power-unit, catering-truck, and jet-bridge are the opposite case: the joint split put almost all of their boxes in validation or test. Four ramp-loader training boxes cannot support a generalization claim, whatever the architecture does.

Connected-equipment classes have no augmentation mates. Ground classes carry most of the duplicated boxes. Sampling every train file therefore over-weights aircraft, worker, vest, and cone relative to one-file-per-stem sampling.

## Object size at a 640 input

Small means letterboxed area under 32². Medium means under 96². The rest is large. Counts are over every verified box in the manifest, not only the training split.

| Class | Small | Medium | Large |
| --- | ---: | ---: | ---: |
| aircraft | 9188 | 3507 | 10050 |
| worker | 13731 | 4913 | 0 |
| safety-vest | 12259 | 37 | 0 |
| cone | 4497 | 0 | 0 |
| ground-power-unit | 553 | 31 | 0 |
| tank-hose | 230 | 25 | 0 |
| tug | 570 | 773 | 199 |

Detection features start at stride 8. Cone, vest, and most workers are smaller than two stride-8 cells. That is a localization difficulty. It is not an assignment hole: the checkpoint probe found 0 of 4773 validation boxes without a positive cell. See `docs/research/detection-architecture-audit.md`.

## Quarantine, ontology, and unannotated objects

| Quarantined label | Boxes | Class id |
| --- | ---: | --- |
| airport-ground-operations / ground support equipment | 12473 | null |
| diploma-2 / person | 2566 | null |

These rows stay ignore regions. Worker is not person. Safety-vest is not a person. Diploma person stays ambiguous because coverage was not established, even though the earlier geometry check found no invalid person box. Ground-support equipment stays quarantined and has no parent logit. No hierarchy was approved in this audit.

Class ids on verified boxes match the 18-class head, and every verified box belongs to the source policy in `SOURCE_SUPERVISED_DETECTION`. There is no contradictory id mapping inside the verified set.

The supervision rule is narrower than the pictures. On a ground image the loss treats aircraft, tug, worker, safety-vest, and cone as classes that can be positive or negative. A cone that is visible and unboxed becomes an objectness negative. The audit cannot prove those scenes are complete. On the same image, stairway and baggage-truck are not negatives, because that source does not claim to annotate them. A later section shows those unused logits are what the trained checkpoint emits.

Empty annotation files are not in the detection loader. `availableImagesWithNoVerifiedBox` is empty. Absence of a file from the loader is not the same thing as a verified empty scene.

## Proposed development fold

This fold is a proposal. It was not written into the manifest, and Experiment A was not retrained on it. `proposed_development_fold` keeps every `split == test` image and every `ground:02` image out. It holds out three whole sequences from the current train and val pool:

- `ground:04` (298 ground files, currently train)
- `turnaround:screenshots` (388 turnaround files, currently val)
- `diploma:video:Airberlin-A320-Turnaround-at-Zurich-Airport_mp4` (162 diploma-2 files, currently val)

Measured on the current manifest:

| Fold | Files | Stems | Ground | Diploma-2 | Turnaround |
| --- | ---: | ---: | ---: | ---: | ---: |
| Proposed train | 7452 | 4435 | 6146 | 820 | 486 |
| Proposed development val | 848 | 637 | 298 | 162 | 388 |

Shared stems between those two lists: 0. The unit test `test_proposed_fold_keeps_sequences_and_the_frozen_split_apart` checks the same rule on a fixture. Training for a later experiment should take one representative per stem and then `round_robin_by_source`, which is tested to visit diploma, ground, and turnaround once before it repeats ground.

This fold moves images that Experiment A used for validation into the proposed training pool, and it holds out `ground:04`, which Experiment A trained on. Scores on this fold are not comparable to the 930-image Experiment A number. The frozen test split stays unused.

## Decision

Dataset audit: GO as an account. The Experiment A loader: NO-GO as a generalization split. It is sequence-disjoint, and it is also source-skewed, mate-weighted, and nearly empty for several diploma vehicle classes. Quarantined person and ground-support-equipment labels stay out of training.
