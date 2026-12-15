# Expansion campaign

AirportVisionNet v1.5 Large stayed frozen at 23,450,241 parameters. No training step ran. Accepted training boxes did not change. `airport-unified-v2.0.0` was not created.

The preferred targets (25,000–30,000 eligible training images and about 98,000 accepted boxes) were not reached. The blocker is human review plus media that is not legally downloadable, not a missing script.

## What was acquired

Wikimedia Commons was queried through `https://commons.wikimedia.org/w/api.php`. Nine category titles existed and were downloaded. Three candidate titles did not exist: `Self-propelled_passenger_stairs`, `Airport_fuel_trucks`, `Baggage_tractors`. `Aircraft_stairs` exists and contributed no file that passed the license, size, and download filters. A later title search found `Aircraft_fuel_tankers`, `Aircraft_fueling`, and `Baggage_trucks`. Fuel photographs were recovered from files already on disk. `Baggage_trucks` was not confirmed by the batched title query before rate limiting, and it was not downloaded as its own category.

| Counter | Count |
|---|---:|
| Commons files decoded | 111 |
| Commercial-eligible files | 107 |
| Research-only files | 0 |
| Quarantined after average-hash collision with locked val or test | 4 |
| Exact SHA-256 overlap with the unified manifest | 0 |
| Files sent to the proposal queue | 107 |
| Provisional boxes on those files, plus the earlier 40-image queue | 1,555 |
| Human-verified boxes | 0 |
| Accepted new training boxes | 0 |

Downloads use a 960-pixel Commons thumbnail when one is offered. The registry width and height are the original file dimensions. Image bytes stay in `backend/data/external/sources/wikimedia-commons/`, which is gitignored. Attribution, license, and source URL are in `airportvisionnet-commons-registry.json`.

Several recovered titles are consecutive frames of one aircraft (`Aero Dili` 04 and 05, two `Doll, PEW 2024` frames, two `AirAsia` frames, two `4X-AKA` fueling frames, two `LFST` frames, three Kristiansand tarmac views). Those files are not independent scenes. Raw file count and scene count are different, and this campaign did not score the 111 files as 111 scenes.

None of the new files are fixed-camera airport surveillance. They are licensed photographs.

## Sources that stayed blocked

| Source | Result |
|---|---|
| AAD-Dataset (Sensors 2025, PMC11946845) | Not downloaded. The data-availability statement says the data are contained in the article. No public image archive was found. |
| AIT Apron (`wilddash.cc/aprondataset`) | Registration is complete. Download approval is still pending. The licence is non-commercial. Access was not bypassed. |
| Nagano | Still quarantined. Webcam rights are unresolved. |
| Turnaround 9,740-image export | Still excluded. Earlier perceptual overlap with `aircraft-turnaround` was not reopened. |
| NASA AeroConf | Still quarantined. Labels are automatic. |

## Annotation

Grounding DINO, Florence-2, and SAM 2 each ran on CUDA in float16, one model at a time, on the Commons files that were not hash-quarantined. Every box has `verified: false` and `origin: detector`. Agreement counts on the full queue are single-model, conflict, or the two earlier propagated seeds. Agreement is not a reviewed label.

No independent human reference set exists for these proposals, so per-class precision, recall, and IoU against a reference were not measured. That is a benchmark limitation, not a score.

Florence-2 reported three tied weights as missing (`lm_head`, encoder `embed_tokens`, decoder `embed_tokens`). The existing tie in `assist.py` ran, and Florence returned boxes. Those weights were not trained.

`ramp-loader` has 2 provisional boxes. Belt-loader photographs are not ramp-loader labels. `tank-hose` and every `connected-*` class have 0 provisional boxes. Connection was not inferred when aircraft contact was not visible.

## Accepted inventory, before and after

Accepted boxes are the eligible training rows in `airport-unified-v1.0.0` (`detection_supervision = available`). The after column equals the before column. Provisional boxes are not accepted.

Eligible training images: 6,825. Sources: `airport-ground-operations` 6,370, `aircraft-turnaround` 339, `diploma-2` 116. Object sizes are source pixels. A side shorter than 2 pixels is unusable and is not evidence of small-object coverage.

| Class | Accepted | Images | Sequences | Accepted source boxes | Small 2–32 px | Unusable <2 px | Minimum deficit | Preferred deficit | Provisional |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| aircraft | 16,938 | 6,800 | 54 | ground 15,626; diploma 144; turnaround 1,168 | 5,614 | 2,385 | 0 | 8,062 | 173 |
| tug | 700 | 201 | 7 | ground 692; diploma 8 | 464 | 70 | 1,300 | 3,300 | 166 |
| connected-boarding-bridge | 242 | 196 | 8 | turnaround 242 | 26 | 0 | 758 | 1,758 | 0 |
| cargo-loading-equipment | 174 | 140 | 7 | turnaround 174 | 9 | 0 | 826 | 1,826 | 127 |
| connected-catering-truck | 93 | 79 | 11 | turnaround 93 | 4 | 0 | 907 | 1,907 | 0 |
| connected-pushback-tug | 179 | 163 | 5 | turnaround 179 | 42 | 0 | 821 | 1,821 | 0 |
| worker | 15,432 | 5,835 | 3 | ground 15,432 | 15,128 | 121 | 0 | 4,568 | 130 |
| safety-vest | 10,207 | 4,388 | 3 | ground 10,207 | 10,191 | 13 | 0 | 4,793 | 112 |
| cone | 3,394 | 1,282 | 1 | ground 3,394 | 3,390 | 4 | 1,606 | 4,606 | 159 |
| baggage-truck | 14 | 14 | 6 | diploma 14 | 0 | 0 | 986 | 1,986 | 200 |
| catering-truck | 21 | 21 | 9 | diploma 21 | 0 | 0 | 979 | 1,979 | 96 |
| fuel-truck | 66 | 66 | 27 | diploma 66 | 0 | 0 | 934 | 1,934 | 83 |
| ground-power-unit | 19 | 19 | 9 | diploma 19 | 11 | 0 | 981 | 1,981 | 77 |
| jet-bridge | 29 | 28 | 12 | diploma 29 | 0 | 0 | 971 | 1,971 | 127 |
| ramp-loader | 4 | 4 | 2 | diploma 4 | 0 | 0 | 996 | 1,996 | 2 |
| rolling-stairway | 33 | 33 | 13 | diploma 33 | 0 | 0 | 967 | 1,967 | 87 |
| stairway | 13 | 10 | 4 | diploma 13 | 0 | 0 | 987 | 1,987 | 16 |
| tank-hose | 36 | 33 | 14 | diploma 36 | 21 | 0 | 964 | 1,964 | 0 |

Accepted boxes sum to 47,594. Of those, 2,593 have a side under 2 source pixels. The 13 equipment classes other than aircraft, worker, safety-vest, cone, and tug still total 923 accepted boxes. Their combined minimum deficit is 12,077 and their combined preferred deficit is 25,077. None of the provisional boxes close those deficits.

Surveillance-compatible coverage of the new files is 0. The new files are photographs. The locked validation distribution is still Diploma and Turnaround, and this campaign did not add fixed-camera surveillance frames.

## Leakage

All 111 Commons files were compared with all 9,764 unified images. SHA-256 overlap was 0. Minimum average-hash Hamming distance was 0, in 20 pairs. Pages `204804230`, `146202780`, and `21626736` matched locked validation or test frames at distance 0. Page `32516869` appeared in the stored distance-2 sample against many test frames. That sample stores 30 pairs and is not a complete distance-2 search. All four pages were removed from the proposal queue. They were not visually confirmed as the same photograph. Average-hash distance is not proof of a copy. The files stay on disk with bucket `excluded-leakage`.

## Future training budget

This budget does not train. Current eligible images: 6,825. Effective batch size in the frozen plan: 8. One epoch is 854 updates. Eight epochs are 6,832 updates. The existing unauthorized plan's 12,000 updates are a different budget. If 25,000 eligible images were later admitted, one epoch would be 3,125 updates. Details are in `airportvisionnet-future-training-config.json`. Optimizer updates this campaign: 0.

Validation milestones for a future authorized run: official 18-class AP50, AP50–95, per-class AP50, precision, recall, false positives per image, small-object recall, candidate coverage, ranking quality, top-k loss, and NMS loss.

## Decisions

| Decision | Result |
|---|---|
| Architecture | FROZEN |
| Parameter count | 23,450,241 |
| External acquisition | PARTIAL |
| Annotation quality | NO-GO |
| Minimum class coverage | NO-GO |
| Preferred class coverage | NO-GO |
| Domain diversity | NO-GO |
| Small-object coverage | NO-GO |
| Leakage prevention | GO |
| Dataset v2.0.0 | NOT CREATED |
| Consolidated training readiness | NO-GO |
| Training authorization | LOCKED |
| Production promotion | NO-GO |
| AP50 ≥ 0.50 | NOT YET VALIDATED |

Leakage prevention is GO for this batch because exact file hashes did not overlap and the average-hash collisions that were found were quarantined. It is not a claim that every similar frame in the world was found. Coverage, quality, domain, and small-object decisions are NO-GO because no new box was accepted.
