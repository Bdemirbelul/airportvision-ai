# Airport scene intelligence: proposed methods and evaluation

Specification version `0.1.0-proposed`. The formulas in this document are implemented and checked on synthetic points. They are not a validated result on airport video. No accuracy, ground speed, or runway number is reported here.

The production detector, ByteTrack, activity rules, homography estimator, Dataset Studio, and AVSS mask importer are unchanged. The research package reads their outputs or stands beside them. It does not replace an API response.

## Module boundaries

| Module | Responsibility | This sprint |
| --- | --- | --- |
| Scene perception and segmentation | Pixels and polygons become objects and semantic regions | Pass-through. The caller supplies regions. LabelMe polygons can be indexed for a later training set. |
| Camera motion and geometric calibration | Image-to-image homography and its quality numbers | Pass-through. A homography is used only when the caller marks it `estimated`. The existing RANSAC estimator is not reimplemented. |
| Optical flow and background motion | Residual object motion after camera motion | Implemented as camera-compensated image velocity. |
| Temporal features | A local track's steps, consistency, and zone | Implemented from boxes the caller already has. |
| Activity inference | Fuse evidence channels and abstain when evidence is incomplete | Implemented as a weighted score. Hypothesis definitions are supplied by the caller. |
| Reliability and explainability | Calibration quality, uncertainty, and reasons | Implemented from supplied homography quality numbers. |
| Benchmarks and ablations | Freeze a method, seed, and parameter set | Experiment records and the plan below. No scores are filled in. |

Interfaces live in `backend/app/research/interfaces.py`. `ResearchPipeline` implements them. `observe` returns the frame it was given. `estimate` returns the camera record already stored on the current frame. Neither method invents regions or a homography.

## Data structures

`FrameObservation` is one frame: index, timestamp, width, height, optional image path and sequence id, objects, semantic regions, and a `CameraMotion`. An object has a label, an optional box or polygon, an optional confidence, a source (`detector`, `tracker`, `annotation`, or `unspecified`), and an optional local id. A missing local id means the object is not a track. Detector confidence stays an observation.

`CameraMotion` holds a 3×3 image homography and, when known, inlier ratio, RMS residual in pixels, condition number, and support span. Status is `unavailable`, `estimated`, or `invalid`. A matrix does not mean meters.

`TemporalEvidence` is one local track: compensated steps, motion consistency, a zone label, calibration reliability, uncertainty, an abstention flag, and reasons. `local_track_id` exists only inside that series. The activity decision is a separate object. On abstention its activity field is empty.

## Proposed formulas

Shared defaults are `FormulaParameters` in `backend/app/research/formulas.py`. An experiment must store the values it used. Changing a default makes a new experiment.

| Parameter | Default | Role |
| --- | --- | --- |
| `min_steps` | 3 | Usable velocities required before consistency is defined |
| `speed_epsilon_px_s` | 1e-6 | Speeds at or below this are ignored |
| `cv_ref` | 0.25 | Speed coefficient of variation that starts the penalty |
| `cv_scale` | 0.5 | Penalty width |
| `conflict_weight` | 1 | Multiplier on conflict |
| `activity_threshold` | 0.6 | Minimum winning score |
| `rho_ref_px` | 5 | RMS scale in pixels |
| `condition_ref` | 2 | Condition-number scale |
| `span_min` | 0.2 | Support span that reaches full credit |
| `area_epsilon` | 1e-6 | Polygons at or below this area are ignored |
| `homography_epsilon` | 1e-12 | Denominator treated as zero |

`cv_ref`, `cv_scale`, `activity_threshold`, `rho_ref_px`, `condition_ref`, and `span_min` are untuned. They are not fitted to AVSS.

### Camera-compensated object motion

Inputs: previous image point \(p_{t-1}\), current image point \(p_t\), homography \(H\) mapping the previous image into the current image, \(\Delta t\) in seconds, and frame width and height.

Raw velocity, defined only for finite points and \(\Delta t > 0\):

\[
v_{\text{raw}} = (p_t - p_{t-1}) / \Delta t
\]

Mapped point \(\pi(Hp_{t-1})\) is the usual perspective division. Compensated velocity:

\[
v = (p_t - \pi(Hp_{t-1})) / \Delta t
\]

The reported normalized speed is \(\|v\| / \sqrt{W^2+H^2}\), in diagonal-lengths per second.

Outputs: status `compensated`, `uncompensated`, or `invalid`; raw velocity; compensated velocity; normalized speed; a reason string.

Assumptions: one homography describes the background between the two frames, and the supplied point is the point being tracked. In the pipeline the motion point is the box center. A box center is not a ground-contact point. The unit is pixels per second. World speed is outside this formula.

Normalization: divide the compensated speed by the image diagonal. Width or height below 1 leaves the normalized speed empty and keeps the pixel velocity.

Edge cases:

- No homography, or status other than `estimated`: status `uncompensated`, raw velocity kept, compensated velocity empty.
- \(\Delta t \le 0\), a non-finite point, a non-finite matrix, or a denominator within `homography_epsilon`: status `invalid`. Raw velocity is kept when the points and \(\Delta t\) were valid and only the mapping failed.
- The pipeline refuses consistency for a track when any step is not `compensated`.

Evaluation, once real homographies exist: on a clip with a surveyed static background, residual speed of background points should fall when compensation is applied, and a synthetic translation of known size should be removed up to the estimator's residual. The synthetic tests check the second case for a hand-built matrix. They do not estimate \(H\) from images.

### Motion consistency

Inputs: velocities in pixels per second. `None` and speeds at or below `speed_epsilon_px_s` are dropped.

For \(n \ge\) `min_steps` usable vectors, with unit vectors \(u_i\) and speeds \(s_i\):

\[
R = \left\| \sum_i u_i \right\| / n, \qquad
\mathrm{CV} = \sqrt{\frac{1}{n}\sum_i (s_i - \bar s)^2}\ /\ \bar s
\]

\[
\text{consistency} = \mathrm{clamp}\left(R \exp\left(-\max(0, \mathrm{CV}-\mathrm{cv\_ref})/\mathrm{cv\_scale}\right), 0, 1\right)
\]

The variance divides by \(n\), the population form. \(R\) is in \([0,1]\) for exact arithmetic.

Outputs: consistency, \(R\), CV, and a reason. Fewer than `min_steps` usable vectors returns empty consistency.

Assumptions: the velocities are already in one image frame. The pipeline feeds compensated velocities only. A steady direction with a large speed change is penalized. The penalty constants are not learned.

Edge cases: all-zero motion has no direction, so it abstains. `cv_scale` below or equal to zero returns empty consistency. CV is zero when the mean speed is zero; that branch is not reached while the epsilon test is in front of it.

Evaluation: constant synthetic velocities score 1, opposing velocities score 0, and a short series abstains. On labeled tracks later, consistency can be compared with human judgments of erratic versus steady motion. That comparison has not been run.

### Scene-zone association

Inputs: an image point and polygons with labels. Area is the absolute shoelace area. A polygon with area at or below `area_epsilon` is ignored. Containment is the even-odd rule.

Output: the label of the smallest-area polygon that contains the point, or empty when none do, or empty when two different labels tie on area.

Assumptions: labels are annotator strings. They are not a map of a particular airport and they are not runway numbers. The pipeline anchor is the bottom-center of the box, the same anchor the existing activity features use. The track zone is the majority label across steps. A tie of counts leaves the track zone empty.

Edge cases: a non-finite point abstains. A point exactly on an edge is not a guaranteed hit, so evaluation points should be interior. A collinear triangle has zero area and is ignored.

Evaluation: synthetic containment, including a small polygon inside a large one and an equal-area tie. Later, agreement with a human point-in-zone check on held-out frames. The current polygons can be the candidate regions only after the label-normalization map below is fixed.

### Evidence-based activity confidence

Inputs: named hypotheses. Each has terms. A term has support in \([0,1]\) or empty, conflict in \([0,1]\), a non-negative weight, and a required flag.

For a hypothesis whose required supports are all present and whose weights sum to \(W > 0\):

\[
S = \sum_i w_i e_i / W, \qquad C = \sum_i w_i c_i / W
\]

\[
\kappa = \mathrm{clamp}(S - \lambda C,\ 0,\ 1)
\]

Empty optional support enters \(S\) as zero. Empty required support drops the hypothesis. \(\lambda\) is `conflict_weight`.

The decision takes the highest \(\kappa\). It abstains when no hypothesis was supplied, every hypothesis is incomplete, two different names share the best score, or the best score is below `activity_threshold`. The activity field stays empty. Conflict is not reassigned to another class.

Assumptions: the caller defines the hypotheses and fills the channels. This sprint does not encode parked, taxi, takeoff, or landing. The existing `RuleActivityClassifier` remains the baseline and still uses image-plane speeds in frame-widths per second. A hypothesis that needs object motion must mark compensation required. A hypothesis that claims world-frame motion must mark calibration reliability required. The score is not a calibrated probability.

Edge cases: zero total weight abstains. A score of 0.5 with the default threshold abstains even though the hypothesis itself has a number.

Evaluation: synthetic channels with a missing required term, a conflict that cancels support, a tie, and a score under the threshold. Later, agreement with activity intervals on the frames where the method does not abstain, with the abstention rate reported beside that agreement. Abstention is not counted as a class.

### Calibration reliability

Inputs, all required: inlier ratio \(r\), RMS residual \(\rho\) in pixels, condition number \(\kappa \ge 1\), and support span \(s\).

\[
\rho\text{-term} = \exp(-\rho / \rho_{\text{ref}})
\]

\[
\kappa\text{-term} = 1 / (1 + \log_{10}(\kappa) / \kappa_{\text{ref}})
\]

\[
s\text{-term} = \min(1,\ s / s_{\min})
\]

\[
\text{reliability} = \mathrm{clamp}(r \cdot \rho\text{-term} \cdot \kappa\text{-term} \cdot s\text{-term},\ 0,\ 1)
\]

Any missing or non-finite input, or a condition number below 1, returns empty reliability. The pipeline then sets uncertainty empty as well. When reliability exists, uncertainty is \(1 - \text{reliability}\). That complement is not a calibrated probability and it is not a ground-distance error.

Assumptions: the four numbers come from an estimator such as the existing RANSAC homography. This function does not run that estimator. The schema bounds inlier ratio and span to \([0,1]\) and RMS to be non-negative.

Edge cases: a perfect synthetic input \((r,\rho,\kappa,s) = (1,0,1,1)\) scores 1. A large residual drives the score down. One missing field abstains, including when the other three look strong.

Evaluation: synthetic combinations of the four numbers. Later, reliability can be compared with reprojection error on surveyed image-to-map pairs. Those pairs are not in the LabelMe files.

### Abstention

Abstention is the shared rule, not a separate score. The implemented reasons are:

- fewer than `min_steps` usable velocities
- compensation unavailable on at least one step of a track
- a required evidence channel is missing
- no hypothesis was supplied, every hypothesis is incomplete, two hypotheses tie, or the best score is below the threshold
- calibration inputs are missing, so a world-frame claim has no reliability

An abstention stores the reason and leaves the activity empty. It does not substitute "parked" or any other label.

## Baseline and proposed experiment

Two method ids are accepted by `ExperimentConfig`.

`baseline-temporal-rules` calls `run_baseline`, which returns `extract_motions` unchanged, and then the existing `RuleActivityClassifier`. The record lists no proposed formula id. Speeds stay in frame-widths per second.

`proposed-evidence` builds `FrameObservation` values, requires an estimated homography before compensated motion is used, and calls `decide_activity` on caller-supplied hypotheses. The record lists the formula ids it actually used.

Each record stores the experiment id, method, seed, parameter map, dataset ids, formula ids, notes, specification version, creation time, optional git revision, and a SHA-256 of the config. `measured` is false. The statement in the file says the record is not a measured accuracy. Records are written under a caller-chosen directory. `backend/data/research-experiments/` is gitignored except for the placeholder.

Ablations to record as separate experiment ids, on the same frames and the same seed:

1. Baseline rules.
2. Proposed evidence with homography, zone, and consistency.
3. Proposed evidence with homography withheld. Motion hypotheses that require compensation must abstain.
4. Proposed evidence with regions withheld.
5. Proposed evidence with consistency withheld.
6. The same proposed run at more than one `activity_threshold`, each threshold stored in that record.

Metrics to compute only after activity intervals exist: agreement on frames where the method accepts a label, abstention rate, and a confusion table restricted to accepted decisions. An abstention is not filled with a class before scoring. The comparison is baseline against proposed on the same frames. Those cells are empty now.

## Ground truth still required for activity evaluation

The LabelMe subset has object and region polygons. It has no activity intervals and no persistent track ids. Activity evaluation needs a new file, kept separate from the LabelMe JSON and from the YOLO box files.

Proposed interval file, one record per annotation:

- `sequence_id`: the folder name (`001`, `002`, `003`, `004`, `006`), not the filename prefix
- `frame_start`, `frame_end`, and the frames-per-second value read from the video
- `label` from a closed set chosen before annotation starts
- `annotator_id`
- optional `local_track_id` only when a person assigns it
- `notes`

A workable closed set to decide before the first session is: parked, taxi, takeoff, landing, other, unknown. That list is a protocol choice, not a result.

Two annotators label the same clips. A disagreement stays `unknown`. It is not resolved by a vote inside the scorer. The polygon label `plane` is not an activity. `group_id` cannot be copied into a track id, because every shape in this subset has `group_id` null.

Zone evaluation can reuse polygons after an operator-approved label map. Calibration evaluation needs surveyed image-to-map point pairs. The polygon whose text is `Runway` or `runway` is a region label in the annotation, not a runway number and not a surveyed map.

## Local annotation inventory

Counted on this machine with:

```powershell
cd backend
.\.venv\Scripts\python -m app.cli.research_data inspect-labelme `
  --root "C:\Users\bdemi\OneDrive\Masaüstü\001" `
  --root "C:\Users\bdemi\OneDrive\Masaüstü\002" `
  --root "C:\Users\bdemi\OneDrive\Masaüstü\003" `
  --root "C:\Users\bdemi\OneDrive\Masaüstü\004" `
  --root "C:\Users\bdemi\OneDrive\Masaüstü\006"
```

These are annotation frequencies, not detector accuracy. Every JSON/JPEG pair matched. Every shape is a polygon. No file had an activity key. Image size was present on every file. `group_id` was present on zero shapes.

| Folder | Frames | Image size | Filename prefix |
| --- | ---: | --- | --- |
| 001 | 755 | 1920×1080 | 179 |
| 002 | 735 | 1920×1080 | 002 |
| 003 | 199 | 1440×1080 | 004 |
| 004 | 239 | 1440×1080 | 013 |
| 006 | 668 | 1920×1080 | 063 |

Total: 2,596 frames. Folders `001`, `003`, `004`, and `006` use a filename prefix that differs from the folder name. A future split must keep the folder as the sequence id. The files were not renamed.

Labels as written, summed across folders: plane 16873, lawn 6437, Lawn 5145, landmark 4694, Pole 4410, Landmark 4410, car 4141, pole 3573, person 2926, signs 2871, background 2596, Airport terminal 2205, apron 1861, sky 1841, runway 1831, liaison road 1193, boarding bridge 956, tractor 832, Liaison road 735, Apron 735, Runway 735, boarding bridge car 735, security post 398, other car 376, airport terminal 239, Boarding bridge car 221, container 199, Other Car 105, bus 21.

Case differs inside what a reader would treat as one name: lawn/Lawn, landmark/Landmark, pole/Pole, apron/Apron, runway/Runway, liaison road/Liaison road, airport terminal/Airport terminal, boarding bridge car/Boarding bridge car, other car/Other Car. The inspector keeps those rows separate. A case-folded reading is only a hint. It is not an approved class map. Adding the apron rows gives 2,596, the same as the frame count; that is a count of strings, not a checked zone model.

`write_segmentation_index` writes one JSON line per frame with the polygon points, sequence id, image name, width, and height. `track_id` and `activity` are null. `suitable_for_training` is false. The command does not rasterize, does not write YOLO boxes, and does not modify the source files. The index was not generated into the repository.

Gaps before a segmentation trainer or an activity scorer can be scored:

- No approved map from the written labels onto class ids.
- No license decision for this subset. The public AVSS page still does not settle training use.
- No sequence-level split.
- No persistent tracks.
- No activity intervals.
- No surveyed calibration points.
- Folder name and filename prefix disagree on four sequences.
- `aircraft-v1` is a different detection set and is left untouched.

## Tests

`backend/tests/test_research_foundation.py` checks:

- a known translation is removed from compensated velocity while raw velocity is kept
- a singular homography, a non-positive \(\Delta t\), and a missing homography take the specified branch
- steady, opposing, varying, short, and stopped synthetic velocities
- smallest polygon, outside point, equal-area tie, and a degenerate polygon
- activity abstention on missing evidence, conflict, a tie, and a score below the threshold
- calibration reliability on a complete input, a poor input, and a missing RMS
- `run_baseline` matches `extract_motions`, including an image-plane speed of 10 pixels per second for a 10-pixel step, and a second call is unchanged after proposed evidence is built
- a pipeline with an identity homography reports consistency 1 and still abstains when no hypothesis is attached
- an experiment file round-trips with `measured` false
- a synthetic LabelMe folder keeps case variants, reports a null `group_id`, and writes `suitable_for_training: false`

The full backend suite completed with exit code 0: 131 passed. That run includes the existing detection, studio, and AVSS tests. It does not measure the formulas on the 2,596 frames.

## Sprint 4.1

1. Write an operator-reviewed label map from the case variants above to one id per class. Keep `suitable_for_training` false until that file exists.
2. Rasterize the segmentation index with that map into masks. Keep the sequence id equal to the folder name. Do not write the result into `aircraft-v1`, and do not mix it with activity intervals.
3. Estimate a homography from background correspondences or optical flow. Store inlier ratio, RMS, condition number, and span on `CameraMotion`, then call `calibration_reliability`. Leave world-frame claims empty when reliability is empty.
4. Add an offline runner that sends the same tracks through `run_baseline` plus `RuleActivityClassifier` and through `evidence_from_frames`, and writes both outputs with an `ExperimentRecord`. Leave API responses unchanged.
5. Add the activity-interval file format from the ground-truth section and annotate one short clip with two people.
6. Record the six ablations. Leave agreement cells empty until those intervals exist.
7. Keep pixels per second and diagonal-lengths per second as the motion units. A polygon labeled runway stays a region label.

## Sprint 4.1A segmentation dataset

The preparation code is `backend/app/research/segmentation/`. It does not train, and it does not write into `aircraft-v1` or the detection label store.

The candidate map `maps/semantic-classes-0.1.0.json` has 20 proposed classes. Ids are AirportVision research ids. `officialAvssClassIds` is false, `verified` is false, and `trainingUse` is unresolved. Nine case groups are proposed aliases, including lawn/Lawn and runway/Runway. Three name pairs were not merged: car / other car, car / boarding bridge car, and boarding bridge / boarding bridge car.

Masks are single-channel `uint8`. Unpainted pixels and unmapped labels use ignore index 255. The explicit polygon label `background` is its own class, id 2, and is distinct from that ignore index. Coordinates round halves away from zero. A polygon with fewer than three points, zero area, a non-finite coordinate, or a self-intersection is not painted.

File order is not the overlap rule. In these folders `plane` is often the first shape, and a later `apron` or `lawn` polygon contains plane centroids. The default policy `smaller-wins` paints the smaller polygon over the larger one and sets an equal-area conflict to the ignore index. `later-wins` and `ignore-different` exist for comparison. `later-wins` would cover those planes. The policy status is proposed.

Seed 4101 keeps each folder in one split: train is 001, 002, and 003 (1,689 frames), val is 006 (668), and test is 004 (239). `groupsConfirmed` is false, so the split is not usable for a published score. Filename prefixes 179, 004, 013, and 063 are not treated as extra cameras.

Validation of all 2,596 frames, using the proposed aliases, found 0 size mismatches, 0 unreadable files, 0 unknown labels, and 0 mask-value errors. All 270 rejected polygons are self-intersections, including a 165-point `plane` outline in `001/179_0072.json`. 3,668 polygons extend outside the image and are clipped. Those counts are geometry checks, not model accuracy.

The provisional export wrote 2,596 single-channel masks under `backend/data/segmentation-datasets/avss-seg-0.1.0`. None were skipped. The sample manifest SHA-256 is `81a9bbd5a0cfb708baae21d90ec0076df88876e2634263ebeb89abf7818d5d23`. `measuredAccuracy` is null.

The PyTorch dataset returns image `float32` CHW in 0..1 and mask `int64` HW. It raises while `trainingBlocked` is true unless `inspection_only=True`. That flag only allows inspection.

Blockers before a baseline or an AirportVision-Seg training run:

- An operator has not verified the class map.
- `trainingUse` is unresolved, and the license and usage terms are empty.
- The synonym conflicts above are still open.
- The sequence groups are not confirmed, and the split sizes are uneven because folders stay whole.
- No accuracy has been measured.

## Sprint 4.1B ground-truth QA

The QA command is `python -m app.cli.segmentation_dataset readiness`. It writes reports and preview crops. It does not modify source JSON, the exported masks, `verified`, or `trainingUse`.

Repair uses Shapely `make_valid`. A candidate is accepted only when the disagreeing fraction is at most 0.15 and the repaired area is between half and 1.5 times the shoelace area. Disagreeing pixels are ignore index 255. Holes stay unpainted. A rejected or ambiguous aircraft region is not painted as background. The current masks still omit the 270 self-intersections; the previews are candidates for a later export.

On the 2,596-frame subset the audit found:

- 270 self-intersections, all `accepted-candidate`. By class: plane 183, person 44, boarding bridge car 43. By sequence: 001 has 107, 002 has 2, 004 has 1, 006 has 160. By severity: mild 228, moderate 35, severe 7. The severe rows are plane outlines with 12 crossings and 12 holes; their disagree fraction is about 0.0007.
- Shoelace size bins: under 1,000 px² 42, 1,000–9,999 px² 5, 10,000–99,999 px² 119, 100,000 px² or more 104.
- Agreeing repaired pixels 30,888,616. Disagreeing ignore pixels 16,678. Source files were not modified.
- 3,668 out-of-frame polygons, all `harmless-clip`. Maximum excursion is under 1 pixel. Six rings have just over 2% of their area outside the frame and still fall under the thin-clip rule because the excursion is 0.63 px. Outside area sums to 578,344.8. No malformed ring was found.
- Cross-split 9×8 dHash over 2,596 readable frames found 0 pairs at Hamming distance 6 or less. The closest cross-split distance is 13. `camerasConfirmed` is false.
- Readiness is BLOCK. Mapping is unverified, `trainingUse` is unresolved, and sequence groups are unconfirmed. Checksums, mask integrity, RGB/mask alignment, and ignore index 255 pass. Class coverage warns: test is missing boarding bridge car, bus, car, container, person, security post, and signs; train is missing boarding bridge; val is missing airport terminal, boarding bridge, bus, container, landmark, liaison road, other car, runway, and security post.
- `dataset.json` remains `mappingVerified` false, `trainingUse` unresolved, `trainingBlocked` true, `groupsConfirmed` false, and `measuredAccuracy` null.

The mapping review has 29 written-label rows. Proposed ids are unchanged research ids. `car` is 6, `other car` is 11, `boarding bridge` is 3, and `boarding bridge car` is 4. Every row has `verified` false and `officialAvssClassId` null.

## Sprint 4.1C experiment preparation

`docs/mapping-approval.html` lists the 20 proposed classes and all 29 raw labels. The page can download a local decision file. That file is forced to `verified: false`, `officialAvssClassIds: false`, and `trainingUse: unresolved`. Nothing in the page writes the mapping.

`apply-repairs` paints only rows with `approved: true` after `reviewed: true` and an operator note. Disagreeing pixels stay ignore index 255. Pixels already labeled by another valid polygon are left in place and counted as preserved. Source JSON is checked after every file. The command refuses dataset ids `aircraft-v1` and `avss-seg-0.1.0`, and it refuses a non-empty destination. No repair row is approved, so no new mask version was created. The 270 candidates remain unpainted in `avss-seg-0.1.0`.

Contact sheets for all 7 severe repairs, the moderate repairs, and one mild example of each mild class are under `backend/data/segmentation-datasets/avss-seg-0.1.0/qa/contact-sheets/`. All 35 moderate repairs are `plane`. Mild repairs are plane, person, and boarding bridge car.

Sampled ORB and dHash, three frames per folder, found no cross-folder homography. Median ORB inliers across folders are 0 to 6. The smallest sampled dHash distance is 18, between 003 and 006. Within-folder matches are much stronger on 001, 003, 004, and 006. `camerasConfirmed` is false. This sample does not prove the folders are different cameras.

Label coverage across the 20 whole-folder assignments has a minimum of 15 missing class-cells. Four assignments tie. The provisional choice keeps every folder whole and gives validation the larger tied folder: train 001+004+006 (1,662), val 002 (735), test 003 (199). Train still lacks bus, container, and security post, which are written in 003. The seed-4101 split misses 17 class-cells by the same label count. `groupsConfirmed` remains false.

Training entry points are `backend/app/cli/segmentation_train.py` and the configs in `backend/app/research/segmentation/configs/`. `baseline` is FCN-ResNet50 with an ImageNet backbone only after the dataset gate opens. `avseg` is a small encoder-decoder with cross-entropy and soft Dice. `avseg-boundary` adds boundary weight. Ignore index 255 is excluded from the loss and from mIoU and Dice. The commands refuse the current AVSS header. `--smoke` uses a temporary synthetic set and writes `benchmarkClaimed: false` and `measuredAccuracy: null`.

Exact blockers before a real run:

- Approve the 29-row mapping, including the case variants and the four names kept separate.
- Record a source license and set `trainingUse` to `allowed` only from that source.
- Confirm whether the five folders are independent cameras. The sampled matcher did not find overlap, and it also did not confirm independence.
- Approve the provisional split, or choose another of the four minimum-missing assignments.
- Review the 270 repair candidates and apply only the approved rows into a new dataset id.

## Sprint 7 scene intelligence

Specification `0.2.0-scene`. The 0.1 formulas are still used. Camera motion is no longer a pass-through when frames are available. Activity hypotheses for parked, taxiing, takeoff, and landing are encoded. Sprint 7 reported `scene-intelligence-1`. Sprint 7.1 keeps those hypotheses and moves the production report to `scene-intelligence-1.1`. `RuleActivityClassifier` remains ablation A and is not replaced.

Code:

| Piece | Location |
| --- | --- |
| Compensated motion, consistency, zone association, evidence score, calibration reliability | `backend/app/research/formulas.py` |
| Background motion | `backend/app/research/camera_motion.py` |
| Trajectory and operator-zone facts | `backend/app/research/trajectory.py` |
| Hypotheses, temporal commits, ablations | `backend/app/research/scene_engine.py` |
| Constants | `backend/app/research/scene_parameters.py` |
| Activity API | `backend/app/services/activity_jobs.py` |

### Background homography

Static-feature correspondences come from pyramidal Lucas-Kanade flow. Aircraft boxes are masked before detection and again at the destination. RANSAC fits a partial affine and a homography in the working image. The selected matrix is lifted back to the original frame by \(H = S^{-1} H_s S\), where \(S\) scales pixels into the working image. A near-zero flow field can be accepted as the identity when the median residual and inlier ratio pass.

Quality uses the existing reliability product: inlier ratio, \(\exp(-\mathrm{RMS}/\rho_{\mathrm{ref}})\), the normalized condition term, and support span. The condition number is computed after mapping pixels into roughly \([-1,1]\), so a pure translation is not punished for mixing pixel units with the homogeneous coordinate. A fit is `invalid` when the inlier count, inlier ratio, RMS, span, condition, or reliability misses its gate. Too few correspondences stay `unavailable`. An `invalid` transform is not applied.

### Trajectory

For track id \(k\) only, samples are ordered by timestamp. A gap above 1 second starts a new segment. A different id is never joined.

Compensated step, when \(H\) is `estimated` and \(\Delta t > 0\):

\[
v = (p_t - \pi(H p_{t-1})) / \Delta t
\]

Otherwise, if the camera was not estimated, \(v\) is the raw image velocity and the interval says so. If the camera estimate was rejected on more than 40 percent of steps, every velocity is withheld.

Reported quantities, with \(W\) the frame width:

- median speed in px/s and in frame-widths/s, \(s = \|v\| / W\)
- acceleration trend: least-squares slope of \(s\) against time, or empty when fewer than three speeds exist
- heading stability: the existing resultant \(R\) times the speed-variation penalty
- smoothness: \(\exp(-\overline{\Delta\theta} / (\pi/6))\), where \(\Delta\theta\) is the turn between successive unit velocities
- stationary likelihood: \(\exp(-s / 0.02)\)
- moving likelihood: \(1 - \exp(-s / 0.05)\)
- continuity: \(1\) minus the fraction of each gap that exceeds twice the median \(\Delta t\)
- observation reliability: median detector confidence times continuity, reduced when more than 20 percent of timestamps are invalid

Frame-widths per second are not meters per second. Metric speed stays null. The homography session marks `surveyed` false, including after verification.

### Zones

Only visible operator polygons are read. Runway, taxiway, apron, and stand use the existing anchor and overlap rule. AeroScapes labels are not zones. Occupancy is the fraction of anchors in that type. A runway axis is the principal axis of the runway polygon, and it is used only when the longer eigenvalue is at least twice the shorter one. Alignment is \(|\cos(\mathrm{heading}-\mathrm{axis})|\). Tracks are not projected onto the reference map.

### Evidence

Each hypothesis score is the existing weighted support minus weighted conflict. A missing required channel drops that hypothesis. A hypothesis is eligible only above its own threshold: 0.62 for parked and taxiing, 0.78 for takeoff and landing. The shared tie rule still abstains. Parked requires stationary motion, a stand or apron, stable scale, and continuity. Taxiing requires motion in the taxi band, heading stability, a taxiway or apron, smoothness, and continuity; runway occupancy is a conflict. Takeoff and landing additionally require runway occupancy, runway alignment, estimated camera reliability, and duration. Takeoff needs positive acceleration. Landing needs deceleration or an entry onto the runway. One confirmed label also needs the class minimum duration: 2.0 s parked, 1.5 s taxiing, 2.0 s takeoff or landing.

Temporal commits keep the current label until another legal label wins two windows and lasts its minimum duration. Parked cannot become takeoff or landing directly. A gap does not carry the label forward.

### Measured clip

On stored analysis `d7296e71-372f-4271-8c63-fe25e380f9b3` (upload `31130fff-9bf7-4cfd-93b4-22b57b714ce2`, 1280×720), background motion was estimated on 148 of 165 sampled frames, rejected on 14, and unavailable on 3. The longer aircraft track spent the 4.60–10.01 s interval unknown. Its runway occupancy was 0.949, median compensated speed 166.6 px/s, and acceleration trend −0.163 frame-widths/s², but heading stability was 0.043. The landing score was 0.717, below 0.78, so the engine abstained. The two stored landing labels are the same 3.578–6.634 s interval from one annotator. Matched predictions were unknown. Landing recall on that file is 0, coverage is 0, and abstention on the matched labels is 1. Accuracy is not established. A later track 15 interval, 7.81–9.74 s, was taxiing at evidence score 0.652. That interval is outside the labeled window. Ablations A, B, and C stayed unknown on this clip. D added that taxiing interval and otherwise abstained. Illegal transitions: 0.

## Sprint 7.1 robust trajectories

Specification `0.2.1-trajectory`. Production activity reports use `scene-intelligence-1.1`. The parked, taxi, and runway thresholds are still 0.62, 0.62, and 0.78. They were not moved to clear the MiG-29K landing. `SceneActivityEngine(estimator="raw")` keeps the sprint 7 heading formula. Ablation C still reads that raw series. The production estimator is local Theil-Sen.

### What was measured on track 6

Analysis `d7296e71-372f-4271-8c63-fe25e380f9b3`, 118 samples from 4.605 s to 10.010 s, median frame interval 33.4 ms. Five intervals exceed twice that median. The longest is 0.534 s. No timestamp is repeated. The box is about 898 by 304 pixels.

Camera compensation is not the heading failure. Median background RMS is 0.75 px and median camera shift is 6.2 px. Reliability of the estimated cameras on this track is 0.816. Raw net displacement is −290 px, +58 px. Compensated net displacement is +723 px, −4.6 px. The path is 2.09 times that net.

The per-step statistic is the failure. The unweighted unit-vector resultant is 0.297. The existing speed coefficient of variation is 1.22, and the penalty `exp(-(1.22-0.25)/0.50)` cuts 0.297 down to the reported heading stability 0.043. Steps that clear the center's 5.19 px second-difference scale have resultant 0.510. The bottom-center scale on the same frames is 7.22 px, so the motion anchor stays the box center. The bottom-center remains the zone anchor. That is a measurement on this footage, not a claim that the bottom-center is the contact point.

### Estimators

Smoothing stays inside one ByteTrack id and inside a chain of steps whose interval is at most twice the median. A hole is not interpolated. Original samples and compensated steps are kept. The filtered series is separate.

| Estimator | Heading stability | Smoothness | Landing score | Committed activity |
| --- | ---: | ---: | ---: | --- |
| Raw per-step velocities | 0.043 | 0.205 | 0.717 | unknown |
| Median of 5 compensated positions | 0.196 | 0.274 | 0.747 | unknown |
| Savitzky-Golay, uniform chains of at least 7 samples | 0.514 | 0.487 | 0.810 | unknown |
| Theil-Sen, window up to 7, measured timestamps | 0.325 | 0.603 | 0.773 | unknown |

A heading is withheld unless at least three steps are longer than the segment's own second-difference or fit residual, the net displacement beats a three-sigma random walk of those steps, and the displacement-weighted resultant is above one third. Stationary jitter and a reversing track produce no heading. An unestimated camera produces speeds but no heading. Savitzky-Golay is skipped when the timestamps are irregular or the chain is short. Its full-segment score on this clip is the only one above 0.78, and the temporal commit still abstains, so that score is not a reason to select it.

Theil-Sen is the production estimator because it uses the real timestamps, leaves the landing under 0.78, and passes the synthetic checks: static camera, pan, compensated shake, stationary aircraft, acceleration, deceleration, a gap that is not bridged, irregular timestamps, a rejected camera, and a reversing heading. Median speed on track 6 moves from 166.6 px/s to 147.7 px/s. The acceleration trend stays negative, −0.163 to −0.139 frame-widths/s².

### Labels

The file has two copies of one landing interval, 3.578–6.634 s, from one annotator, with no track id. Every estimator matches those labels to unknown. Landing recall is 0, coverage is 0, and precision and F1 are not reported. That is not an accuracy. Track 15 remains the taxiing interval. Under Theil-Sen it runs 5.74–10.01 s at score 0.710, outside the labeled window. Illegal transitions: 0. Unknown time rate moves from 0.866 to 0.705 because that taxi interval is longer, not because a landing was committed.

Image speed is still not ground speed. The per-frame signal on track 6 is about the same size as the 4.8 px noise scale, which is why a heading reliability of 0.200 does not clear 0.78.
