# AirportVision AI — Architecture Audit and Technical Handover

Audit date: 2026-12-02.  
Repository: local working tree at `C:\Users\bdemi\source\repos\airportvision-ai`.  
Git: `main` has **no commits**. The tree is entirely untracked. There is no `AGENTS.md` and no `CLAUDE.md`.  
Scope: evidence from the current source, local data, tests, a live API smoke check, and a browser pass of the dev UI. No application code was changed. No model was trained. No full video was reprocessed for this audit. Authorization flags were not edited.

This report is written for a principal architect who cannot open the repository. File paths are relative to the repo root unless noted.

---

## 1. Executive Summary

AirportVision AI is a local, file-backed video workstation plus a scripted Harborfield (`XHF1`) demonstration. Harborfield is fictional. Its aircraft, runway board, and event log are a deterministic scenario in `shared/scenario.json`. They are not computer-vision outputs.

The computer-vision path is real and is the default after an MP4 upload:

1. FastAPI stores the file.
2. A background thread decodes it with OpenCV.
3. Ultralytics **YOLO11m** (COCO pretrained, image size 960) detects boxes whose class name is `airplane`, `aircraft`, or `plane`.
4. Ultralytics **ByteTrack** assigns job-local track ids.
5. A custom **AirportVision-Seg v2** network, trained here on AeroScapes, writes 12-class aerial masks.
6. `SceneActivityEngine` estimates background motion and labels tracks as parked, taxiing, takeoff, landing, or unknown.
7. ffmpeg writes an annotated MP4.

That path is **not** what the status endpoints say. `GET /api/health` returns `mode: "simulation"` and `pipelineImplemented: false`. `GET /api/pipeline/contract` hard-codes `implemented: false` and describes **YOLO11n at 640**. `GET /api/pipeline/runtime`, measured live on 2026-12-02, returns the configuration that jobs actually use: `yolo11m.pt`, image size 960, mode `combined`, segmentation stride 4, activity inference on, auto-analyze and auto-export on.

The README stops at Sprint 4.1C and still describes an early simulation dashboard. Later sprints (detection studio, AeroScapes training, scene intelligence, robust trajectories) exist in code and in local artifacts. `docs/research-scene-intelligence.md` contradicts itself: the opening says the research package does not replace an API response and that camera motion is a pass-through; the Sprint 7 and 7.1 sections, which match the code, say `SceneActivityEngine` is the activity path and Theil-Sen is the production estimator.

What is scientifically supported:

- AeroScapes test segmentation, 648 frames, seed 4101. AirportVision-Seg v2 test mIoU **0.3937**, Dice **0.4861**, pixel accuracy **0.8311**. v1 on the same split: mIoU **0.1628**, Dice **0.2151**, pixel accuracy **0.6668**. Both reports set `benchmarkClaimed: false`. The classes are background, person, bike, car, drone, boat, animal, obstacle, construction, vegetation, road, and sky. They are not runway, apron, terminal, or aircraft.
- The production v2 weight file is byte-identical to the research `best.pt` (SHA-256 `10e8a40a08e6f5eab4d852b5b7be4c35cdaeeaf105ea85adc3b272cc75f62384`). It loads strictly into `AirportVisionSegV2` (5,453,804 parameters) and a 64×64 forward pass returns shape `(1, 12, 64, 64)`.

What is not supported:

- Aircraft detection precision, recall, F1, or mAP. No approved ground-truth boxes have been scored. `accuracyStatus` on the recall set is `unverified`.
- Activity accuracy. One annotator wrote the same landing interval twice. Every estimator in the Sprint 7.1 report has landing recall **0.0**, coverage **0.0**, and abstention rate **1.0**.
- Airport-surface segmentation. AVSS masks exist locally and training is blocked (`trainingUse: "unresolved"`).
- Metric ground speed, geographic position, or tail-number identity. The homography schema hard-codes `surveyed` false.

Sprint 7.1 robust trajectory estimation **is implemented in the activity source path**. `PRODUCTION_ESTIMATOR = "theil-sen"` in `backend/app/research/robust_trajectory.py`, and `activity_jobs.ENGINE` is a `SceneActivityEngine()` which defaults to that estimator. It is **not** what the 19 saved activity JSON files contain. All 19 have `classifierVersion: "temporal-rules-1"`. The next activity request should miss the cache, because the fingerprint includes `SCENE_VERSION = "scene-intelligence-1.1"`, and recompute. That recompute has not been persisted.

Backend tests: 214 collected, `pytest -q --tb=line` exit code **1**, two assertion failures. Both are stale expected strings, not a crashed model. Frontend: 38/38 Vitest tests passed; `tsc -b && vite build` exit code **0**. CUDA is available on this machine: torch `2.11.0+cu128`, NVIDIA GeForce RTX 5070 Ti Laptop GPU, capability `(12, 0)`.

---

## 2. Current Architecture

### 2.1 Repository structure

```text
airportvision-ai/
  README.md                          Stops at Sprint 4.1C. Stale relative to the code.
  .gitignore                         Ignores *.pt, uploads, analyses, activities,
                                     models, research-experiments, segmentation-datasets.
  shared/scenario.json               Harborfield simulation. Shared by API and UI.
  docs/                              Research spec, mapping-approval.html, this audit.
  scripts/                           Windows start scripts and sample-video generator.
  frontend/                          React 19, TypeScript, Vite 8, Tailwind 4.
  backend/
    app/                             FastAPI application.
      main.py                        App factory and lifespan.
      config.py                      Settings. Unknown AIRPORTVISION_* names abort startup.
      routers/                       HTTP adapters.
      services/                      Jobs, YOLO, ByteTrack, export, zones, homography.
      research/                      Camera motion, trajectories, activity fusion,
                                     segmentation training.
      schemas/                       Pydantic response models.
      cli/                           Dataset, training, and research commands.
    tests/                           32 test modules.
    data/                            Local files. Mostly gitignored. Not a database.
    docs/                          Experiment copies (AeroScapes comparison, sprint JSON).
```

There is no database client. A search of `backend/app` found no SQLite, SQLAlchemy, Postgres, Redis, or Celery usage. Persistence is JSON and media files under `backend/data/`.

| Directory | Role | Git |
| --- | --- | --- |
| `data/uploads/` | Original MP4s. 25 `.mp4` files locally. | Ignored except `.gitkeep` |
| `data/analyses/` | Job JSON plus segmentation PNGs. 20 analysis files listed. | Ignored |
| `data/activities/` | Activity reports. 19 JSON, all `temporal-rules-1`. | Ignored |
| `data/exports/` | Annotated MP4s. Export job metadata is memory-only. | Ignored |
| `data/zones/`, `data/calibrations/`, `data/reference-maps/` | Operator geometry. | Ignored |
| `data/models/` | YOLO and segmentation weights. | `*.pt` ignored |
| `data/datasets/`, `data/annotations/`, `data/evaluations/` | Activity labels and scores. | Ignored |
| `data/detection-datasets/` | YOLO frame sets. | Ignored |
| `data/segmentation-datasets/` | AeroScapes index and AVSS mask export. | Ignored |
| `data/external/aeroscapes/` | 3,269 JPEG/mask pairs. | Not named in `.gitignore`; a commit would have to be checked by size |
| `data/research-experiments/` | Training runs and Sprint 7/7.1 JSON. | Ignored |

A fresh clone that respects `.gitignore` does **not** contain weights, videos, activity reports, or the AeroScapes training history. `backend/docs/aeroscapes-v2/comparison.json` and `diagnosis.json` are under `docs/` and would be committed. The checkpoints would not.

### 2.2 Backend

`backend/app/main.py` `create_app()` mounts routers under `/api`. `lifespan` creates directories, ensures a synthetic reference grid, loads the Harborfield scenario, and starts two workers:

- `AnalysisCoordinator` (`backend/app/services/analysis_jobs.py`): `queue.Queue` plus `AIRPORTVISION_MAX_CONCURRENT_JOBS` daemon threads (default 1, allowed 1 or 2).
- `ExportCoordinator` (`backend/app/services/export_jobs.py`): one daemon thread. It does not call YOLO.

On startup, jobs left `running` are rewritten to `queued` and processed from frame 0. There is no frame-level checkpoint. `*.json.tmp` and `*.tmp.mp4` are deleted. Completed jobs whose export was `queued` or `running` are requeued under a new export id. Export records themselves live only in process memory: after a restart, `GET /api/exports/{id}` 404s even if the MP4 is still on disk.

Version string: `backend/app/__version__` is `0.10.0`.

### 2.3 Frontend

`frontend/src/App.tsx` loads health and the Harborfield scenario, then mounts `Dashboard`. The default workspace is `"video"` (`Dashboard.tsx` line 42).

Stack: React 19.3, Vite 8, Tailwind 4, Vitest 5, oxlint. No component test runner and no router library. Navigation is local React state in `WorkspaceShell`, not URLs.

The Vite dev server proxies `/api` to `http://127.0.0.1:8000` (`frontend/vite.config.ts`) and serves `shared/scenario.json` at `/scenario.json` if the API scenario call fails.

### 2.4 API surface

Live smoke on 2026-12-02, all HTTP 200:

| Endpoint | What it actually returned |
| --- | --- |
| `GET /api/health` | `status ok`, `version 0.10.0`, `mode simulation`, `pipelineImplemented false`, `detectorImplemented true`, `trackerImplemented true` |
| `GET /api/pipeline/contract` | `implemented false`. Detector `yolo11n.pt`, confidence 0.25, image size 640, device `auto`. Tracker buffer **30**. Activity method `temporal_rules` with `minTaxiSpeedKts 3` and `takeoffSpeedKts 80` |
| `GET /api/pipeline/runtime` | `autoAnalyze true`, `autoExport true`, `analysisMode combined`, `detectionModel yolo11m.pt`, image size **960**, confidence **0.2**, IoU 0.5, tracker `bytetrack`, buffer **60**, tiling `off`, segmentation model `airportvision-seg-aeroscapes-v2.pt`, stride 4, activity inference true, batch size 2 |
| `GET /api/scene/capabilities` | `segmentationImplemented false`. Runway, taxiway, and apron regions `unsupported`. Note says airport surfaces are not segmented |
| `GET /api/simulation/scenario` | `sprint1-harborfield-demo`, `isSimulated true`, duration 90 s |
| `GET /api/datasets` | `commons-mig29k`, split `unassigned` |
| `GET /api/analyses` | Completed jobs exist. Example `9e832758-7db0-4631-8f03-a468ff0ed2fa`: 668/668 frames, 1920×1080, 25 fps, `yolo11m.pt`, image size 960, device `cuda`, ByteTrack |

The knot thresholds in the contract are not applied. Production speeds are frame-widths per second. `ActivityClassifierConfig` in the contract is the old rule-classifier shape.

Handler map, grouped. All routes are prefixed `/api` except `GET /`.

| Area | Methods and paths | Module |
| --- | --- | --- |
| Health | `GET /`, `GET /health` | `routers/health.py`. Both advertise simulation / unimplemented pipeline |
| Upload | `POST /uploads`, `GET /uploads/{id}` | `routers/uploads.py`, `services/uploads.py` |
| Analysis | `POST /uploads/{id}/analysis`, `GET /analysis/{id}`, detections, statistics, continuity, tracks, track history, track statistics, `POST /cancel`, `POST /retry`, `GET /analyses` | `routers/analysis.py`, `services/analysis_jobs.py`, `services/analysis_runner.py` |
| Segmentation frames | `GET /analysis/{id}/segmentation`, `GET /analysis/{id}/segmentation/{frame}` | Written by `services/aerial_segmentation.py` |
| Export | `POST /analysis/{id}/export`, `GET /exports/{id}`, `GET /exports/{id}/file` | `services/export_jobs.py`, `services/annotated_export.py` |
| Contract | `GET /pipeline/contract`, `GET /pipeline/runtime` | `schemas/pipeline.py` `build_contract` vs live settings |
| Scene | `GET /scene/capabilities`, `GET /analysis/{id}/scene` | `services/scene_understanding.py`. Joins tracks to operator polygons. Does not segment |
| Activity | activities, timeline, statistics, activity-events | `routers/activity.py` → `services/activity_jobs.py` → `SceneActivityEngine` |
| Zones | CRUD on `/uploads/{id}/zones`, plus associations, transitions, occupancy | `services/zones.py` |
| Calibration draft | `GET/PUT /uploads/{id}/calibration` | Point pairs only. Does not estimate a matrix |
| Homography | estimate, diagnostics, verify, invalidate, eligibility, projections | `services/homography.py`. Operator-triggered |
| Simulation | scenario, state, events | `services/scenario_loader.py` / simulation engine |
| Activity datasets | datasets, annotations, evaluations, report JSON/text, camera diagnostics | `services/datasets.py`, `services/evaluation_engine.py` |
| Detection studio | `/detection-datasets/...` | Frame labeling. Does not write activity intervals |
| Detection quality | `/detection-quality/...` | Recall manifests. Does not change the video job unless a verified selection file exists, and the current file is unverified |

`ResearchPipeline` in `backend/app/research/pipeline.py` is constructed from tests (`test_research_foundation.py`). No router or the analysis coordinator calls it.

### 2.5 Configuration

`Settings` in `backend/app/config.py` loads `backend/.env` when that file exists, otherwise defaults. `get_settings()` is `lru_cache`d, so a running process does not pick up env edits until restart. Unknown `AIRPORTVISION_*` keys raise `ValueError` at startup.

Two detector configurations coexist:

| Knob | Legacy field (contract, `YOLO_*`) | Automatic job (`AIRPORTVISION_*`) |
| --- | --- | --- |
| Weights | `yolo11n.pt` | `yolo11m.pt` |
| Image size | 640 | 960 |
| Confidence | 0.25 | 0.20 |
| IoU | 0.45 | 0.50 |
| Track buffer | `track_buffer` 30 | `airportvision_track_buffer` 60 |
| Device | `yolo_device=auto` | `airportvision_use_cuda=true` forces the string `"cuda"` |

Allowed detection filenames: `yolo11n.pt`, `yolo11s.pt`, `yolo11m.pt` only. A fine-tuned weight cannot be selected without a code change. Allowed image sizes: 640 and 960. Tracker name: `bytetrack` only. Export format: `mp4` only. Segmentation checkpoint filename must be exactly `airportvision-seg-aeroscapes-v2.pt`. The validator’s error text says that model was not trained to label runway, apron, terminal, or aircraft.

`backend/.env.example` documents the same defaults. The apps start without a `.env`. Frontend `VITE_API_BASE_URL` empty means “use the Vite proxy”.

Frontend manual-run defaults do **not** match the server. `frontend/src/lib/detectorConfig.ts` `DEFAULT_DETECTOR` is YOLO11n, 640, confidence 0.25, analysis mode `detection`. The Settings screen observed in the browser shows those dropdowns, while the caption says the server configuration is YOLO11m / 960 / confidence 0.20 / combined, and that a normal upload does not use the form.

### 2.6 Data storage

JSON writes use a temp file then replace (`analysis_jobs._write`). Detections and tracks are embedded in the analysis JSON and rewritten on progress, so a long video produces a large file and frequent disk writes.

There is no job database, no user account store, and no migration system.

### 2.7 Background jobs, errors, GPU

Analysis states: `queued`, `running`, `completed`, `failed`, `cancelled`. Cancel sets a `threading.Event` checked at the top of the frame loop. Retry is allowed only from `failed`, and it submits a new id with `force`. An in-flight or completed job with the same upload and config fingerprint is reused unless `force` is set. The UI analyze action sends `force: true`.

Failure behavior that matters:

- Upload validation errors (extension, content type, `ftyp`, size) delete the partial file and return HTTP 400/413. OpenCV probe failure does **not** reject the upload.
- A missing segmentation checkpoint returns HTTP 409 before queueing when the mode is not `detection`.
- Detection CUDA OOM in `YoloAircraftDetector` empties the cache, reloads on CPU, and records that inference continued on CPU. A non-OOM CUDA error on a call also switches that call to CPU.
- Segmentation has no equivalent CPU fallback. A CUDA failure fails the analysis job.
- Activity exceptions are caught in `AnalysisCoordinator._record_activity` and stored as `activity_error`. The analysis still completes.
- Export exceptions leave the analysis `completed` and set `export_status=failed`.
- Camera-motion `cv2.error`, `OSError`, and `ValueError` become an empty motion map. Activity continues, usually as `unknown`.

GPU: `resolve_device` in `detector.py` allocates `torch.zeros(1, device="cuda")` and falls back to CPU only when the request was `auto`. An explicit `cuda` request with no CUDA raises. YOLO AMP is `half=True` when `AIRPORTVISION_USE_AMP` and the device is CUDA. Segmentation uses `torch.amp.autocast` on CUDA regardless of that flag. After a video, the runner calls `torch.cuda.empty_cache()`. Models are cached in process dicts keyed by weights and device. `AIRPORTVISION_PROFILE` (default false) adds nvidia-smi sampling.

This audit confirmed `torch.cuda.is_available() is True` and the device name above. It did not run a video.

### 2.8 Architecture diagram

```mermaid
flowchart TD
  subgraph ui [Browser - React]
    Upload[VideoPanel upload]
    Overlay[Detection and segmentation overlays]
    ZonesUI[Zone and homography editors]
    Harbor[Harborfield map and event list]
    EvalUI[Evaluation and Dataset Studio]
  end

  subgraph api [FastAPI]
    Store[store_upload]
    Coord[AnalysisCoordinator thread]
    ExportQ[ExportCoordinator thread]
    Act[activity_report]
    Sim[Harborfield scenario]
  end

  subgraph disk [backend/data files]
    MP4[uploads]
    Job[analyses JSON and mask PNGs]
    ActJSON[activities JSON]
    Exp[exports MP4]
    Models[models pt]
  end

  Upload --> Store --> MP4
  Store -->|AIRPORTVISION_AUTO_ANALYZE| Coord
  Coord --> Decode[OpenCV sequential read]
  Decode --> YOLO[YOLO11m predict plus ByteTrack]
  Decode --> Seg[AirportVision-Seg v2 stride 4]
  YOLO --> Job
  Seg --> Job
  Job --> Act
  Act --> Cam[Lucas-Kanade plus RANSAC camera motion]
  Cam --> Traj[Theil-Sen trajectory in current source]
  Traj --> Fusion[Evidence fusion and abstention]
  Fusion --> ActJSON
  Job -->|AIRPORTVISION_AUTO_EXPORT| ExportQ --> Exp
  Job --> Overlay
  ActJSON --> Overlay
  ZonesUI -->|operator polygons and verified homography| Act
  Sim --> Harbor
  EvalUI -->|human labels separate from predictions| ActJSON
  Models --> YOLO
  Models --> Seg
```

Implemented and on the automatic path: upload, decode, YOLO11m, ByteTrack, AeroScapes v2 masks, activity engine, ffmpeg MP4, browser overlays.

Implemented and operator-triggered: zone polygons, reference-map homography, ground-contact eligibility, map projection, manual re-export with zones, dataset labeling, evaluation.

Experimental and not called by the coordinator: `ResearchPipeline`, `run_ablations`, `RuleActivityClassifier` as the live engine, Savitzky-Golay as the production estimator, BoT-SORT, a sequence-model activity classifier, PnP / metric calibration.

Explicitly unsupported: runway, apron, terminal, hangar, and jet-bridge pixels from either COCO or AeroScapes. `scene_capabilities()` states that. The same function’s note still says “No segmentation mask is produced,” which is false for the analysis job: `analysis_runner.py` calls `AerialSegmenter` and writes PNGs. The schema field `segmentation_implemented` is `Literal[False]`, so the API cannot report segmentation as implemented even while masks are written.

---

## 3. Actual End-to-End Video Pipeline

Defaults from `config.py`, confirmed by `GET /api/pipeline/runtime`: auto-analyze, auto-export, mode `combined`, YOLO11m, imgsz 960, conf 0.20, IoU 0.50, max detections 300, ByteTrack buffer 60, segmentation stride 4, tiling off, CUDA and AMP on, frame batch 2, one concurrent job.

### 3.1 Video upload and validation

- Module: `store_upload` in `backend/app/services/uploads.py`. Handler `create_upload`.
- Input: multipart file. Output: `backend/data/uploads/{uuid}.mp4` and an `UploadResponse`.
- Checks: name ends in `.mp4`; content type in `{video/mp4, application/mp4, application/octet-stream, ""}`; first 32 bytes contain an `ftyp` box; size ≤ `max_upload_bytes` (200 MiB).
- `probe_video` (`services/video_probe.py`) reads width, height, fps, and frame count. Probe failure stores the file anyway.
- Automatic: the frontend posts the file. It does not start a second job. `AIRPORTVISION_AUTO_ANALYZE` default true queues analysis inside the upload handler.
- Stale copy: `STORED_MESSAGE` still says “Sprint 1 does not analyze this video.” That string is replaced when a job is queued.

### 3.2 Automatic analysis job creation

- Module: `AnalysisCoordinator.submit` in `services/analysis_jobs.py`.
- Output: `backend/data/analyses/{job_id}.json` (`StoredAnalysis`: job, detections, tracks).
- Fingerprint is a SHA-256 of the resolved config. Same upload and fingerprint returns the completed job unless `force`.
- If the mode needs segmentation and the v2 file is missing or has the wrong filename, the request is HTTP 409 and nothing is queued.
- A stored example that did run: job `9e832758-…`, 668 frames, YOLO11m, 960, CUDA, ByteTrack. Its activity file is still `temporal-rules-1`.

### 3.3 Frame decoding

- Module: `analyze_video` in `services/analysis_runner.py`.
- Input: upload path. Output: BGR frames, timestamp `frame_index / fps`.
- Algorithm: sequential `cv2.VideoCapture.read`. No seek in the analysis loop. Cancel is checked once per frame.
- Empty open or zero frames raises `RuntimeError` and fails the job.
- `frame_stride` is the inference interval. Default 1, which ByteTrack needs. `output_stride` only thins what is stored. If stride is above 1 the job stores a warning that ByteTrack is not seeing consecutive frames.

### 3.4 Preprocessing

There is no separate preprocess stage on the default path.

- Detection resize to 960 happens inside Ultralytics.
- Class filter keeps `airplane`, `aircraft`, `plane` (`yolo_class_names`).
- Tiling and CLAHE exist in `YoloAircraftDetector._prepare_frame` and `services/tiling.py`. They run only when the tiling policy is not `off`. Default policy is `off`. `select_pipeline_tiling` in `detection_quality.py` can override that only if `data/evaluations/recall-strategy-selection.json` has `accuracyStatus=verified` and `tunedOn=validation`. The file on disk has `accuracyStatus: unverified`, so it does not override.
- Segmentation preprocess is inside `AerialSegmenter.segment_batch`: BGR to RGB, divide by 255, bilinear resize to 512.
- The runner refuses Ultralytics list batching. The comment in the detector says a list passed to `predict` autotuned a new batch shape and was slower than one image at a time on this GPU. Automatic inference is per image. `frame_batch_size` 2 applies to the segmentation batch.

### 3.5 Aircraft detection

- Module: `YoloAircraftDetector.observe` / `observe_batch` / `_infer` in `services/detector.py`.
- Input: BGR frame. Output: `Detection` records, `source="detector"`.
- Model: Ultralytics `YOLO.predict` on `yolo11m.pt` by default. Pretrained COCO weights. This repository contains no `YOLO.train` call.
- The confidence passed into YOLO is the tracker floor, `min(detection_conf, track_low_thresh)`, not the published detection threshold. Stored boxes are then filtered to `confidence >= job.confidence`. That changes which boxes NMS sees.
- AMP: `half=True` on CUDA when `use_amp`.
- Skipped entirely when analysis mode is `segmentation`.
- Failure: no allowed class id in the weight file fails the job. CUDA OOM falls back to CPU for that detector instance. Weights resolve under `data/models` so a download does not land in the working directory.
- Limitation, stated in the detector: the COCO model was not trained on airport ground cameras. Small or distant aircraft are often missed, and non-aircraft can be labeled `airplane`.

### 3.6 Object tracking

- Module: `ByteTrackAircraftTracker.update` in `services/tracker.py`, called from the detector when `AIRPORTVISION_ENABLE_TRACKING` is true (default).
- Algorithm: `ultralytics.trackers.byte_tracker.BYTETracker`. BoT-SORT is named in the contract note as not executed.
- Output: `TrackObservation`, `source="tracker"`, status `new` or `tracked`. Ids restart every job. They are not tail numbers.
- Lost tracks stay inside ByteTrack and are not drawn. A gap longer than `track_buffer` (60 frames on the automatic path) starts a new id. The new id is not the same aircraft.
- High and new-track thresholds are `min(settings.track_*_thresh, detection_confidence)`. Match threshold 0.8. `track_fuse_score` default true.
- If tracking is disabled, export mode becomes `detections`.

### 3.7 Semantic segmentation

- Module: `AerialSegmenter.segment_batch` in `services/aerial_segmentation.py`. Loader: `load_segmenter` in `research/segmentation/infer.py` (`AirportVisionSegV2`).
- Input: BGR frames on `segmentation_stride` (default 4), batched by 2.
- Output: uint8 label PNG and confidence PNG under `data/analyses/{job_id}/`, plus `index.json`.
- Classes, in id order, from `AEROSCAPES_CLASSES`: background, person, bike, car, drone, boat, animal, obstacle, construction, vegetation, road, sky.
- `LEGEND_NOTE = "AeroScapes classes. Not runway, apron, or terminal."`
- Inference: `torch.inference_mode` and CUDA autocast. Argmax after softmax. The mask is the 512 grid, nearest-resized only when blended onto the frame.
- Skipped when mode is `detection`.
- `scene_understanding.py` does not segment. Its module docstring says so. `GET /api/analysis/{id}/scene` only joins tracks to operator polygons.
- Held masks are reused on frames between stride samples during MP4 render. That is temporal hold, not a new prediction.

### 3.8 Camera motion estimation

- Not inside `analyze_video`. It runs later, inside `SceneActivityEngine.classify`, via `cameras_for_tracks` → `estimate_video_motion` in `research/camera_motion.py`.
- Input: the upload and aircraft boxes. Output: `dict[frame_index, CameraMotion]`.
- Algorithm: mask aircraft boxes (expanded), Shi-Tomasi corners, pyramidal Lucas-Kanade, then choose identity, partial-affine RANSAC, or homography RANSAC by residual. Parameters are the fixed `SceneParameters`. The module header says they were not fitted to a labeled airport video and are not a claim of accuracy.
- A transform is `estimated` only if inlier count, inlier ratio, RMS, support span, condition, and reliability all pass. Otherwise `invalid` or `unavailable`.
- Sampling stops at `max_camera_pairs` (480). Later pairs are dropped, not interpolated. The first frame is `unavailable`.
- This homography is image-to-image. It is not the operator map homography and it is not ground speed.
- Failure: decode or OpenCV errors yield an empty map. Activity still runs.

### 3.9 Trajectory analysis

- Module: `split_tracks` and `_summarize` in `research/trajectory.py`, called from `SceneActivityEngine.classify` with `estimator=self.estimator`.
- Production estimator in source: `theil-sen` (`robust_trajectory.estimate_method`).
- Motion point: box center `((x1+x2)/2, (y1+y2)/2)`, not the bottom-center. Zone point: bottom-center.
- Tracks are never joined across ids. A time gap above `gap_sec` (1.0) splits a segment.
- Output: `TrajectorySummary`. Speeds are pixels per second and frame-widths per second. `metric_speed_mps` is always `None`.
- `run_ablations` is research-only. Production calls `classify`, not `run_ablations`.

### 3.10 Activity inference

- Module: `activity_report` in `services/activity_jobs.py`, called from `AnalysisCoordinator._record_activity` when `AIRPORTVISION_ENABLE_ACTIVITY_INFERENCE` is true.
- Engine: `SceneActivityEngine.classify`. Decisions: `decide_summary`, `activity_hypotheses`, `fuse_activities`, `commit_activities` in `scene_engine.py`.
- Labels: parked, taxiing, takeoff, landing, unknown.
- Cache: `data/activities/{job_id}.json`, keyed by a fingerprint of `SCENE_VERSION`, video size, tracks, and zones.
- Scores are evidence scores. `ENGINE_NOTES` says they are not calibrated probabilities. `schemas/activity.py` `LIMITATION` says image speed is not ground speed, takeoff and landing remain candidates, and weak cues stay unknown.
- Thresholds (`scene_parameters.py`): parked 0.62, taxi 0.62, runway activities 0.78, windows of 2.0 s, two confirming windows, minimum duration 2.0 s for parked/takeoff/landing and 1.5 s for taxiing. The file header says these numbers were not fitted to a labeled airport video.
- `RuleActivityClassifier` (`services/activity_classifier.py`, version `temporal-rules-1`) is the ablation baseline. It is not `ENGINE`.
- Failure is non-fatal (`activity_error`).
- **Persisted results are the old classifier.** All 19 activity JSON files have `classifierVersion: "temporal-rules-1"` and evidence text “Independent cues are incomplete.”, which is `RuleActivityClassifier._vote`. Example: `data/activities/9e832758-7db0-4631-8f03-a468ff0ed2fa.json`, on a job whose detection record is already YOLO11m. Tests `test_evaluation.py` and `test_benchmark.py` assert the API version string `scene-intelligence-1.1`. Those tests are not the stored analyses.
- The constant `CLASSIFIER_VERSION = "temporal-rules-1"` remains in `schemas/activity.py`. `evaluation_engine.py` aliases it to `CLASSIFIER` and does not otherwise use that alias. A later author can easily stamp the old version again.

### 3.11 Zone association

- Zones are not created by the analysis job. Operators draw polygons. `save_zones` writes `data/zones/{upload_id}.json`.
- API association: `associate_tracks`. Anchor is the bottom-center, normalized. `choose_zone` uses point-in-polygon, then priority, then smaller area, then id. A zone is committed only after `hysteresis_hits` consecutive observations (default 3).
- Activity uses the same bottom-center and `choose_zone`, but it does not use the hysteresis commit. It uses per-sample containment and a majority occupancy floor of 0.6.
- If no zones are saved, trajectory returns “No operator zone is confirmed. AeroScapes labels are not used as zones.”
- Auto-export does not pass `include_zones`, so the automatic MP4 has no zone overlay.
- Occupancy is `occupied` only for a moving track, `clear` only when that frame has tracker output and no anchor inside the polygon, and `unknown` otherwise. `schemas/zones.py` says the anchor is not a surveyed ground point and a low-motion track is not treated as an aircraft.

### 3.12 Homography and map projection

- Module: `estimate_homography` and `project_tracks` in `services/homography.py`.
- Not on the automatic path.
- Algorithm: operator correspondences, at least four non-collinear fit pairs, `cv2.findHomography` RANSAC (seed 0, 2000 iterations, confidence 0.995), then inlier ratio, span, condition number, and a held-out validation pair. Estimation does not verify itself. Verification is a separate POST that requires `acknowledgeDiagnostics: true`.
- Projection of a track point requires a verified session, projection enabled, matching frame size, and a manual ground-contact override for that track. Without the override the reason is that ground contact is not established.
- `surveyed` is hard-coded false, so `activity_jobs._metric_calibration` returns false. Pixels are never reported as meters.
- The included synthetic grid (`ensure_synthetic_map`) is for mathematical checks. It is not a surveyed airport and not Harborfield.
- The Harborfield map in the dashboard is the scripted scenario, not this projection.

### 3.13 Video rendering

Two different renders:

- Browser, operator-driven: `VideoPanel` plays the original upload or the exported file. `DetectionOverlay` draws boxes. `SegmentationOverlay` fetches mask PNGs. This is not a server render.
- Server render is the export below. Between segmentation samples the last mask is held.

### 3.14 MP4 export

- Module: `render_annotated_mp4` in `services/annotated_export.py`, queued by `ExportCoordinator`.
- The worker does not call YOLO. It draws stored boxes and optional masks onto the original frames.
- Encoder: ffmpeg via `imageio_ffmpeg` or `ffmpeg` on `PATH`, raw BGR stdin, libx264, yuv420p, preset veryfast, CRF 20, GOP 1, no B-frames, `+faststart`. The temp file is replaced only after ffmpeg exits 0. `_validate_playable` reopens the file with OpenCV and deletes it if the first frame cannot be read.
- Auto mode is `combined` when segmentation frames exist, otherwise `tracks` or `detections`. Opacity default 0.45.
- The UI can queue another export with zones. When that export completes, `VideoPanel` can switch playback to the exported file.
- Export failure keeps the analysis.

### 3.15 Dashboard visualization

`App.tsx` always mounts `Dashboard`. Overview and the Harborfield map use `useScenario`. The video workspace polls HTTP (`useAnalysis`, `useActivity`, `useAnnotatedExport`). There are no websockets.

Observed in the browser on 2026-12-02 with the API online:

- Default screen is Video Analysis, empty state: “No surveillance video loaded.” The copy says files up to 200 MB are analyzed automatically.
- The timeline under that empty player is the Harborfield scenario clock, `00:00.0 / 01:30.0`.
- Open-stored-analysis lists completed YOLO11m and at least one YOLO11n job. This audit did not open one, because the activity endpoint would recompute camera motion on the whole video.
- Original / Annotated buttons exist and were disabled with no video.
- Overview shows simulated aircraft, a simulated runway board, and an “AI pipeline” card whose project stage says “not running.” The card text is the contract note, including “BoT-SORT is not executed.”
- Evaluations shows “Accuracy not established,” the Commons MiG-29K dataset, and two identical landing rows `00:03.5–00:06.6`. Run evaluation was disabled.

---

## 4. Models and Checkpoints

Measured on this machine unless a file is cited.

### 4.1 YOLO11n, YOLO11s, YOLO11m — pretrained detection

No training script calls `YOLO.train`. `detector.py` only loads and calls `predict`. Parameter counts below are `sum(p.numel() for p in model.parameters())` after `ultralytics.YOLO` loaded the local file. Task reported by Ultralytics: `detect`.

| | YOLO11n | YOLO11s | YOLO11m |
| --- | --- | --- | --- |
| Role | Dataset Studio suggestions (`Suggest boxes with YOLO11n`). Also the stale contract default | Allowed weight, not the automatic default | Automatic detection default |
| Checkpoint | `backend/data/models/yolo11n.pt` | `backend/data/models/yolo11s.pt` | `backend/data/models/yolo11m.pt` |
| Bytes | 5,613,764 | 19,313,732 | 40,684,120 |
| SHA-256 | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` | `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5` | `d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95` |
| Parameters | 2,624,080 | 9,458,752 | 20,114,688 |
| Training in this repo | None. File is used as a pretrained checkpoint | Same | Same |
| Inference size | 640 in the contract and in the Settings form default | 640 or 960 if selected | 960 on the automatic path |
| Output | COCO class names, then filtered to `airplane` / `aircraft` / `plane` | Same | Same |
| Airport metrics | Unavailable | Unavailable | Unavailable |

`backend/docs/sprint-5-3-selection.json` says the YOLO11m / 960 choice used a warm 30-frame prefix of 2.5189 s and 0 internal track gaps, against slower tiled runs with more gaps. The same file says box counts are not precision or recall and held-out frames were not scored.

The operator detection label scheme is a different taxonomy: class 0 is only `aircraft` (`schemas/detection_dataset.py`). That is not the COCO class list.

### 4.2 AirportVision-Seg v1 — custom, AeroScapes, not production

- Class: `AirportVisionSeg` in `research/segmentation/experiment.py`. `build_model` raises if `pretrained` is true for `avseg`.
- Architecture: stride-2 conv 3→16, 16→32, 32→64, transposed-conv skips, 1×1 head, bilinear resize to the input. No BatchNorm. The diagnosis says the stride-2 stem can drop a one-pixel object.
- Parameters: **35,116**, recorded in `backend/docs/aeroscapes-v2/diagnosis.json` (`v1ParameterCount`). This audit did not re-count them by constructing the v1 class.
- Dataset: AeroScapes export `data/segmentation-datasets/aeroscapes-seg-0.1.0`, 12 classes, image size 512, seed 4101. Config `research/segmentation/configs/aeroscapes-avseg.json`. Unweighted cross-entropy according to `diagnosis.json`.
- Checkpoint: `data/research-experiments/aeroscapes-avseg-v1/best.pt`, and a byte-identical copy `data/models/airportvision-seg-aeroscapes.pt` (145,213 bytes, SHA-256 `4d2d673e737e81aad61c6df67a8de4b0595d73fd1fa57eb06785456cfc37d61a`).
- Checkpoint metadata read in this audit: epoch 9, experiment `avseg`, seed present, validation metric mIoU 0.15294689974515996, Dice 0.18859976653956248, pixel accuracy 0.6216712043398902, `benchmarkClaimed` false, `measuredAccuracy` null inside the checkpoint.
- Test metrics, `aeroscapes-avseg-v1/evaluation.json` and `train-report.json`: mIoU 0.16276987979887514, Dice 0.21510617999239925, pixel accuracy 0.6667732486018428, 648 test frames. `train-report.json` says `epochsRan` 17, `bestEpoch` 9. Diagnosis: test predictions emitted pixels only for background, person, vegetation, road, and sky. Bike, car, drone, boat, obstacle, and construction had predicted share 0.
- Production refuses this filename. `config.py` requires `airportvision-seg-aeroscapes-v2.pt`.
- A second, untrained v1 config, `configs/avseg.json`, is 20 classes with `dataset: null` and does not authorize AVSS training. `backend/docs/avss-real-training-report.md` says real AVSS training was not started.

### 4.3 AirportVision-Seg v2 — custom, AeroScapes, production segmenter

- Class: `AirportVisionSegV2` in `research/segmentation/avseg_v2.py`. `pretrained` is false. `build_model("avseg-v2")` refuses `pretrained=True`. It does not load an ImageNet backbone.
- Architecture, from the class and from `training-config.json`:
  - Stem: full-resolution 3×3 conv to 32, BatchNorm, ReLU, one residual block.
  - Encoder: four stride-2 residual stages, 64, 128, 256, 256 channels.
  - Bottleneck: 3×3 branches at dilation 1, 2, and 4, plus global average pool, projected to 256.
  - Decoder: bilinear upsample, concatenate the same-resolution encoder map, 3×3 projection, residual block.
  - Head: 1×1 conv to 12 classes at the input resolution.
- Parameters: **5,453,804**, plus **6,879** buffer elements. This audit constructed the class, loaded `data/models/airportvision-seg-aeroscapes-v2.pt` with `strict=False`, and got `missing=0`, `unexpected=0`. A CPU forward of a 64×64 tensor returned `(1, 12, 64, 64)`. The 6,879 extra state-dict elements are the buffers, not a second model.
- Checkpoint metadata: epoch **27**, experiment `avseg-v2`, seed **4101**, validation metric mIoU **0.3536001483656938**, Dice **0.41896516835307396**, pixel accuracy **0.8986849285307384**. That matches `training-history.json` epoch 27. `benchmarkClaimed` false. `measuredAccuracy` inside the checkpoint is **null**.
- File identity: production `data/models/airportvision-seg-aeroscapes-v2.pt` and `data/research-experiments/aeroscapes-avseg-v2/best.pt` are the same 21,896,439 bytes and the same SHA-256 `10e8a40a08e6f5eab4d852b5b7be4c35cdaeeaf105ea85adc3b272cc75f62384`.
- Training recipe in `aeroscapes-avseg-v2/training-config.json`: 30 epochs, patience 7, batch 4, image 512, AdamW, lr 3e-4, weight decay 0.01, AMP, `dice: true`, `classWeighted: false`, `balancedSampling: false`, `boundaryLoss: false`. That flag combination is the `ce-dice` variant. `aeroscapes-avseg-v2-study/selection.json` records `"chosen": "ce-dice"` from a 4-epoch validation study that did not read the test split (`testScored: false`).
- Input at inference: 512×512, values divided by 255.
- Output classes: the 12 AeroScapes names above. `airportClassesClaimed: false` in `backend/docs/aeroscapes-v2/comparison.json`. The statement in that file: “AeroScapes classes are aerial scene labels. They are not runway, apron, terminal, or AVSS research ids.”
- Test metrics from `data/research-experiments/aeroscapes-avseg-v2/evaluation.json`: split `test`, frames **648**, valid pixels 169,869,312, loss 1.0174276522464223, mIoU **0.39371280568316364**, Dice **0.48608241923300793**, pixel accuracy **0.8310569127400717**, `benchmarkClaimed: false`, checkpoint path pointing at the research `best.pt`, `selectionSplit: val`.

Per-class test IoU from `backend/docs/aeroscapes-v2/comparison.json` (same aggregates as the evaluation file):

| Class | v1 IoU | v2 IoU | Test pixel support |
| --- | ---: | ---: | ---: |
| background | 0.3242 | 0.6729 | 39,845,370 |
| person | 0.0249 | 0.2434 | 487,147 |
| bike | 0.0000 | 0.2675 | 18,566 |
| car | 0.0000 | 0.5941 | 805,361 |
| drone | 0.0000 | 0.0000 | 64,491 |
| boat | 0.0000 | 0.0000 | 29,780 |
| animal | 0.0000 | 0.0000 | 244,871 |
| obstacle | 0.0000 | 0.1305 | 700,101 |
| construction | 0.0000 | 0.3928 | 12,076,063 |
| vegetation | 0.7618 | 0.8388 | 74,617,684 |
| road | 0.4930 | 0.7003 | 33,598,518 |
| sky | 0.3494 | 0.8843 | 7,381,360 |

Drone, boat, and animal stay under 0.05 IoU. No class declined by more than 0.02 IoU relative to v1. Mean IoU treats classes with a positive union; it is not a claim about airport surfaces.

Caution on the selected epoch: `training-history.json` epoch 27 `valClassIou` is 0.0 at indexes 3, 4, 5, and 6 (car, drone, boat, animal) while test car IoU is 0.594. `dataset.json` says all 12 class ids occur in the val split, which only means each id appears at least once. Those two tables must not be averaged. The checkpoint was chosen by validation mean mIoU, not by rare-class IoU.

Single-frame runtime, `aeroscapes-avseg-v2/inference-benchmark.json`: 1 frame, 1.319 s, 0.758 frames/s, mean confidence 0.939, GPU peak 250.4 MB, input 512, CUDA, AMP. That is one forward timing, not a video throughput number.

### 4.4 FCN-ResNet50 baseline — available, not an airport model

`build_model("baseline")` builds torchvision `fcn_resnet50`. If `pretrained` is true it attaches ImageNet weights to the backbone only. `configs/baseline.json` is 20 classes, `dataset: null`, and does not authorize AVSS training. No FCN airport metric is stored. Smoke runs set `measuredAccuracy: null`.

### 4.5 AVSS 20-class map — not the network that runs

`research/segmentation/maps/semantic-classes-0.1.2.json` is a proposed research map: `officialAvssClassIds: false`, `trainingUse: "unresolved"`, `verified: false`. Its names include airport terminal, apron, runway, and plane. `AerialSegmenter` does not load that map. Treating those names as the output of the production segmenter would be a category error.

### 4.6 ByteTrack

ByteTrack is a tracker, not a neural network. It is the only tracker the settings validator allows.

---

## 5. Mathematical Methods and Formulas

`research/formulas.py` opens with: “Proposed formulas. Synthetic tests check the arithmetic. They do not validate the method on airport video.” Nothing in that module is ground speed, a runway number, or a calibrated probability. The Sprint 7.1 section of `docs/research-scene-intelligence.md` matches the code more closely than the document’s opening. Novelty is not claimed in the source. The items below are standard numerical methods, OpenCV algorithms, or project-specific heuristics.

### 5.1 Camera-compensated displacement

A. Raw velocity \(v_{\mathrm{raw}}=(p_t-p_{t-1})/\Delta t\). If camera status is `estimated` and \(H\) is 3×3, the previous point is mapped by \(H\) and \(v=(p_t-\pi(H,p_{t-1}))/\Delta t\). Normalized speed is \(\|v\|/\sqrt{W^2+H^2}\). \(|h_3\cdot\tilde p|\le 10^{-12}\) is invalid.

B. `compensate_motion` in `research/formulas.py`. Called from `trajectory._steps` on the **box center**.

C. Input: two pixel points, `CameraMotion`, \(\Delta t\), frame size. Output: `MotionStepEvidence` with status `compensated`, `uncompensated`, or `invalid`.

D. Fully implemented.

E. `test_research_foundation.py` (`test_camera_compensation_removes_a_known_translation_and_keeps_raw_motion`) and `test_scene_intelligence.py` (`test_static_camera_keeps_object_motion_and_a_pan_is_removed`). Synthetic points and synthetic frames.

F. One homography describes the background. The tracked point is not a ground-contact point. Missing \(H\) keeps raw velocity and does not invent a compensation. The docstring states the result is not meters and not knots.

G. Custom implementation of the standard homography residual. The aircraft-box mask used before feature detection is project-specific. The file calls the formulas proposed, not an original published method.

### 5.2 Optical flow

A. `cv2.goodFeaturesToTrack` with `maxCorners=400`, `qualityLevel=0.01`, `minDistance=7`, `blockSize=7`, on a mask that excludes aircraft boxes. Then `cv2.calcOpticalFlowPyrLK` with window `(21, 21)`, `maxLevel=3`, 30 iterations, epsilon 0.01. Correspondences with LK error above `lk_max_error` (12 px) are dropped. The working image is scaled so the long side is at most `max_track_side` (640). Frames smaller than 16 px are `unavailable`.

B. `estimate_camera_motion` in `research/camera_motion.py` (the feature call is in the function that prepares the pair; lines 45–68 were read for this audit).

C. Two BGR frames and optional aircraft boxes. Output: `CameraMotion`.

D. Fully implemented as a call to OpenCV. The Lucas-Kanade update itself is not reimplemented.

E. Scene-intelligence tests cover a static camera and a pan on synthetic frames. This audit did not find a unit test with a known analytic flow field.

F. Aircraft boxes are masked before corner detection and again at the destination. Too few points (below `min_correspondences`, 24) stay `unavailable` and are not interpolated.

G. Standard OpenCV pyramidal Lucas-Kanade. The aircraft mask and the 640 long-side cap are project-specific.

### 5.3 Background model selection and RANSAC

A. Three candidates. Identity: residuals within `identity_inlier_px` 1.75, median residual ≤ `identity_median_px` 1.25, inlier ratio ≥ 0.45, at least 16 inliers. Partial affine: `cv2.estimateAffinePartial2D` RANSAC, threshold 3 px, 2000 iterations, confidence 0.995, `refineIters=10`, seed `cv2.setRNGSeed(0)`. Homography: `cv2.findHomography` with the same RANSAC settings, at least 8 points. If identity RMS is within 0.5 px of the best RMS, identity wins. A fit is rejected when inliers < 16, inlier ratio < 0.45, RMS > 6 px, support span < 0.15, normalized condition > 80, or reliability < 0.35. A median correspondence shift above 0.22 of the frame diagonal is rejected before the fit. The working-resolution homography is lifted by \(H = S^{-1} H_s S\) with \(S=\mathrm{diag}(\mathrm{scale},\mathrm{scale},1)\).

B. `_identity_motion`, `_affine_motion`, `_homography_motion`, `_from_inliers` in `camera_motion.py`. Thresholds: `SceneParameters`.

C. Matched pixel correspondences. Output: `CameraMotion` status `estimated`, `invalid`, or `unavailable`.

D. Fully implemented.

E. `test_scene_intelligence.py` camera tests. `test_homography.py` tests the separate operator-map RANSAC, not this selector.

F. Fixed seed. Image-to-image only. At most 480 frame pairs per video.

G. Standard OpenCV RANSAC. The identity-versus-affine-versus-homography gate is a project-specific heuristic.

### 5.4 Calibration reliability

A. From the docstring of `calibration_reliability`:

\[
\mathrm{reliability}=\mathrm{clamp}\big(\mathrm{inlier}\cdot e^{-\mathrm{RMS}/\rho}\cdot c\cdot s,\,0,\,1\big)
\]

with \(\rho=5\), \(c=1/(1+\log_{10}(\kappa)/\kappa_{\mathrm{ref}})\), \(\kappa_{\mathrm{ref}}=2\), \(s=\min(1,\mathrm{span}/0.2)\). Any missing input returns None. Condition must be ≥ 1.

B. `calibration_reliability` in `formulas.py`. The camera-motion condition number is the normalized one (`_normalized_condition`). The operator-map homography uses `np.linalg.cond` on the raw matrix. Those two condition numbers are not the same quantity.

C. Quality numbers already stored on `CameraMotion`. Output: a scalar in 0..1, or None. This function does not estimate a new homography.

D. Fully implemented.

E. `test_research_foundation.py`: `test_calibration_reliability_uses_supplied_numbers_and_abstains_when_one_is_missing`.

F. Not a world-coordinate accuracy. `pipeline.py` notes that \(1-\mathrm{reliability}\) is not a calibrated probability.

G. Project-specific heuristic. The code does not call it an original published formula.

### 5.5 Operator-map homography

A. `cv2.findHomography` RANSAC on operator fit pairs. RMS is the root mean square reprojection error on inliers. At least four non-collinear fit pairs. Verification also needs an independent validation point inside `max_validation_error_px`, an inlier-ratio floor, and a minimum span. In-sample error alone does not verify.

B. `estimate_homography` and `classify_projected_point` in `services/homography.py`.

C. Normalized correspondences labeled fit or validation, plus camera and map sizes. Output: `estimated` or `validation_failed`, and a projected point or `unavailable`.

D. Fully implemented. Not on the automatic path. `surveyed` stays false, so activity never converts pixels to meters.

E. `test_homography.py`: known synthetic homography, outlier rejection, collinear rejection, unstable matrix, and the rule that in-sample error does not verify. Synthetic.

F. A point outside the convex support of the calibration points is not projected. This is not the background-motion homography.

G. Standard OpenCV RANSAC plus project validation gates.

### 5.6 Velocity, acceleration, heading, smoothness — raw series

A. Usable velocity is the compensated vector when at least 60% of steps are `estimated`, the raw vector when the camera is `unavailable`, and None when more than 40% of steps are `invalid`. Median speed uses `ordered[n//2]`, the upper median, not the average of the two middle values. Frame-width speed is \(\|v\|/W\). Acceleration is the OLS slope \(\mathrm{cov}(t,s)/\mathrm{var}(t)\). Fewer than 3 pairs, or time variance \(\le 10^{-12}\), returns None. Heading is \(\mathrm{atan2}(\sum v_y,\sum v_x)\) over at least 3 non-zero velocities. Smoothness is \(\exp(-\overline{\Delta\theta}/\theta_{\mathrm{ref}})\) with \(\theta_{\mathrm{ref}}=\pi/6\). Stationary likelihood \(\exp(-s/0.02)\). Moving likelihood \(1-\exp(-s/0.05)\). Taxi band is 1 inside \([0.035, 0.35]\) frame-widths/s, linear below the low edge, and exponential above the high edge. Continuity penalizes gaps longer than twice the median \(\Delta t\). Observation reliability is median confidence times continuity, times 0.25 if more than 20% of timestamps are invalid.

Motion consistency, used as the raw heading score (`motion_consistency`):

\[
R=\frac{1}{n}\left\|\sum_i \frac{v_i}{\|v_i\|}\right\|,\quad
\mathrm{CV}=\frac{\sqrt{\frac{1}{n}\sum(s_i-\bar s)^2}}{\bar s},\quad
\mathrm{score}=\mathrm{clamp}\!\left(R\exp\!\left(-\frac{\max(0,\mathrm{CV}-0.25)}{0.5}\right)\right)
\]

The standard deviation divides by \(n\), not \(n-1\). The docstring says `cv_ref` and `cv_scale` are untuned.

B. `trajectory._summarize`, `_heading`, `_continuity`. Helpers `ols_slope`, `motion_consistency`, `trajectory_smoothness`, `band_support`, `scale_stability` in `formulas.py`.

C. Per-track samples and a camera map. Output: `TrajectorySummary`. `metric_speed_mps` is always None.

D. Fully implemented. The raw series is always computed, then the returned heading, stability, smoothness, acceleration, and median speed are replaced when `estimator != "raw"` (`trajectory.py` lines 302–310). Raw numbers are kept in `raw_*` fields. **Displacement and path length are still computed from the unfiltered steps** (`_displacement(steps)` and `_path(samples)` after that replacement).

E. `test_scene_intelligence.py` and `test_research_foundation.py`. Synthetic. They check arithmetic, not airport-video accuracy.

F. A box center is not a contact point. Image speed is not ground speed. Population moments, not sample variance.

G. Custom implementation of standard OLS, resultant, and exponential penalties. Proposed formulas, not a claimed original method.

The older feature path is still present. `activity_features._steps` uses box-center differences in frame-widths per second and a radius-1 median. `RuleActivityClassifier` consumes that series. It is not the Theil-Sen path.

### 5.7 Robust filters, camera-compensated heading, reliability weight

A. Displacements are velocity times \(\Delta t\). Chains break on a missing step or on \(\Delta t > 2\times\) the median \(\Delta t\). Nothing is interpolated.

- Median: radius 2 (5 positions). Each coordinate uses `ordered[n//2]`. Ends are not filtered. A chain shorter than 5 keeps the measured steps.
- Savitzky-Golay: only if the chain has at least 7 samples and \(\max\Delta t/\min\Delta t\le 1.5\). On each interior window of 7, a degree-2 polynomial is fit by normal equations after centering time. The reported velocity component is the linear coefficient. This is not `scipy.signal.savgol_filter`.
- Theil-Sen: for each position, pairwise slopes inside a window of radius 3 (at least 4 points). The slope is the coordinate-wise median of \((x_j-x_i)/(t_j-t_i)\). Timestamps need not be uniform.
- Noise gate: median length of successive displacement differences, and the median residual between measured and filtered steps. A step votes only if its length exceeds that noise (or \(10^{-6}\) if noise is 0).
- Direction score: weighted resultant \(R_{\mathrm{net}}=\|\sum d\|/\sum\|d\|\) over voting steps, times \(\exp(-\max(0,\mathrm{CV}_{\mathrm{rob}}-0.25)/0.5)\). Robust CV uses \(1.4826\cdot\mathrm{MAD}/\mathrm{median\ speed}\). Heading is withheld when fewer than 3 votes exist, when net displacement is below \(3\cdot\mathrm{noise}\cdot\sqrt{n_{\mathrm{votes}}}\), or when \(R_{\mathrm{net}}\le 1/3\).
- Heading reliability, only when a heading is claimed and both factors exist: \(\mathrm{clamp}(\mathrm{direction\ score}\times\mathrm{camera\ reliability}\times\mathrm{continuity})\). If camera status is not `estimated`, heading and reliability are None. Speeds are still reported.

B. `estimate_method`, `_apply_median`, `_apply_savgol`, `_apply_theil`, `_theil_slope`, `_poly_derivative`, `_direction` in `research/robust_trajectory.py`. Wired by `trajectory._summarize`.

C. Existing step records. Output: a separate `MethodEstimate`. The input steps are not mutated.

D. Fully implemented as a library. `PRODUCTION_ESTIMATOR = "theil-sen"`. Savitzky-Golay is explicitly not the default. The module says the windows were not fitted to a landing score.

E. `tests/test_robust_trajectory.py`. Synthetic `Step` lists: uniform line, quadratic derivative, irregular timestamps skip Savitzky-Golay, a gap is not bridged, jitter, stationary and reversing tracks get no heading, acceleration sign, compensated shake, missing camera withholds heading. The file says these are not airport-video accuracy tests. `test_robust_trajectory.py` asserts `PRODUCTION_ESTIMATOR == "theil-sen"`.

F. Short or irregular chains do not get Savitzky-Golay. A stationary jittering track sits near the noise scale and does not vote. `activity_hypotheses` uses `summary.heading_stability`, not `heading_reliability`, as the taxi heading term. Takeoff and landing have a separate required camera-reliability term. Displacement is not taken from the filtered series.

G. Median filter, Theil-Sen, and a local polynomial derivative are standard methods with a custom implementation. The noise gate, the one-third resultant cutoff, and the reliability product are project-specific heuristics. Comments do not call the combination an original formulation.

### 5.8 Zone association

Two rules exist.

Operator zones, used by the activity engine and by `associate_tracks`:

A. Anchor is bottom-center, normalized by frame size. `point_in_polygon` is even-odd and returns true on an edge. `choose_zone` sorts hits by priority, then area, then id. Occupancy fraction below 0.6 drops the majority type. Parking zones are STAND or APRON. Taxi zones are TAXIWAY or APRON. Runway is RUNWAY. Runway axis is the principal-axis angle and is used only when the eigenvalue ratio is at least 2. Alignment is \(|\cos(\mathrm{heading}-\mathrm{axis})|\). Entered-runway requires the first fifth of samples under 50% runway and the last fifth at least 80% runway, with at least 5 samples. `associate_tracks` also waits for `hysteresis_hits` consecutive frames. Activity does not.

B. `trajectory._sample`, `trajectory._zones`, `zones.choose_zone`, `zones.associate_tracks`, `formulas.polygon_axis`, `formulas.axis_alignment`.

C. Track boxes and operator `ZoneRecord` polygons. Output: zone id/type and `ZoneFacts`. Segmentation labels are not read.

D. Fully implemented. Empty until an operator draws polygons.

E. `test_zones.py` and `test_scene_intelligence.py` (`test_stationary_aircraft_on_a_stand_is_parked_and_an_empty_zone_abstains`). Synthetic polygons.

F. Tracks are not projected onto the reference map. AeroScapes labels are not zones. A round runway polygon has no axis.

G. Standard point-in-polygon and principal-axis angle. Priority, the 0.6 occupancy floor, hysteresis, and the enter-runway fifths are project-specific heuristics.

Research polygon association, used only by `evidence_from_frames` / `ResearchPipeline`:

A. Smallest polygon area containing the anchor. Edge hits are not reliable. Equal area and different labels abstain.

B. `associate_zone` in `formulas.py`.

D. Implemented, and not called by `SceneActivityEngine`.

E. `test_research_foundation.py`: `test_zone_association_picks_the_smallest_polygon_and_abstains_on_ties`.

G. Project-specific smallest-area rule on top of even-odd containment.

### 5.9 Evidence fusion, temporal consistency, abstention

A. `score_hypothesis`:

\[
\mathrm{support}=\sum w_i s_i\big/\sum w_i,\quad
\mathrm{conflict}=\sum w_i c_i\big/\sum w_i,\quad
\mathrm{score}=\mathrm{clamp}(\mathrm{support}-1\cdot\mathrm{conflict})
\]

A required term with support None drops the whole hypothesis. `decide_activity` abstains on an empty set, on every hypothesis incomplete, on a tie of different names, or if the best score is below `activity_threshold` 0.6. `fuse_activities` then keeps a hypothesis only if its score is at least the class threshold (0.62 or 0.78). `SceneActivityEngine` also requires the full-segment label to win at least 2 windows and 80% of windows, and to last the class minimum duration. `commit_activities` holds the current label until a legal successor lasts `confirm_windows`. Allowed transitions are `ALLOWED_TRANSITIONS`. Parked cannot go directly to takeoff or landing.

Directed motion for takeoff uses moving likelihood, heading stability, and positive acceleration. Landing uses deceleration or an entered-runway flag. Parked motion uses stationary likelihood and a short path.

B. `score_hypothesis`, `decide_activity` in `formulas.py`. `activity_hypotheses`, `fuse_activities`, `commit_activities`, `SceneActivityEngine._segment_intervals` in `scene_engine.py`.

C. A `TrajectorySummary`. Output: an activity name or `unknown`, plus a score. The engine caps a committed non-unknown score at 0.95.

D. Fully implemented in source. Not reflected in the saved activity JSON.

E. `test_research_foundation.py` (`test_activity_confidence_abstains_without_required_evidence_and_does_not_fill_a_default`), `test_scene_intelligence.py` (illegal jumps, unverified homography never reports metric speed). `test_activity.py` covers the older rule classifier and asserts that development scores do not establish accuracy. Synthetic.

F. Scores are not calibrated probabilities. A missing required channel is not treated as zero. Thresholds are not fitted. `evaluate_against_annotations` forces `accuracy_established` false. Fewer than two annotators or fewer than 20 labels is reported as not a validated accuracy.

G. Project-specific evidence heuristic. Not described as an original published classifier.

The rule classifier still abstains with fixed phrase scores: parked 0.86 and taxiing 0.84 only when every boolean cue passes, otherwise “Cues are contradictory” or “Independent cues are incomplete” with score at most 0.4. That path does not use the fusion formula. It is what the files on disk contain.

### 5.10 Segmentation losses

A. Per-pixel cross-entropy, ignore index 255. A fully ignored target returns zero loss. Optional boundary weight \(1+3\cdot\mathbf{1}_{\mathrm{edge}}\), where an edge is a 4-neighbor class change among non-ignored pixels. Optional soft Dice \(1-\mathrm{mean}_c(2I_c+1)/(D_c+1)\) over classes with a positive denominator. Class weights, when enabled, are ENet-style \(1/\log(1.02+f_c)\), then divided by their mean. Image sampling weight is the maximum class weight present in that image.

B. `segmentation_loss`, `_soft_dice`, `_boundary` in `research/segmentation/experiment.py`. `class_weights_from_counts` in `class_balance.py`. Called from `supervised.py` during training.

C. Logits and an integer mask. Output: a scalar loss. Reported metrics are mean IoU and mean Dice over classes whose union is positive, plus pixel accuracy.

D. Fully implemented. The shipped v2 run used cross-entropy plus Dice, without class weights, balanced sampling, or the boundary term (`training-config.json`).

E. `test_segmentation_experiment.py` and `test_avseg_v2.py` on synthetic tensors (ignore index contributes 0; a rarer class gets a larger weight). The AeroScapes test numbers in section 4 are the real-data scores.

F. mIoU ignores classes with an empty union, so a class that is never present does not reduce the mean. Smoke runs are not AVSS scores. AeroScapes masks contain zero ignore pixels (`diagnosis.json`).

G. Standard cross-entropy and soft Dice. The boundary multiplier and the 1.02 ENet-style weight are that weighting scheme, not a new loss. The v2 network trained with them is a project architecture.

---

## 6. Sprint 7.1 Implementation Status

**Verdict: the robust estimator is in the production source path. It is not in the persisted activity reports. The one real-clip comparison does not establish landing accuracy.**

### 6.1 What is wired

`PRODUCTION_ESTIMATOR = "theil-sen"` (`robust_trajectory.py` line 32).

Call chain:

- `activity_jobs.py` line 29: `ENGINE = SceneActivityEngine()`. The constructor default is `estimator=PRODUCTION_ESTIMATOR` (`scene_engine.py`).
- `activity_report` calls `ENGINE.classify`.
- Callers: `analysis_jobs._record_activity`, the activity router, and dataset evaluation.
- `classify` calls `split_tracks(..., estimator=self.estimator)`.
- `_summarize` replaces heading, heading stability, smoothness, acceleration, and median speed when the estimator is not `"raw"`.

`scripts/scene_intelligence_report.py` uses the default engine. `scripts/robust_trajectory_report.py` runs all four estimators on purpose and wrote `data/research-experiments/robust-trajectory-sprint71.json`.

The fingerprint in `_fingerprint` includes `SCENE_VERSION` (`"scene-intelligence-1.1"`). A new request will not reuse a `temporal-rules-1` file. None of the 19 activity JSON files contain the string `scene-intelligence-1.1`.

### 6.2 Anchor choice

From `robust-trajectory-sprint71.json` `anchor_comparison`, analysis `d7296e71-372f-4271-8c63-fe25e380f9b3`:

| Anchor | Position-noise scale | Path / net | Voting resultant |
| --- | ---: | ---: | ---: |
| Box center (used for velocity) | 5.191 px | 2.092 | 0.510 |
| Bottom-center (zone anchor only) | 7.221 px | 2.223 | 0.472 |

`selected_motion_anchor` is `center`. The selection reason says this clip does not make the bottom-center the physical contact point. Zone association still uses the bottom-center. That split is in `trajectory._steps` versus `trajectory._sample`.

### 6.3 Estimator comparison on track 6

Numbers read from `methods.*.track_6[0]` in `robust-trajectory-sprint71.json` for this audit. Window 4.605–10.01 s. Thresholds were not fitted (`thresholds_fitted_to_this_clip: false`).

| Estimator | Recorded activity on that row | Landing hypothesis score | Heading stability | Smoothness | Median speed px/s | Acceleration frame-widths/s² |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| raw | unknown | 0.7168 | 0.0425 | 0.2051 | 166.58 | −0.1627 |
| median | unknown | 0.7468 | 0.1963 | 0.2736 | 137.74 | −0.1438 |
| savgol | landing | 0.8098 | 0.5142 | 0.4867 | 139.91 | −0.1288 |
| theil-sen | unknown | 0.7734 | 0.3253 | 0.6034 | 147.74 | −0.1389 |

Savitzky-Golay is the only row whose activity field is `landing`, and the only landing score above 0.78. The evaluation block for **every** estimator, including Savitzky-Golay, still has `abstention_rate` 1.0, `coverage` 0.0, landing support 2, landing recall **0.0**, precision null, F1 null, and confusion cell landing→unknown = 2. The full-segment score and the committed intervals that evaluation scores are not the same object. The research note says the temporal commit still abstains, including because the observation is shorter than the landing minimum, and that Savitzky-Golay did not run on every chain. This audit confirmed the evaluation numbers for Theil-Sen in full and the abstention/coverage scalars for the other three.

Camera counts on that clip: estimated 148, invalid 14, unavailable 3. Annotators: 1. Annotations: 2. `accuracy_established: false`.

### 6.4 Code that still uses the old series

| Site | Behavior |
| --- | --- |
| `trajectory._summarize` before the `estimator != "raw"` block | Computes `_heading` and `motion_consistency` and stores them as `raw_*` |
| `_displacement` and `_path` | Unfiltered steps and samples, even when Theil-Sen replaced the velocity list |
| `scene_engine.run_ablations` | A and B call `RuleActivityClassifier`. B rewrites speeds through `compensate_motion` and a radius-1 median |
| `scene_engine._apply_trajectory_veto` | `split_tracks(..., estimator="raw")` |
| `activity_features.extract_motions` | Box-center speed, radius-1 median, no Theil-Sen, no background homography |
| `pipeline.evidence_from_frames` and `ResearchPipeline` | Box-center `compensate_motion` and `decide_activity`. No `estimate_method` |
| `schemas/activity.py` `CLASSIFIER_VERSION` | Still the string `temporal-rules-1` |
| Every file in `data/activities/` | Written by the rule classifier |

`SceneActivityEngine(estimator="raw")` is the explicit way to keep the Sprint 7 heading formula. The production default is not that call. `heading_reliability` is computed and can be printed. The activity score uses `heading_stability`.

### 6.5 Incomplete relative to a “robust trajectory is done” claim

- Saved analyses are the old classifier. The source is ahead of the artifacts.
- The only non-synthetic comparison is one development clip, and landing recall is 0 for every estimator.
- Displacement and path length ignore the filtered series.
- The bottom-center was measured and rejected for velocity on this one clip. It remains the zone anchor.
- Savitzky-Golay is implemented and compared. It is not the production estimator.
- Thresholds were not refit, which is the correct scientific choice on one clip, and it also means the estimator change did not produce a committed landing.

---

## 7. Datasets and Ground Truth

Counts below were taken from the local tree on 2026-12-02. Authorization flags were not changed.

### 7.1 AeroScapes — present, training-eligible, not an airport-surface set

| Item | Value |
| --- | --- |
| Images | `backend/data/external/aeroscapes/aeroscapes/JPEGImages`: **3,269** `.jpg` |
| Masks | `SegmentationClass`: **3,269** `.png` |
| Official lists | `ImageSets/trn.txt` 2,621 lines; `val.txt` 648 lines. No official test list |
| Manifest | `data/segmentation-datasets/aeroscapes-seg-0.1.0/dataset.json`: 3,269 samples, train **2,411**, val **210**, test **648** |
| Source | GitHub `ishann/aeroscapes`. Citation recorded: Nigam, Huang, and Ramanan, WACV 2018 |
| License | CC BY-SA 4.0. `trainingUse: allowed`, `redistribution: allowed`, `commercialUse: allowed`, `trainingBlocked: false`, `mappingVerified: true`, `scoringBlocked: false` |
| Classes | 12 ids: background through sky, as in section 4. `officialAvssClassIds: false`, `notAvss: true` |
| Split | Official val is renamed to **test** (648). Validation is cut from official train by sequence, seed **4101**, about 15% of train sequences. A sequence cannot sit in two splits. `physicalCamerasKnown: false` |
| Eligibility | This is the training set for AirportVision-Seg. It is not an AVSS score |
| `measuredAccuracy` on the dataset header | null. The train report separately stores the test mIoU and sets `benchmarkClaimed` false |

The vendored `backend/docs/aeroscapes-source/README.md` says the public set has 3,269 images of 720p and ground-truth masks for **11** classes, and it does not list names. The implementation uses **12** ids, with background as id 0, and `dataset.json` cites Figure 2 of the paper for that order. `prepare_aeroscapes.py` rejects mask values outside 0–11. Those two counts are a documentation discrepancy. The code and the manifest agree on 12. This audit did not re-open the paper figure.

Leakage controls that are implemented: sequence grouping, seed 4101, and a held-out official val used only as test. `physicalCamerasKnown` is false, so “sequence” is not a confirmed camera. Distribution shift toward aerial drones and roads, and away from airport surfaces, is the dominant scientific limit. Background, vegetation, and road are 92.2% of training pixels (`diagnosis.json`).

### 7.2 AVSS — masks local, training blocked

| Item | Value |
| --- | --- |
| Export | `data/segmentation-datasets/avss-seg-0.1.0` |
| Masks | **2,596** `.png` |
| Header | `sampleCount` 2596, `trainingUse` **unresolved**, license empty, `mappingVerified` false, `groupsConfirmed` false, `trainingBlocked` true, `scoringBlocked` true, `measuredAccuracy` null |
| Readiness | `qa/readiness.json` status **BLOCK** |
| Class map | 20 proposed names in `semantic-classes-0.1.0.json` through `0.1.2`, all `verified: false`. Names include runway, apron, and plane. They are not model outputs |
| External LabelMe | Folders 001, 002, 003, 004, and 006 under the operator’s OneDrive desktop were present at audit time (755, 735, 199, 239, 668 jpg/json pairs). Folder 005 is absent. `avss-seg-0.1.3` is absent |

On-disk seed-4101 split in that export: train 001+002+003 = 1,689, val 006 = 668, test 004 = 239. `usableForScoring` false. A different assignment exists only in audit JSON and was not written into a dataset directory.

`qa/leakage.json`: 2,596 frames hashed, `crossSplitPairs` 0, closest cross-split hash distance 13, `camerasConfirmed` false. Folder names are not treated as cameras. Filename prefixes disagree with folder names. Class coverage is incomplete on every split: `bus`, `container`, and `security post` are painted only in folder 003; `boarding bridge` only in 004.

`data/research-experiments/avseg-real-v1/report.md` is a read-only recount: training was not started and no score was produced. `docs/avss-academic-use-determination.json` records `academicUseAuthorized` false. Sister sets AGVS-S, AGVS-VSS, ASS, and AFTD appear only as saved HTML under `backend/docs/avss-source-evidence/`. Their images are absent.

This blocked state is intentional. Do not flip `trainingUse`.

### 7.3 Aircraft detection — `aircraft-v1`, not a trainable split

`data/detection-datasets/aircraft-v1`:

- **21** jpg, 1280×720, stride 15, from upload `31130fff-9bf7-4cfd-93b4-22b57b714ce2.mp4` (Commons MiG-29K / Vikrant).
- License string: GODL-India, retrieved 2026-11-20.
- Class list: `aircraft`. Format: YOLO `.txt`.
- All **21** samples `split: unassigned`. **1** verified-empty negative (`f000000`). **20** unlabeled, `boxCount` 0, no label file.
- One camera group. The splitter’s own rule puts every frame of a single group into train and leaves val and test empty rather than cutting a video apart. Export refuses unlabeled frames.
- The Dataset Studio UI, observed in the browser, matches this: “1 of 21 frames labeled or verified empty,” 20 unlabeled, 0 needs review, frame 0 “Verified empty.”

This is extracted frames plus one reviewed empty frame. It is not a train/val/test set. It must not be used to fine-tune YOLO.

### 7.4 Detection-quality set — `airport-recall-eval`, not approved ground truth

`data/detection-datasets/airport-recall-eval`:

- **24** jpg and **24** YOLO txt, from upload `2970e09d-d1f1-4f4a-939a-975ed5c290c4.mp4`, 1440×1080.
- Class id 0 (`aircraft`). **71** box lines. Manifest `boxCount` matches the files.
- Split: **18** `val` (`recall-validation`), **6** `test` (`recall-held-out`). No train rows.
- Every sample: `reviewState` needs-review, `labelOrigin` **detector-prelabel**, `evaluationApproved` **false**.
- `trainingUse` not-applicable, license `local-upload`.
- `data/evaluations/recall-strategy-selection.json`: `approvedValidation` **0**, `validationMetrics` null, `heldOutMetrics` null, `accuracyStatus` **unverified**.

These boxes are detector prelabels. They are not ground truth. Scoring them as truth would leak the detector into the metric.

### 7.5 Activity labels — one partial clip

`data/datasets/commons-mig29k.json`: one video, split **unassigned**, `annotationStatus` **partial**, GODL-India.

`data/annotations/commons-mig29k.json`: **2** human intervals. Both are `landing`, 3.578–6.634 s, annotator `annotator-01`, `independentLabel` true, `transitionReviewed` false. They are the same interval written twice, not two annotators and not two events. The Evaluations page displays both rows and the sentence “2 independent labels across 1 recording session.” That sentence overstates independence.

No other annotation file is in `data/annotations`. Inference uploads (25 MP4s) are not labels. Several uploads share exact byte sizes; this audit did not hash them, so duplicate files are possible and not proven.

### 7.6 Synthetic fixtures

| Path | Contents |
| --- | --- |
| `data/research-experiments/avseg-smoke-4.1f/synthetic` and `avseg-smoke-finalize/synthetic` | `datasetId` `synthetic-smoke`, 4 images and 4 masks each. Smoke only. `benchmarkClaimed` false, `measuredAccuracy` null, best val mIoU 0.0 |
| `data/reference-maps/synthetic-grid.json` | 640×360 grid. `surveyed` false |
| `frontend/public/samples/test-pattern.mp4` | Generated color clip, not surveillance |
| `data/imports/media` | Only `.gitkeep` |

### 7.7 How to read the splits

| Data | Train | Val | Test | Inference-only |
| --- | --- | --- | --- | --- |
| AeroScapes segmentation | 2,411 | 210 | 648 (official val, renamed) | — |
| AVSS export | 1,689 recorded, scoring blocked | 668, blocked | 239, blocked | — |
| `aircraft-v1` | none assigned | none | none | 21 extracted frames |
| `airport-recall-eval` | none | 18 unapproved prelabels | 6 unapproved prelabels | — |
| Activity labels | none | none | none. The one clip is `unassigned` | 25 uploaded MP4s |
| Harborfield | — | — | — | Scripted scenario, not video |

---

## 8. Experimental Results

Every number below is copied from a file. AeroScapes scores and AVSS are different datasets. Ablation validation is not the 30-epoch test. Detection timings are not accuracy.

### 8.1 Segmentation — measured on AeroScapes, `benchmarkClaimed` false

| Run | Split | Frames | mIoU | Dice | Pixel accuracy | Source |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| v1 test | test | 648 | 0.16276987979887514 | 0.21510617999239925 | 0.6667732486018428 | `aeroscapes-avseg-v1/evaluation.json` |
| v1 best val | val | — | 0.15294689974515996 | 0.18859976653956248 | 0.6216712043398902 (inside the v1 checkpoint) | `train-report.json` best epoch 9 of 17; checkpoint metric |
| v2 test | test | 648 | 0.39371280568316364 | 0.48608241923300793 | 0.8310569127400717 | `aeroscapes-avseg-v2/evaluation.json` |
| v2 selected val epoch | val | — | 0.3536001483656938 | 0.41896516835307396 | 0.8986849285307384 | `training-history.json` epoch 27, and the production checkpoint’s `metric` field |

`deltaMiou` in `comparison.json` is 0.2309429258842885. Seed 4101. Selection on val, test scored once. `airportClassesClaimed` false.

### 8.2 Segmentation ablations — measured on val only, 4 epochs, not the test set

`aeroscapes-avseg-v2-study/selection.json`, `testScored: false`. Rule: highest val mIoU; if the top two differ by less than 0.005, break the tie on seven rare classes. Chosen: **ce-dice**.

| Variant | Best epoch | Val mIoU | Val Dice | Val pixel acc | Rare-class val IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| ce | 2 | 0.2226920938913157 | 0.2644387104478226 | 0.8072965531122117 | 0.0004293071688939216 |
| ce-dice | 2 | 0.26585129213386355 | 0.3134969207187266 | 0.8599898747035435 | 0.015003219610038324 |
| weighted-ce-dice | 2 | 0.2125212387216461 | 0.27558775472199487 | 0.7473945617675781 | 0.038838309259129754 |
| balanced-ce-dice | 3 | 0.22583453357224406 | 0.2732575622868844 | 0.8020951770600818 | 0.006060492878622676 |
| weighted-ce-dice-boundary | 2 | 0.24159774106301699 | 0.31583008805672785 | 0.7369503021240235 | 0.07521132559201549 |

These are not the 30-epoch test numbers. The final training config matches `ce-dice` and was then trained up to 30 epochs. No ablation test mIoU exists.

### 8.3 AVSS segmentation metrics — unavailable

No AVSS mIoU, Dice, or pixel accuracy is stored. Smoke mIoU 0.0 is synthetic and `benchmarkClaimed` false.

### 8.4 Detection precision / recall / F1 — unavailable

`recall-strategy-selection.json` and `docs/sprint-5-3-selection.json`: `validationMetrics` null, `heldOutMetrics` null, `accuracyStatus` unverified, approved validation frames 0 of 18, held-out frames 6.

Runtime diagnostics, not accuracy:

| Artifact | What was timed | Result |
| --- | --- | --- |
| `sprint-5-3-selection.json` | Warm 30-frame prefix, full frame | 2.5189 s, 0 internal gaps |
| Same file | Interval 8 / interval 4 | 3.9932 s with 22 gaps / 5.4534 s with 20 gaps |
| `docs/sprint-5-airport-prefix.json` | 30 frames, 1440×1080 | 35.157 s, 0.853 fps, 98 detections. Note: not an accuracy score |
| `docs/sprint-5-1-profile-after.json` | Scheduled interval 8, 30 frames | 16.000 s inference, 1.875 fps, 83 detections |
| `docs/sprint-5-e2e.json` | 4 frames | 13.561 s, 0 detections. Note: not an accuracy score |

MiG-29K sweeps under `data/diagnostics/` record gaps and milliseconds for YOLO11n/s/m at 640 and 960. They do not contain precision, recall, or F1. `test_detection_benchmark.py` forbids ranking models by detection count.

### 8.5 Activity precision / recall / F1 — measured on 2 duplicate labels, accuracy not established

`data/evaluations/5494d614-ed56-41b4-bda7-c384d38670b7.json`, dataset `commons-mig29k`, split unassigned, protocol `activity-eval-1`:

- `labelCount` 2, `accuracyEstablished` false, `statisticallyMeaningful` false.
- Landing support 2. Confirmed and provisional landing recall **0.0**, precision null, F1 null, `predictionCoverage` 0.0.
- Combined: landing recall 0.0, `abstentionRate` 1.0, `predictionCoverage` 0.5, `matchedCount` 1.
- Parked, taxiing, and takeoff support 0, so their precision, recall, and F1 are null.

`scene-intelligence-sprint7.json` and `robust-trajectory-sprint71.json` repeat `accuracy_established: false`, `annotation_count` 2, `annotator_count` 1. Sprint 7.1 evaluation, all four estimators: abstention rate 1.0, coverage 0.0, landing recall 0.0, confusion landing→unknown = 2. That is one development clip, not a test set.

### 8.6 Seeds and reproducibility of the segmentation run

- Seed 4101 is in the dataset header, the v2 training config, the protocol, the selection study, and the production checkpoint.
- The production v2 file matches research `best.pt` by SHA-256.
- The checkpoint records the validation metric it was selected on. The test metrics live in `evaluation.json`, not in the checkpoint’s `measuredAccuracy` field (that field is null).
- Weights, the training history, and the videos are gitignored. There is no git commit. A third party cannot reproduce the run from a clone of the source alone.
- Randomness in camera-motion RANSAC is seeded with `cv2.setRNGSeed(0)`. Activity thresholds are constants, not a fitted seed.

### 8.7 What must not be combined

Do not average AeroScapes mIoU with any airport-surface claim. Do not treat the 4-epoch val mIoU as the test score. Do not treat detection counts or FPS as precision. Do not treat the duplicate landing pair as two independent events. Do not treat Harborfield scripted “landing” events as labels.

---

## 9. Frontend and UI Status

Browser pass: 2026-12-02, `http://127.0.0.1:5173` with the API on port 8000. Desktop viewport only. No mobile viewport was tested. No video was uploaded and no analysis job was started during the pass.

The shell is a light workspace. Page background `#f8fafc`, panels `#ffffff`, ink `#0f172a`, accent `#2563eb` (`frontend/src/index.css`). A full professional redesign of every surface is not done. The Harborfield schematic and the calibration grid are still dark canvases inside the light shell.

| Surface | Observed state |
| --- | --- |
| Navigation rail | Present. Overview, Video Analysis, Dataset Studio, Airport Map, Evaluations, Settings. Buttons have `aria-label` and `aria-current`. Tooltips on hover/focus. 68 px, icon only |
| Video Analysis | Empty state is clear. Browse MP4, test pattern, and a list of stored jobs are present. Original/Annotated/Fullscreen disabled with no video. Copy says upload is analyzed automatically |
| Right inspector | Tabs Objects, Layers, Events, Properties. Empty-state text: “Simulation view. No analysis job yet.” |
| Overview | Light. Simulated aircraft cards, runway occupancy, scripted events tagged SIMULATED. Pipeline card says project-to-schematic is not running |
| Dataset Studio | Works. Dataset “Airport aircraft v1.” Counts match disk: 21 frames, 1 verified empty, 20 unlabeled. Next moved from frame 0 at 0.000 s to frame 15 at 0.501 s and the status changed from “Verified empty” to “Unlabeled.” Image stage is a dark letterbox. “Suggest boxes with YOLO11n” is present |
| Airport Map | Dark schematic (`#07140f` family in `AirportMap.tsx`) with a light inspector. Banner: markers are simulated tracks and are not real coordinates. Calibrate, Real map, Evaluate, Dataset buttons are present. Scenario clock remains under the map |
| Evaluations | Light. Headline “Accuracy not established.” Shows the two identical landing rows. Run evaluation disabled. Form says predictions stay hidden until labels exist |
| Settings | Light page, dark calibration grid, status “unconfigured” with no video. Advanced settings dropdowns show **YOLO11N, image size 640, confidence 0.25, analysis mode Detection + Tracking**, while the caption says the server is **YOLO11M, 960, confidence 0.20, combined**, and that a normal upload does not use the form. A “YOLO11m 960” chip sits beside the YOLO11N dropdown. This is confusing and matches `DEFAULT_DETECTOR` versus `config.py` |
| Automatic upload-to-analysis | Implemented in the client: `VideoPanel` posts the file and attaches `analysisId` when the server queues a job. Not exercised with a new file in this audit. “Run with these settings” is a second, manual job |
| Playback and export | Controls exist. Not exercised without a selected video |
| Loading / empty / error | Scenario loading state was visible briefly, then the app became ready. Video empty state and evaluation empty state are real copy, not placeholders. API-offline behavior was not retested; the code falls back to `/scenario.json` |
| Accessibility | Rail buttons are named. Focus-visible outline exists, and `prefers-reduced-motion` disables the pulse animation. The Evaluations accessibility tree contained comboboxes with an empty accessible name. Many controls rely on nearby text rather than `<label>` |
| Dead code | `Header.tsx` and `SimulationBanner.tsx` are not imported |

Workflow chips on the video page (Upload, Detect, Zones, Activity, Evidence) are mode switches. Upload sets the view mode; it does not open the file picker. Activity and Evidence both set the tracks view. That is easy to misread as a pipeline the user must step through. The server pipeline does not wait for those clicks.

Responsive behavior in code: a 1100 px inspector drawer on video and map; Dataset Studio stacks at the `xl` breakpoint. Not verified in a mobile viewport.

Component tests: none. Vitest covers `frontend/src/lib` only (11 files, 38 tests).

---

## 10. Test and Reliability Results

Commands run on 2026-12-02. Python 3.12 venv at `backend/.venv`. torch `2.11.0+cu128`.

| Check | Command | Exit | Result |
| --- | --- | --- | --- |
| Backend tests | `backend\.venv\Scripts\python -m pytest -q --tb=line` | **1** | 214 tests collected across 32 files. The failure summary named exactly two failures. No `xfail` marks exist. Conditional `pytest.skip` exists only for missing weights, a missing checkpoint, or OpenCV being unable to write an MP4; the failure summary did not list skips |
| Frontend tests | `npm test` (`vitest run`) | **0** | 11 files, 38 tests passed, about 0.5 s |
| Frontend typecheck and build | `npm run build` (`tsc -b && vite build`) | **0** | Built in 1.88 s. JS bundle 384 kB, gzip 113 kB |
| API smoke | `GET` health, contract, runtime, scene capabilities, scenario, datasets, analyses | 200 | See section 2.4. No video was submitted |
| Checkpoint load | CPU `torch.load` of both segmentation checkpoints; strict load of v2 into `AirportVisionSegV2`; 64×64 forward; Ultralytics load of YOLO11n/s/m | 0 | v2: 5,453,804 parameters, 0 missing keys, forward `(1, 12, 64, 64)`. YOLO parameter counts in section 4. CUDA available, RTX 5070 Ti |
| Dataset counts | Directory glob | 0 | AeroScapes 3,269/3,269; AVSS masks 2,596; `aircraft-v1` 21 jpg; recall set 24 jpg |
| Checkpoint identity | SHA-256 | 0 | Production v2 equals research `best.pt`. Production v1 equals research v1 `best.pt` |
| Training | Not run | — | Skipped on purpose |
| Full-video reprocess | Not run | — | Skipped on purpose. Opening a stored job in the UI would recompute activity |
| Mobile UI | Not run | — | Desktop browser only |
| Lint | Not run | — | `oxlint` exists as `npm run lint` and was not executed |

### 10.1 The two failing tests

Both failures are assertion text that no longer matches the implementation. The guards they care about still exist.

1. `tests/test_avss_import.py::test_import_groups_sequences_and_keeps_masks_provisional`  
   Expected `DetectionDatasetError` matching `provisional AVSS`.  
   Actual message: `2 frames still have unverified boxes (s1-cam-b-f000000, s2-cam-a-f000000). Review and save them in Dataset Studio before export. They are not verified ground truth.`  
   Export still refuses. The refusal now fires on unverified boxes (`detection_dataset.py`) before, or instead of, the older “provisional AVSS” sentence. `avss_import.py` still contains the sentence “Boxes are provisional AVSS conversions.”

2. `tests/test_detection_dataset.py::test_frame_extraction_samples_by_stride_and_keeps_provenance`  
   Expected `labelBoundary` to start with `Bounding boxes come only from operator-supplied`.  
   Actual `LABEL_BOUNDARY` in `schemas/detection_dataset.py`: “Bounding boxes that count as ground truth come only from operator-saved YOLO label files. Activity interval labels are not copied. Detector prelabels stay unverified until they are saved and approved.”  
   The rest of that test (stride, provenance, unlabeled status) is after this assert, so this audit cannot claim those later asserts ran.

These are real test failures. They are string drift, and they should be fixed by updating the tests to the current sentences or by restoring the old sentences if a caller depends on them. They do not show that YOLO or the segmenter failed to load.

### 10.2 Other reliability notes from reading the code

- Analysis JSON is rewritten on every progress callback, under a lock, via temp file and replace. A crash mid-video resumes from frame 0, not from the last frame.
- Export job ids are memory-only.
- Activity errors do not fail the job. A silent `unknown` can mean “the engine abstained” or “activity threw and the old file is still what the UI will recompute.”
- Segmentation CUDA failure fails the whole job. Detection CUDA OOM does not.
- `max_camera_pairs = 480` drops the tail of a long video from the motion estimate.
- Upper-median (`n//2`) is not the conventional even-count median. Population CV divides by \(n\). Both are documented in code. They are easy to mis-compare with a textbook formula.
- Filtered trajectory velocities do not feed displacement or path length.
- `heading_reliability` does not enter the activity score.
- The contract’s knot thresholds are dead.
- Detector confidence passed to YOLO is the tracker floor, then boxes are filtered again. NMS behavior is not the published confidence.
- One camera group cannot be split across train and test. With the only registered activity video, a detection split would put every frame in train. That is a leakage control and also means there is no held-out detection set until a second camera exists.
- Duplicate activity labels with `independentLabel: true` will inflate support counts. The evaluator does not notice that the intervals are identical.
- `scene_capabilities` says no mask is produced while the job writes masks.
- Health and the contract describe a pipeline the runtime does not use. `test_pipeline.py` locks `implemented: false`. The staleness is tested in, not accidental.

---

## 11. Critical Technical Debt

Priority is about correctness and whether a result can be believed. Complexity is S (about a day), M (a few days), L (more than a week, or blocked on new labels).

### P0 — blocks a correct result or will be reported as fact when it is not

| Issue | Evidence | Impact | Recommendation | Depends on | Size |
| --- | --- | --- | --- | --- | --- |
| Activity artifacts are the old classifier while the source claims Theil-Sen / `scene-intelligence-1.1` | 19/19 activity JSON files are `temporal-rules-1`. `ENGINE = SceneActivityEngine()`. Fingerprint includes `SCENE_VERSION` | Anyone opening a saved file, or trusting a previous evaluation, is reading the rule baseline. The next API read will recompute and can surprise a demo | Recompute activity for stored jobs in a controlled run and write the new version. Until that file exists, do not present saved activities as Sprint 7.1 output | CPU time on the stored videos. Do not fit thresholds on the MiG clip while doing it | M |
| Activity “accuracy” would be fabricated from two copies of one interval | `annotations/commons-mig29k.json`; evaluation JSON; Sprint 7.1 confusion landing→unknown = 2; recall 0 | A demo that quotes precision or F1 is false. The UI calls the two rows “independent labels” | Keep the abstention. Deduplicate the interval. Require a second annotator and a second session before any accuracy sentence. The code already refuses to set `accuracyEstablished` | Human labeling. Do not auto-label | M |
| Detection quality is unmeasured, and the recall set is detector prelabels with `evaluationApproved: false` | `airport-recall-eval` manifest; `recall-strategy-selection.json` | Choosing YOLO11m, tiling, or a confidence from box counts or from those txt files leaks the detector into the decision | Leave the selection unverified. Approve boxes only after a human edit. Score val, then look at the 6 held-out frames once. Do not train | Operator time on 24 frames | M |

### P1 — harms model quality, research validity, or reliability

| Issue | Evidence | Impact | Recommendation | Depends on | Size |
| --- | --- | --- | --- | --- | --- |
| Status APIs describe a different system than the job | `health.py` `pipeline_implemented: False`, `mode: simulation`. `build_contract` uses `yolo_weights` / 640 and `temporal_rules` with knot fields. Live runtime is YOLO11m / 960 / combined. `scene_understanding.scene_capabilities` note says no mask is produced | The next architect, and the Overview card, will plan against the contract | Make contract and health report the runtime, or rename them so they cannot be read as job status. Update `test_pipeline.py`, which currently locks the stale flag. Fix the scene note | None | S |
| Two motion systems and two zone rules | `RuleActivityClassifier` + `activity_features` versus `SceneActivityEngine`. `associate_zone` versus `choose_zone`. Box center versus bottom-center. Hysteresis in the API and not in activity | Ablations and the live engine can disagree, and a reader can cite the wrong one | Keep one production path. Mark the rule classifier and `ResearchPipeline` as ablation-only in the API version string. Document the two anchors as a measured choice, not as two silent defaults | The recompute in the P0 row | S |
| `heading_reliability` is unused in the score, and displacement ignores the filter | `activity_hypotheses` uses `heading_stability`. `trajectory._summarize` calls `_displacement(steps)` after replacing velocities | Sprint 7.1 can look more effective in a feature table than in the committed label. Path length does not match the smoothed series | Either feed the filtered displacement into the features that claim to use it, or stop reporting filtered and raw displacement as if they were the same | Synthetic tests already exist; extend them | S |
| AeroScapes v2 does not see drone, boat, or animal, and val-epoch rare-class IoU is 0 for car | comparison.json `stillBelow0.05Iou`; epoch 27 `valClassIou` indexes 3–6 are 0; test car IoU 0.594 | Mean mIoU 0.39 is dominated by background, vegetation, road, and sky. It is a real gain over v1 and a weak rare-class model | Report per-class IoU beside the mean. Do not retrain until the question is “rare classes” rather than “airport surfaces.” Airport surfaces are not in this label set | A decision that rare-class IoU matters | M if retraining, S if the decision is to stop |
| AVSS airport surfaces are blocked, correctly | `avss-seg-0.1.0/dataset.json`, readiness BLOCK, academic-use JSON | There is no runway/apron/aircraft segmentation model, and the UI can still be read as if Scene mode were an airport parser | Keep the block. Say in the Scene panel that the mask is AeroScapes. Do not approve the map in order to get a number | License and a verified class map, which this audit must not invent | L, and maybe never |
| No git history and gitignored weights | `git status` at audit start: no commits. `.gitignore` ignores `*.pt` and `research-experiments` | The v2 result is reproducible on this disk and not from a clone | Make an initial commit of source and the small docs JSON. Publish weights and the AeroScapes split manifest by a method the CC BY-SA terms allow. Do not commit uploads or the GODL clip without checking that license | A hosting decision | S for the commit, separate from data publication |
| Settings form defaults contradict the server | `detectorConfig.ts` `DEFAULT_DETECTOR`; browser Settings screen | “Run with these settings” launches YOLO11n at 640 in detection mode, not the automatic YOLO11m combined job | Initialize the form from `GET /api/pipeline/runtime` | None | S |
| Single-group detection split cannot create a test set | `detection_dataset` split rules; `aircraft-v1` is one session and unlabeled | Any future training on one video memorizes that camera | Do not train. Add a second camera before a split is meaningful | More footage and boxes | L |
| Long-video camera motion is truncated at 480 pairs | `SceneParameters.max_camera_pairs` | Activity on a several-minute clip silently loses the tail | Record how many pairs were dropped on the activity report. Raise the cap only after timing it | None for the report field | S |
| Segmentation has no CPU fallback, and activity errors are swallowed | `aerial_segmentation.py` versus `detector.py`; `_record_activity` | A GPU fault fails the job after a long decode, or activity fails and the UI still says completed | Surface `activity_error` in the inspector. Decide explicitly whether segmentation OOM should fall back | None | S |

### P2 — important, not a wrong number by itself

| Issue | Evidence | Recommendation | Size |
| --- | --- | --- | --- |
| README and the opening of `research-scene-intelligence.md` are stale | README ends at Sprint 4.1C. The research doc’s first page says camera motion is a pass-through | Replace the README status section with the runtime path and the AeroScapes class list. Point the research doc’s opening at Sprint 7.1 | S |
| Two failing tests | Section 10.1 | Update the expected strings | S |
| Analysis JSON rewritten every progress callback | `analysis_jobs` progress handler | Write progress less often, or store frames separately, before processing hour-long video | M |
| Export jobs are memory-only | `export_jobs.py` | Persist export records next to the MP4 | S |
| Harborfield clock under a real video, and under the empty player | Browser pass; `TimelineBar` | When no scenario is being demonstrated, show the video clock only | S |
| Dark map and dark calibration grid inside a light app | `AirportMap.tsx`; Settings screenshot | Keep the dark schematic if it is intentionally a night display, and say so. The rest of the app is a light instrument | S |
| Evaluations page “independent labels” | Two identical intervals, one annotator | Count distinct `(annotator, start, end, label)` and say “1 interval, duplicated” | S |
| Dead `Header.tsx` and `SimulationBanner.tsx` | No imports | Delete when touching the shell | S |
| `CLASSIFIER_VERSION` constant left at `temporal-rules-1` | `schemas/activity.py` | Point it at `SCENE_VERSION` or delete it so the rule classifier cannot be stamped by accident | S |
| Upper-median and population CV | `formulas.py` docstrings | Leave them if tests lock them. State the convention anywhere a number is compared with another implementation | S |
| Frontend has no component tests | Only `src/lib/*.test.ts` | Add a small test that the manual-run form is initialized from runtime, once that bug is fixed | S |
| Probe failure still accepts an unreadable MP4 | `uploads.py` | Reject when OpenCV cannot open the file, if the product promise is automatic analysis | S |

### P3 — optional

- A database. Files are appropriate at this scale.
- BoT-SORT, a learned activity model, PnP calibration, metric speed. None of these have labels that would support them.
- Websockets instead of polling.
- Mobile layout.
- Publishing a second dashboard.

---

## 12. Scientific Validity Assessment

### A. University Image Processing course presentation

**Readiness: usable if the talk is about the pipeline and the formulas, and if it states the negative results.**

Strongest material:

- The actual upload → detect → track → segment → compensate → abstain chain, with file names.
- Camera-compensated displacement, RANSAC model selection, and the Theil-Sen versus raw comparison on one clip, including the fact that Savitzky-Golay’s higher landing score still does not become a committed landing in the evaluation block.
- Abstention when evidence is missing. That is the right lesson.

Weakest:

- No measured detection accuracy.
- Activity recall 0 on the only labels.
- Harborfield can be mistaken for the vision system if the speaker shows the map first.

Missing evidence: a second labeled video, approved detection boxes, and a statement of how many camera-motion pairs were dropped.

Minimum before the talk: use the runtime configuration, show an AeroScapes mask legend that lists the 12 classes, and show the landing confusion cell. Do not quote a detection F1.

### B. Neural Networks professor demonstration

**Readiness: the segmentation study is a real small-network experiment. The detector is not.**

Strongest:

- v1 (35,116 parameters, stride-2 stem, unweighted cross-entropy) versus v2 (5,453,804 parameters, full-resolution stem, residual encoder, dilated bottleneck, CE+Dice).
- Same split, seed 4101, test scored once, mIoU 0.163 → 0.394.
- A 4-epoch ablation that did not touch the test set, then a 30-epoch run of the chosen variant.
- Failure cases: drone, boat, and animal IoU 0; v1 predicted none of several classes; class imbalance 92.2% background+vegetation+road.

Weakest:

- YOLO11m is an off-the-shelf COCO detector. There is no fine-tune and no mAP.
- Activity is not a network.
- `benchmarkClaimed` is false, and the checkpoint’s own `measuredAccuracy` is null. The test JSON is the evidence, and it should be described as one held-out split of AeroScapes, not as a public benchmark entry.

Missing: a written note of the exact git revision. There is no commit to name. The training config and the checkpoint seed are the reproducibility record that exists.

Minimum: present per-class IoU, the ablation table, and the “not runway/apron/aircraft” sentence. Do not propose a retrain as the next slide unless the question is rare-class IoU on AeroScapes.

### C. Research-style technical report

**Readiness: not ready as a results paper about airport activity or airport-surface segmentation. Ready as a systems and methods note with explicit negative results.**

Strongest: the segmentation comparison, the decision to block AVSS, the decision not to treat one clip as accuracy, and the formula-level specification of compensation, fusion, and abstention.

Weakest: activity labels, detection labels, identity across track breaks, metric scale, and the stale artifacts.

Missing evidence: a pre-registered test set with more than one annotator, approved detection boxes, and persisted outputs of the estimator the paper would claim.

Minimum: regenerate activity under `scene-intelligence-1.1`, put the code and the small JSON reports under version control, and keep AeroScapes, AVSS, COCO detection, and the MiG clip in separate sections.

### D. Portfolio or GitHub showcase

**Readiness: the UI can be shown locally. A public repo of this tree, as git would see it, cannot run segmentation or detection.**

Strongest: the light workspace, Dataset Studio actually editing `aircraft-v1`, and an automatic analysis path that has already completed YOLO11m jobs on this machine.

Weakest: no commits, README from Sprint 4.1C, health flag false, two failing tests, and weights ignored.

Missing: a license decision for the GODL clip and for CC BY-SA weights-as-derivatives, a short current README, and green tests.

Minimum: initial commit of source, fix the two tests, point the README at `/api/pipeline/runtime`, and document how to obtain `yolo11m.pt` and the v2 checkpoint. Do not upload the AVSS export or the surveillance-like clips without a license review.

---

## 13. Prioritized Roadmap

Five sprints. Order is correctness, then detection evidence, then activity evidence, then a frozen evaluation note, then UI cleanup. No new dashboard, no approval workflow, and no retrain unless a sprint produces approved labels that the current model demonstrably misses.

### Sprint A — Make the running system match its record

- Point health, the pipeline contract, and the scene-capability note at the job that actually runs. Keep Harborfield labeled simulated.
- Initialize the Settings form from `/api/pipeline/runtime`.
- Recompute stored activity reports with the current engine and write `scene-intelligence-1.1`. Do not change thresholds to force a landing.
- Surface `activity_error` and the estimator name in the activity panel.
- Fix the two failing tests.
- Delete or retarget `CLASSIFIER_VERSION`.
- Commit the source. Leave weights and videos gitignored until a distribution decision exists.

Exit: a stored activity file whose `classifierVersion` is `scene-intelligence-1.1`, and a contract that names YOLO11m / 960 / combined / v2.

### Sprint B — Detection and tracking evidence, without training

- Finish human boxes on `aircraft-v1` or explicitly abandon it. Twenty unlabeled frames are not a dataset.
- Review the 24 recall frames. Clear `detector-prelabel` only after the box is edited or accepted by a person. Then compute precision, recall, and F1 on the 18 val frames. Look at the 6 held-out frames after the operating point is frozen.
- On two or three already-processed videos, report track count, gap count, and id fragmentation. The continuity endpoint already exists and is not an accuracy number; label it that way.
- Do not fine-tune YOLO11m until those scores say the COCO detector is the bottleneck. The current evidence does not say that. It says the detector has not been measured.

Exit: one table of detection P/R/F1 on approved boxes, or a written statement that the boxes are still unapproved and the metric is blank.

### Sprint C — Activity that can be believed on one clip, then a second clip

- Deduplicate the MiG landing interval. Attach a track id. Mark `transitionReviewed`.
- Draw operator zones on that video if the talk needs zone evidence. AeroScapes masks must not be used as zones.
- Read the recomputed Theil-Sen intervals against the single landing window and write why the commit abstains (duration, missing zone, heading reliability, threshold). Do not lower 0.78 to make it pass.
- Add a second recording session and a second annotator before any accuracy sentence. The product text already says this.
- Keep takeoff and landing as candidates.

Exit: either a still-unknown landing with a specific missing channel, or a committed landing whose evidence list a human can check. Not an F1.

### Sprint D — Freeze the quantitative note

- One page, four blocks that are not merged: AeroScapes test per-class IoU; detection P/R or “unmeasured”; activity coverage and abstention on the labeled intervals; FPS on a stated clip, device, and model.
- Record dropped camera-motion pairs.
- Leave AVSS `trainingUse` unresolved.

Exit: a report a professor can read without mixing the datasets.

### Sprint E — UI honesty and consistency

- Video clock versus Harborfield clock: do not show `01:30.0` under an empty or real analysis unless the user opened the simulation.
- Scene overlay legend stays the 12 AeroScapes names.
- Evaluation copy counts duplicate intervals as duplicates.
- Decide whether the schematic stays dark on purpose.
- One desktop and one narrow-width pass after the clock change.

Exit: a visitor can tell simulation, detection, and segmentation apart without reading this audit.

Retraining AirportVision-Seg is not in this roadmap. v2 already improved test mIoU by 0.231 over v1 on the split it was trained for, and the remaining zeros are classes that are not the airport-surface classes the product talks about. Retraining YOLO is not in this roadmap until Sprint B measures the pretrained detector.

---

## 14. Questions Requiring Architectural Decisions

1. Is the product the Harborfield simulation, the video workstation, or both permanently? They share one shell and one clock, and that is the main source of misleading UI.
2. Should `GET /api/health` and `GET /api/pipeline/contract` describe the job, or should they stay as historical capability flags? Tests currently require `implemented: false`.
3. Is the segmentation target AeroScapes (shipped) or AVSS airport surfaces (blocked)? Those are different projects. The production checkpoint cannot be made into a runway model by changing a legend.
4. Is COCO YOLO11m acceptable until a labeled aircraft set exists, or is a fine-tune a requirement even without a test split? The code cannot point `AIRPORTVISION_DETECTION_MODEL` at a custom filename today.
5. Should the motion anchor stay the box center, with the bottom-center reserved for zones, given that the only comparison is one clip?
6. Should Savitzky-Golay remain a reported ablation after its full-segment landing score exceeded 0.78 while the evaluation still abstained?
7. Is one concurrent GPU job the permanent limit on this 12 GB-class laptop GPU, or should a second job be allowed when segmentation is off?
8. What may be published: source only, AeroScapes-derived weights under CC BY-SA, the GODL-India clip, and the AVSS export? The last two need a license decision this audit does not make.
9. Should activity stay an evidence heuristic, or is a learned sequence model in scope? There are not enough labels for the second option.
10. Should unreadable MP4s be rejected at upload? Today a failed probe is stored and then fails at analysis.

---

## 15. Final Technical Verdict

The repository is a working local prototype of an automatic video pipeline, wrapped around a scripted airport demo, with one real neural-network experiment.

What genuinely works on this machine:

- MP4 upload, OpenCV decode, YOLO11m detection, ByteTrack, AirportVision-Seg v2 masks, ffmpeg export, and a light web shell that can label frames and can show the simulated aerodrome.
- A custom segmentation network, trained from scratch on AeroScapes, with a held-out test mIoU of 0.394 against a 35k-parameter baseline at 0.163, checkpoint-identical to the file the server loads.
- A careful refusal to treat AVSS, detector prelabels, and a single duplicate activity label as established accuracy.

What does not work as a research claim:

- Aircraft detection accuracy. Unmeasured.
- Activity recognition accuracy. Recall 0 on the only labels, and the saved reports are not even the current estimator.
- Runway, apron, and aircraft segmentation. Those classes are not in the model.
- The status endpoints, the README, and the opening of the research note. They describe an earlier system.

Sprint 7.1 is implemented in `SceneActivityEngine` and is not implemented in `backend/data/activities/`. Until those files are regenerated, a demonstration that opens a stored analysis is showing `temporal-rules-1`.

The next sprint should make the record match the code and should measure detection on human boxes. It should not train a new model.

---

## Appendix — Commands this audit actually ran

```text
backend\.venv\Scripts\python -m pytest -q --tb=line
backend\.venv\Scripts\python -m pytest --collect-only -q
frontend: npm test
frontend: npm run build
GET http://127.0.0.1:8000/api/health
GET http://127.0.0.1:8000/api/pipeline/contract
GET http://127.0.0.1:8000/api/pipeline/runtime
GET http://127.0.0.1:8000/api/scene/capabilities
GET http://127.0.0.1:8000/api/simulation/scenario
GET http://127.0.0.1:8000/api/datasets
GET http://127.0.0.1:8000/api/analyses
torch.load of airportvision-seg-aeroscapes-v2.pt and the v1 checkpoint
AirportVisionSegV2.load_state_dict + a 64x64 forward
ultralytics.YOLO load of yolo11n.pt, yolo11s.pt, yolo11m.pt
SHA-256 of the seven weight files
file counts of AeroScapes, AVSS masks, aircraft-v1, airport-recall-eval
JSON extracts of robust-trajectory-sprint71.json
Browser: http://127.0.0.1:5173 — Video Analysis, Overview, Airport Map,
         Dataset Studio including Next, Evaluations, Settings
```

Not run: training, full-video inference, `npm run lint`, a mobile viewport, and any write to `trainingUse` or `verified`.
