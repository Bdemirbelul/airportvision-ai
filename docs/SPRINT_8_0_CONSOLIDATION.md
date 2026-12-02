# Sprint 8.0 — Architecture Consolidation

Sprint 8.0 made the running pipeline the source of truth for health, the contract, the runtime endpoint, the manual settings form, and saved activity metadata. It did not retrain a model, change activity thresholds, or start Sprint 8.1.

The initial source commit hash is recorded in the section below after `git rev-parse HEAD`. This file is part of that history. If the hash line was added after the first commit, both hashes are listed.

## 1. Files changed

Runtime and activity:

- `backend/app/services/runtime_report.py` — one builder for the resolved configuration
- `backend/app/schemas/pipeline.py`, `backend/app/schemas/upload.py`, `backend/app/routers/health.py`, `backend/app/routers/pipeline.py`, `backend/app/main.py`
- `backend/app/services/activity_jobs.py`, `backend/app/routers/activity.py`, `backend/app/schemas/activity.py`, `backend/app/schemas/analysis.py`
- `backend/app/services/analysis_jobs.py`, `backend/app/services/evaluation_engine.py`, `backend/app/services/scene_understanding.py`
- `backend/app/research/trajectory.py`, `backend/app/research/robust_trajectory.py`, `backend/app/research/scene_engine.py`, `backend/app/research/camera_motion.py`

Frontend:

- `frontend/src/components/VideoPanel.tsx`, `PipelineCard.tsx`, `ActivityPanel.tsx`, `Dashboard.tsx`
- `frontend/src/hooks/useActivity.ts`, `useAnalysis.ts`
- `frontend/src/lib/detectorConfig.ts`, `detectorConfig.test.ts`, `activity.ts`, `activity.test.ts`
- `frontend/src/types/api.ts`, `frontend/src/types/pipeline.ts`

Tests and docs:

- `backend/tests/test_health.py`, `test_pipeline.py`, `test_activity.py`, `test_robust_trajectory.py`, `test_avss_import.py`, `test_detection_dataset.py`
- `README.md`, `.gitignore`, this report

## 2. Architectural corrections

`build_runtime` reads the `AIRPORTVISION_*` settings that automatic jobs already use. Health embeds that object. The contract is built from the same object. The legacy `YOLO_*` defaults are no longer reported as the live detector.

The contract no longer says the pipeline is unimplemented, no longer advertises BoT-SORT, and no longer reports knot thresholds. Activity speeds are frame-widths per second. Simulation remains available and is identified separately from analysis.

Production activity id is `scene-intelligence-1.1`. The default trajectory estimator is `theil-sen`. `RuleActivityClassifier` keeps `temporal-rules-1`. A cached activity file is returned only when its version and estimator match the production engine. A different engine is copied to `{job_id}.{version}.json` before the production file replaces it.

`CLASSIFIER_VERSION` remains the historical baseline string. The evaluation module's production identifier is `SCENE_VERSION`.

## 3. Runtime configuration consistency

Live `GET /api/health`, `GET /api/pipeline/runtime`, and `GET /api/pipeline/contract` were fetched together on this machine:

| Field | Value |
| --- | --- |
| Detector | `yolo11m.pt`, 960, confidence 0.20, IoU 0.50 |
| Tracker | ByteTrack, buffer 60 |
| Segmentation | `airportvision-seg-aeroscapes-v2.pt`, AeroScapes classes, stride 4 |
| Activity | `scene-intelligence-1.1`, estimator `theil-sen`, baseline `temporal-rules-1` |
| Mode | `combined`, auto-analyze true, auto-export true |
| Health | `mode=analysis`, `pipelineImplemented=true`, `simulationAvailable=true` |

`health.runtime` compared equal to the runtime endpoint. The contract detector, tracker, segmentation checkpoint, class list, engine, and estimator matched that object. The pytest client overrides the detector to YOLO11n so tests stay offline; a separate test builds the unset defaults and expects YOLO11m at 960.

The Advanced Settings form loaded the same sentence: YOLO11M, 960, confidence 0.20, ByteTrack buffer 60, combined, the v2 checkpoint, stride 4, `scene-intelligence-1.1`, `theil-sen`. The model, image size, confidence, analysis mode, and stride controls showed those values.

## 4. Persisted real activity

One stored MiG-29K analysis was recomputed from its existing tracks. Other historical jobs were left as they were.

| Item | Value |
| --- | --- |
| Analysis | `d7296e71-372f-4271-8c63-fe25e380f9b3` |
| Previous file | `backend/data/activities/d7296e71-372f-4271-8c63-fe25e380f9b3.temporal-rules-1.json` |
| Current file | `backend/data/activities/d7296e71-372f-4271-8c63-fe25e380f9b3.json` |
| Engine | `scene-intelligence-1.1` |
| Estimator | `theil-sen` |
| State | `completed` |
| Counts | parked 0, taxiing 1, takeoff 0, landing 0, unknown 14 |
| Abstention | 0.8 |
| Camera | 165 tracked frames, cap 480, cap not reached |

Track 6 stays `unknown`. Its landing evidence score is 0.773, below the unchanged runway threshold 0.780. The abstention text is: parked 0.000 below 0.620; taxiing 0.317 below 0.620; takeoff 0.486 below 0.780; landing 0.773 below 0.780. Reloading the file produced the same fingerprint and engine. Thresholds and evidence weights were not changed to force a landing.

These activity files are local data and are not in git.

## 5. Numerical consistency

Coordinate frame: box-center motion in image pixels. When the segment camera status is `estimated`, displacement uses camera-compensated step velocities. Otherwise it uses uncompensated image velocity. Zone anchors remain the bottom-center of the box and are separate from this motion point.

| Quantity | Meaning |
| --- | --- |
| `displacement_px` | Net displacement of the active estimator's step series |
| `raw_displacement_px` | Integral of the unfiltered step velocities in the same frame |
| `estimator_path_px` | Sum of the active estimator's step lengths, in pixels |
| `path_frame_widths` | Observed center-to-center path. It is not compensated and it is not the filtered series |
| Median speed, acceleration, heading, heading stability, smoothness, stationary likelihood | Active estimator, after it replaces the raw series |
| `raw_median_speed_px_s`, `raw_acceleration_frame_widths_per_s2`, `raw_heading_stability`, `raw_smoothness` | Unfiltered series, named as raw |
| `continuity` | Timestamp-gap score. It is not a filtered-velocity score |
| `heading_reliability` | Direction score times camera reliability times continuity |

`heading_reliability` is reported and is not a fusion weight. The taxi term named `heading-stability` still reads `heading_stability` at weight 1.5. Substituting reliability would count camera reliability and continuity twice. That substitution was not made.

A committed window repeats the uninterrupted segment's displacement, path, speed, and heading. It does not integrate only the window. The motion text says so. The slice used to drop `raw_displacement_px`, which made raw displacement look undefined. The slice now keeps both values.

On track 6 of the recomputed MiG job, in the camera-compensated frame: estimator displacement 796.5 px, -66.9 px; raw displacement 723.1 px, -4.6 px; heading stability 0.325; heading reliability 0.200.

Regression checks: uniform motion makes Theil-Sen displacement agree with raw; a velocity spike keeps both values and they differ; a sliced summary keeps both names. The raw estimator remains available for ablation. Savitzky-Golay is still not the default.

## 6. Test results

Backend pytest, after the displacement-slice fix:

- 220 passed
- 0 failed
- 0 skipped

The two previously failing tests were stale assertions. Export still refuses unverified boxes. The label boundary still says ground truth comes only from operator-saved YOLO labels. The tests now expect those messages.

`tests/test_aerial_inference.py::test_v2_checkpoint_loads_once_and_segments_a_real_frame` ran inside the suite and passed. It loads `backend/data/models/airportvision-seg-aeroscapes-v2.pt` and segments a real AeroScapes frame.

Frontend:

- Vitest: 11 files, 39 passed, 0 failed
- `npm run build` (`tsc -b` and Vite production build): exit 0

## 7. End-to-end verification

A new upload of the existing 10.1-second, 1280×720 MiG-29K clip (`31130fff-9bf7-4cfd-93b4-22b57b714ce2.mp4`, 2,991,381 bytes) was posted to `POST /api/uploads`. The response was 201 and queued analysis `5dfb9148-1cd8-41d3-8c20-80413ecd1a22` without a manual settings body.

Completed job:

| Check | Result |
| --- | --- |
| Weights / size / confidence | `yolo11m.pt`, 960, 0.20 |
| Tracker | ByteTrack, buffer 60 |
| Mode | combined |
| Segmentation | `airportvision-seg-aeroscapes-v2.pt`, 76 frames |
| Activity | completed, `scene-intelligence-1.1`, `theil-sen`, 2 intervals |
| Camera cap | 283 tracked frames, cap 480, not reached |
| Export | `b56aa029-64a9-4082-b21d-617fc201cc38.mp4`, 14,083,984 bytes |
| Original upload | `0e293758-8638-455d-b3b2-f86becc24626.mp4` still present, 2,991,381 bytes |

No detection accuracy or activity accuracy is claimed for this run. The UI showed both intervals as UNKNOWN, which is a completed abstention.

The dashboard at `http://127.0.0.1:5173` listed the job as `5dfb9148 · YOLO11M 960`. Opening it switched the view to Tracks and enabled the annotated MP4. Advanced Settings showed the server configuration above. The Events tab showed `scene-intelligence-1.1 · theil-sen`, the camera-sampling note, and `Activity completed with UNKNOWN`. Seeking an interval button left that state in place.

The browser file picker could not be driven from this session, so the upload itself was the same `POST /api/uploads` the Browse MP4 control uses. The completed job was then opened in the page.

During YOLO, one status poll timed out at 30 seconds while the single server process was busy. A later poll returned the completed job. That timeout is a responsiveness limit, not a failed analysis.

## 8. Git commit

Initial commit: `614e726b5cc2914b966b2f12a3626956b3f88213`.

The commit contains source and documentation. It does not contain dataset images or masks, uploads, checkpoint weights, generated MP4 files, research experiment outputs, or `.env` files. `backend/data/external/` is ignored. The repository was not pushed. This hash line is recorded in the following commit so the hash can name the source commit itself.

## 9. Remaining issues and risks

- Historical activity files other than the one MiG job are still `temporal-rules-1` until something reads them. A read recomputes and archives the old file. They were not batch-migrated.
- Committed windows repeat the whole-segment trajectory figures. They are labeled as segment figures. A window-only integral is not computed.
- Detection precision, recall, and F1 on airport video are unmeasured.
- Activity accuracy is not established. Track 6 landing score 0.773 remains below 0.780.
- AeroScapes test mIoU 0.3937 is not airport-surface accuracy, and `benchmarkClaimed` is false.
- AVSS training use is unresolved and training stays blocked.
- `GET /api/analysis/{id}` can time out while one combined job occupies the process.
- Airport-surface segmentation remains unsupported. `segmentationImplemented` on the scene-capability payload stays false for that reason. AeroScapes masks are a separate checkpoint.

## 10. Recommendation for Sprint 8.1

Do not start it from this sprint. The useful next work is operational, not another threshold search:

1. Keep the analysis request responsive while a job runs, so status and export progress do not time out.
2. Decide whether a committed window should recompute its own displacement or keep repeating the segment, and test that choice on more than one clip.
3. Leave activity thresholds and evidence weights unchanged until there is an approved, independent label set large enough to measure them.
4. Do not migrate every historical activity file until the operator asks. The archive rule already preserves a file when a read replaces it.

## Git hash

The hash of the initial source commit is `614e726b5cc2914b966b2f12a3626956b3f88213`.
