# AirportVision AI

Airport video analysis for an uploaded MP4. A normal upload runs detection, tracking, aerial segmentation, activity estimation, and an annotated MP4 export. The Harborfield schematic remains a separate scripted simulation. It does not analyze the uploaded video.

Harborfield (`XHF1`) is not a real airport.

## Architecture

The backend is FastAPI. The frontend is React, TypeScript, and Vite. There is no database. Jobs, zones, activities, and exports are JSON and media files under `backend/data`.

`GET /api/health`, `GET /api/pipeline/runtime`, and `GET /api/pipeline/contract` are built from one resolved configuration. With the default settings, automatic analysis uses:

| Stage | Resolved setting |
| --- | --- |
| Detector | Ultralytics YOLO11m, 960 px, confidence 0.20, IoU 0.50, max 300 boxes |
| Device | CUDA when `AIRPORTVISION_USE_CUDA` is true, otherwise CPU. AMP is on for CUDA. |
| Tracker | ByteTrack, buffer 60. High, low, and new thresholds are the minimum of the configured tracker threshold and the detection confidence. |
| Segmentation | AirportVision-Seg v2, checkpoint `airportvision-seg-aeroscapes-v2.pt`, every 4th frame, opacity 0.45 |
| Activity | `scene-intelligence-1.1`, trajectory estimator `theil-sen` |
| Export | MP4, automatic after a completed job |

The historical activity baseline is `temporal-rules-1` (`RuleActivityClassifier`). It is an ablation, not the production engine. `ResearchPipeline` is for an explicit research run. BoT-SORT is not executed.

AeroScapes classes are background, person, bike, car, drone, boat, animal, obstacle, construction, vegetation, road, and sky. They are not runway, apron, terminal, or aircraft. Airport-surface segmentation is unsupported. Operator polygons stay camera-space zones.

Activity output is an evidence score. `UNKNOWN` is a completed abstention. A processing failure is a separate state and does not invent a score. Image speed is not ground speed.

## Installation

Python 3.12 is the version this repository was verified with. The default `python` on a Windows machine may be another version. Create the virtual environment with `py -3.12`.

```powershell
cd C:\Users\bdemi\source\repos\airportvision-ai\backend
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

`requirements.txt` starts with `--extra-index-url https://download.pytorch.org/whl/cu128` and pins `torch==2.11.0+cu128` and `torchvision==0.26.0+cu128`. That CUDA 12.8 wheel is what was used with an RTX 5070 Ti Laptop GPU. A CPU-only PyTorch wheel will not use that GPU.

```powershell
cd C:\Users\bdemi\source\repos\airportvision-ai\frontend
npm install
npm run dev
```

Open http://127.0.0.1:5173. The Vite dev server proxies `/api` to `http://127.0.0.1:8000`. Leave `VITE_API_BASE_URL` empty so the proxy is used. Both apps run without a `.env` file. Copy `backend/.env.example` or `frontend/.env.example` only to override a default.

```powershell
cd backend
.\.venv\Scripts\python -m pytest
cd ..\frontend
npm test
npm run build
```

## Required checkpoint files

Weights are not in git. Place them in `backend/data/models`:

| File | Role |
| --- | --- |
| `yolo11m.pt` | Production detector. Ultralytics YOLO11m COCO weights. |
| `airportvision-seg-aeroscapes-v2.pt` | Production segmentation checkpoint. The server refuses any other segmentation filename. |

`yolo11n.pt` and `yolo11s.pt` are optional. Advanced Settings can select them for one manual job. They are not the automatic pipeline.

The first YOLO run can download a missing Ultralytics weight into `backend/data/models`. The segmentation checkpoint is local. It is not downloaded by the server.

## Automatic video analysis

1. Start the API and the dashboard.
2. Open Video Analysis and upload one MP4.
3. The upload starts analysis. The form in Advanced Settings is not used.
4. The job runs YOLO11m, ByteTrack, AirportVision-Seg v2, and Scene Intelligence.
5. A completed job writes an annotated MP4 and keeps the original upload.

Advanced Settings loads `GET /api/pipeline/runtime`. **Run with these settings** sends the values shown in that form for one job. **Reload server configuration** copies the server values back into the form. Track buffer, the segmentation checkpoint, the activity engine, and the trajectory estimator stay on the resolved server configuration.

The scripted Harborfield view is still available. It is labeled simulation and does not claim to be the analysis result.

## Supported models

- Detection: YOLO11n, YOLO11s, and YOLO11m. Automatic analysis uses YOLO11m at 960. Manual image size is 640 or 960. Manual confidence is 0.15 to 0.50.
- Tracking: ByteTrack only.
- Segmentation: AirportVision-Seg v2, trained on AeroScapes. The v1 checkpoint is not accepted by the production configuration.
- Activity: Scene Intelligence `scene-intelligence-1.1` with Theil-Sen trajectories. The raw, median, and Savitzky-Golay estimators remain available for ablation. Savitzky-Golay is reported only on a uniform timestamp chain of at least seven samples.

## Dataset provenance

- AeroScapes: 3,269 images and 3,269 masks, CC BY-SA. The training split used here is 2,411 train, 210 validation, and 648 test, seed 4101, 12 classes. Training use is allowed for that dataset. The images and masks are local data and are not in git.
- AVSS: a local export was inspected. Training use is unresolved and training is blocked. This repository does not approve that export for training.
- `commons-mig29k` / `mig29k-vikrant-r11`: one Wikimedia Commons MiG-29K landing clip, license recorded as GODL-India. Duration about 10.1 seconds. Two identical landing interval labels exist for 3.578–6.634 seconds, from one annotator. That is not an approved accuracy set.
- `aircraft-v1`: 21 extracted frames from that clip. One frame is a verified empty. The rest were unlabeled at the last inspection. The split is unassigned.

## Research limitations

Detection precision, recall, and F1 on airport video are not measured. The 24-frame recall set is still unverified detector prelabels, so Sprint 8.1 does not publish an AP. The COCO detector was not trained on airport ground cameras. AirportVisionNet 0.1 has a research checkpoint from a 640 px development run. That run is not a frozen-test score and is not the production detector. YOLO11m remains the production detector and the frozen baseline `yolo11m-960-v1`.

AirportVision-Seg v2 test metrics, from the AeroScapes test split of 648 frames, are mIoU 0.3937, Dice 0.4861, and pixel accuracy 0.8311. `benchmarkClaimed` is false. Those numbers are not airport-surface accuracy. Drone, boat, and animal IoU on that test split are 0. The checkpoint metadata records validation mIoU 0.3536 at epoch 27. Do not average the epoch validation class IoUs with the test report.

Activity accuracy is not established. The stored evaluation of the MiG-29K labels has two landing annotations, abstention 1.0, coverage 0.0, and landing recall 0.0 for the Theil-Sen estimator. `UNKNOWN` on that clip is a real result. Thresholds were not fitted to it.

No metric ground speed is reported. A homography does not run unless an operator verifies it and approves ground contact for a track. Projection is not part of automatic analysis.

## Layout

```text
backend/app        FastAPI, analysis worker, Scene Intelligence
backend/tests      pytest
frontend/src       React dashboard
docs/              Architecture audit and research notes
shared/            Scripted Harborfield scenario
```

Earlier sprint notes are in `docs/`. The current system description is this file and `docs/AIRPORTVISION_ARCHITECTURE_AUDIT.md`.

## Roadmap

Sprint 8.0 made the resolved runtime, activity engine, and trajectory report consistent. Sprint 8.1 freezes the YOLO11m baseline, adds detection metrics that refuse unverified labels, and specifies AirportVisionNet. It does not train that network.

`airport-unified-v1.0.0` has 9,764 images. 9,708 have verified detection boxes and 56 diploma-2 images do not. AirportVisionNet 0.1 is a standalone PyTorch network with 414,138 parameters. It does not load YOLO weights. Memorization on 4, 16, and 32 training images raised positive-cell IoU from about 0.02 to about 0.76. That is not a test result. A 640 px detection run on 6,825 training images early-stopped after 6 epochs. Best development validation loss was 2.718 at epoch 3. Mean AP50 was 0.0072. Aircraft AP50 on that epoch was 0.129, and the other verified classes were 0. The 960 run was not started. Person boxes, ground-support-equipment, full multi-task training, frozen-test evaluation, and production deployment remain NO-GO. The production detector remains YOLO11m. The measured record is `docs/SPRINT_8_4_TRAINING.md`.
