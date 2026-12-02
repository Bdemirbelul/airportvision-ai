# AirportVision configuration

Automatic analysis reads one backend settings object (`app.config.Settings`).
Environment variables and `backend/.env` override the defaults. `backend/.env` is gitignored.

An unknown `AIRPORTVISION_*` name, or a value outside the supported set, stops the API at startup with the setting name. Supported detector image sizes are 640 and 960. Supported weights are `yolo11n.pt`, `yolo11s.pt`, and `yolo11m.pt`. The only tracker is ByteTrack. The segmentation path is the AirportVision-Seg v2 AeroScapes checkpoint; it is not a runway, apron, terminal, or aircraft segmenter.

## What an upload uses

When `AIRPORTVISION_AUTO_ANALYZE` is true, a valid MP4 upload creates one analysis job from these values. A second request for the same upload and the same resolved settings returns that job. A failed job can be retried. Set `AIRPORTVISION_AUTO_ANALYZE=false` to keep the manual `POST /api/uploads/{id}/analysis` workflow.

`AIRPORTVISION_DETECTION_CONF` is the confidence stored for a detection. ByteTrack still receives boxes down to `TRACK_LOW_THRESH` so an occluded object can stay associated. The high and new-track thresholds follow the detection confidence when that confidence is lower. `AIRPORTVISION_TRACK_BUFFER` is the number of missed frames ByteTrack can coast. Track ids are the ids ByteTrack emits; they are not renamed after the fact.

`AIRPORTVISION_ENABLE_TILING=false` and `AIRPORTVISION_TILING_POLICY=off` are the automatic baseline: YOLO11m at 960 on the full frame. On a warm 30-frame prefix that was 2.52 seconds with no internal ByteTrack gaps. Scheduled tiling every 8 frames was 3.99 seconds with 22 gaps, and every 4 frames was 5.45 seconds with 20 gaps. Those timings are not an accuracy result. Set tiling on and choose `scheduled`, `roi`, `adaptive`, or `2x2` to use the optional tiled path. `scheduled` adds a 2×2 overlapped pass every `AIRPORTVISION_TILING_INTERVAL` frames when the frame is larger than the detector image size. `roi` and `adaptive` use that same interval, but only for cells whose grayscale standard deviation is below `AIRPORTVISION_TILING_CONTRAST_MAX` and for rectangles in `AIRPORTVISION_TILING_ROI` (`x,y,w,h` normalized, separated by semicolons). A small box is not a reason to tile. Overlapping boxes of the same class are removed with the configured IoU. Each tiled frame records why it was tiled. CLAHE runs only on a tiled low-contrast frame and its boxes are kept only when they add a detection or raise the top confidence by at least 0.05.

`AIRPORTVISION_FRAME_BATCH_SIZE` is how many decoded frames the analysis loop holds at once, and it is the segmentation batch size unless a manual request sets one. Full-frame YOLO and tile crops are predicted one image at a time. Passing a list into Ultralytics on this GPU spent several seconds autotuning a new batch shape, and that was slower than the per-image call on a short clip. The comparison runner can still time a batched tile pass. That pass is not the automatic pipeline.

A stored selection file changes the automatic tiling policy only when `accuracyStatus` is `verified` and `tunedOn` is `validation`. The choice may be full-frame or scheduled interval 4 or 8. Held-out frames are not read for that choice. A missing or unverified file leaves the configured policy unchanged, which is full-frame.

`AIRPORTVISION_PROFILE=true` records decode, preprocess, full-frame YOLO, tiled YOLO, NMS, ByteTrack, segmentation, overlay, encode, and disk time, with CUDA synchronization around those GPU stages. It also samples GPU utilization when `nvidia-smi` is available. Leave it false for normal uploads.

Aircraft boxes for the detection-quality benchmark start empty. `POST /api/detection-quality` with an upload id extracts representative frames. The operator corrects boxes with `PATCH /api/detection-quality/{id}/frames/{frameIndex}` and sets `reviewed` true. Scoring stays `unverified` until every selected frame is reviewed. Detector boxes are not copied in as ground truth.

`POST /api/detection-quality/recall-dataset` writes the 24-frame airport set into Dataset Studio as `airport-recall-eval`. Eighteen frames are the validation split and six frames from index 180 onward are held out. `POST /api/detection-datasets/airport-recall-eval/prelabel` writes YOLO11m 960 full-frame boxes as unverified prelabels. Frames the operator has already saved or approved are left alone. A frame with no prediction stays unlabeled rather than becoming a verified empty. Save turns a prelabel into an operator label. Approve is still required before precision, recall, F1, or small-aircraft recall are computed. Held-out frames are not used to choose the configuration. Global contrast on the airport clip is about 35, so no frame is marked fog from a contrast threshold.

`AIRPORTVISION_MAX_CONCURRENT_JOBS` is 1 or 2. The worker count matches it. One job is the intended limit on a 12 GB GPU.

`AIRPORTVISION_USE_CUDA=true` requests CUDA. If CUDA cannot allocate, the job records the failure, or retries that frame on CPU after an out-of-memory error and stores that note. AMP (`half`) is used only for a CUDA device when `AIRPORTVISION_USE_AMP` is true.

After a successful analysis, `AIRPORTVISION_AUTO_EXPORT=true` writes a new MP4 under the export directory. The original upload is not modified. Export failure leaves the analysis completed and records `exportStatus=failed`.

Each job stores the resolved weights, thresholds, image size, tiling policy, tracker buffer, and a fingerprint. Restarting the API requeues jobs that were still `queued` or `running`.

Activity labels still come from the existing rule classifier. Weak or missing zone and motion evidence stays `unknown`.

Diagnostics on the job are counts, a confidence histogram, sampled detection counts, track lifetimes, and fragmentation gaps. They are not an accuracy or identity-switch measurement.
