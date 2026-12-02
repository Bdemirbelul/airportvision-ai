# Current model audit

Sprint 8.1. This record describes the models that the running pipeline can execute. A pretrained checkpoint is not described as custom-trained. AirportVisionNet does not exist as a trained checkpoint.

## Pipeline

An uploaded MP4 is stored, then automatic analysis runs one job:

1. Detection with the resolved Ultralytics checkpoint. The default is YOLO11m at 960 px.
2. ByteTrack.
3. AirportVision-Seg v2 on every fourth frame when the mode includes segmentation.
4. Scene Intelligence 1.1 with the Theil–Sen trajectory estimator.
5. An annotated MP4 export. The original upload is kept.

`GET /api/health`, `GET /api/pipeline/runtime`, and `GET /api/pipeline/contract` read that same resolved configuration. Sprint 8.1 does not change it.

Classical tracking, camera-motion estimation, zone projection, and activity evidence stay outside the detector. They are not neural-network layers.

## Active models

### YOLO11m — production detector and frozen research baseline

| Field | Value |
| --- | --- |
| File | `backend/data/models/yolo11m.pt` |
| Role | Current production detector. Also the frozen research baseline `yolo11m-960-v1`. |
| Provenance | Ultralytics YOLO11m pretrained weights. Not custom-trained. Not AirportVisionNet. |
| Architecture | Ultralytics YOLO11m |
| Parameters | 20,114,688 |
| Bytes | 40,684,120 |
| SHA-256 | `d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95` |
| Input | 960 px, measured on a 1440×1080 image |
| Confidence | 0.20 |
| NMS IoU | 0.50 |
| Max detections | 300 |
| Device | NVIDIA GeForce RTX 5070 Ti Laptop GPU, CUDA |
| Precision | FP16 through Ultralytics `half=True`. That flag warns that `half` is deprecated in favor of `quantize`. |
| Classes | The production detector keeps the checkpoint's COCO classes and the application treats the aircraft category as the detection target. It does not emit the airport ontology. |

Single-image latency, one warmup and ten repeats, zeros image, not the full video pipeline:

| Measurement | Value |
| --- | --- |
| Mean latency | 0.0953 s |
| Throughput | 10.49 frames/s |
| Peak GPU allocation | 147,441,152 bytes |

Dependencies at measurement: torch 2.11.0+cu128, torchvision 0.26.0+cu128, ultralytics 8.4.216, opencv 5.1.0.95.

The versioned copy of this measurement is `docs/research/baselines/yolo11m-960.json`. `GET /api/research/baseline` recomputes the file hash and reports whether it matches that record.

No detection precision, recall, or mAP is reported. The 24-frame airport set has zero operator-approved frames.

### AirportVision-Seg v2 — production segmentation, separate network

| Field | Value |
| --- | --- |
| File | `backend/data/models/airportvision-seg-aeroscapes-v2.pt` |
| SHA-256 | `10e8a40a08e6f5eab4d852b5b7be4c35cdaeeaf105ea85adc3b272cc75f62384` |
| Bytes | 21,896,439 |
| Parameters | 5,453,804, from `backend/docs/aeroscapes-v2/diagnosis.json` |
| Provenance | Custom-trained on AeroScapes. This is a trained segmentation model. It is not AirportVisionNet and it is not a detector. |
| Classes | background, person, bike, car, drone, boat, animal, obstacle, construction, vegetation, road, sky |
| Airport surfaces | Not produced. Road is not runway or taxiway. Vegetation is not grass-as-airport-terrain. |

The server refuses any other segmentation filename. The production job still runs this network after YOLO11m. That two-network arrangement is the current system. It is not the intended final system. Sprint 8.1 does not remove it and does not replace it with an untrained head.

### Scene Intelligence 1.1

Not a neural network. Engine `scene-intelligence-1.1`, estimator `theil-sen`. The historical `temporal-rules-1` classifier is an ablation and is not returned as the production result. Activity accuracy is not established.

## Present but not the automatic detector

| File | SHA-256 | Bytes | Role |
| --- | --- | --- | --- |
| `yolo11n.pt` | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` | 5,613,764 | Optional manual checkpoint and the offline test default. Pretrained. |
| `yolo11s.pt` | `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5` | 19,313,732 | Optional manual checkpoint. Pretrained. |
| `airportvision-seg-aeroscapes.pt` | `4d2d673e737e81aad61c6df67a8de4b0595d73fd1fa57eb06785456cfc37d61a` | 145,213 | Seg v1. The production configuration refuses this filename. |

## What was not measured

Detection AP on airport video. Full-pipeline frames per second. AirportVisionNet, because it has no weights.
