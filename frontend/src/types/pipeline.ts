export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Detection {
  frameIndex: number;
  timestampSec: number;
  bbox: BoundingBox;
  confidence: number;
  className: string;
  source: "simulation" | "detector";
}

export interface TrackSample {
  trackId: string;
  timestampSec: number;
  bbox: BoundingBox;
  confidence: number;
  state: "new" | "tracked" | "lost";
  ageFrames: number;
  hits: number;
}

export interface DetectorConfig {
  family: "ultralytics_yolo";
  modelName: string;
  confidence: number;
  iou: number;
  imageSize: number;
  classes: string[];
  device: string;
}

export interface TrackerConfig {
  algorithm: "bytetrack";
  trackHighThresh: number;
  trackLowThresh: number;
  newTrackThresh: number;
  trackBuffer: number;
  matchThresh: number;
  fuseScore: boolean;
}

export interface ActivityClassifierConfig {
  engine: string;
  trajectoryEstimator: string;
  baselineEngine: string;
  windowSec: number;
  parkedThreshold: number;
  taxiThreshold: number;
  runwayThreshold: number;
  speedUnit: "frame-widths-per-second";
}

export interface RuntimeConfig {
  pipelineImplemented: true;
  simulationAvailable: true;
  autoAnalyze: boolean;
  autoExport: boolean;
  exportFormat: string;
  analysisMode: string;
  detectionModel: string;
  imageSize: number;
  confidence: number;
  iou: number;
  maxDet: number;
  device: string;
  classNames: string[];
  tracker: "bytetrack";
  trackBuffer: number;
  trackHighThresh: number;
  trackLowThresh: number;
  trackNewThresh: number;
  trackMatchThresh: number;
  trackFuseScore: boolean;
  tilingPolicy: string;
  tilingInterval: number;
  segmentationModel: string;
  segmentationClasses: string[];
  segmentationStride: number;
  segmentationOpacity: number;
  activityInference: boolean;
  activityEngine: string;
  trajectoryEstimator: string;
  baselineActivityEngine: string;
  activityWindowSec: number;
  parkedThreshold: number;
  taxiThreshold: number;
  runwayThreshold: number;
  cameraPairCap: number;
  frameBatchSize: number;
  useCuda: boolean;
  useAmp: boolean;
}

export interface CameraCalibration {
  cameraId: string;
  method: "homography" | "pnp" | "unset";
  imageWidth: number;
  imageHeight: number;
  matrix: number[][] | null;
  rmsReprojectionError: number | null;
}

export interface PipelineContract {
  version: string;
  implemented: true;
  simulationAvailable: true;
  detectorImplemented: true;
  trackerImplemented: true;
  zonesImplemented: true;
  activityImplemented: true;
  stages: string[];
  detector: DetectorConfig;
  tracker: TrackerConfig;
  activity: ActivityClassifierConfig;
  segmentationModel: string;
  segmentationClasses: string[];
  calibration: CameraCalibration;
  note: string;
}
