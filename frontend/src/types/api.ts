import type { RuntimeConfig } from "./pipeline.ts";

export interface HealthResponse {
  status: "ok";
  service: string;
  version: string;
  mode: "analysis";
  pipelineImplemented: true;
  simulationAvailable: true;
  detectorImplemented: true;
  trackerImplemented: true;
  zonesImplemented: true;
  maxUploadBytes: number;
  time: string;
  runtime: RuntimeConfig;
}

export interface VideoProbe {
  width: number;
  height: number;
  fps: number;
  frameCount: number;
  durationSec: number | null;
}

export interface UploadResponse {
  id: string;
  filename: string;
  sizeBytes: number;
  contentType: string;
  createdAt: string;
  isSimulated: false;
  analyzed: false;
  message: string;
  probe: VideoProbe | null;
  probeWarning: string | null;
  analysisId?: string | null;
  analysisStatus?: string | null;
}
