import { useCallback, useEffect, useState } from "react";
import { apiUrl } from "../lib/api.ts";
import { DEFAULT_DETECTOR, validateDetectorConfig, type DetectorConfig } from "../lib/detectorConfig.ts";
import { errorDetail } from "../lib/upload.ts";
import type { TrackObservation } from "../lib/detectionOverlay.ts";
import type { Detection } from "../types/pipeline.ts";

export interface AnalysisJob {
  id: string;
  uploadId: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  progress: number;
  processedFrames: number;
  totalFrames: number | null;
  framesRead: number;
  fps: number | null;
  frameWidth: number | null;
  frameHeight: number | null;
  error: string | null;
  requestedDevice: string;
  device: string | null;
  weights: string;
  confidence: number;
  iou?: number;
  imageSize: number;
  frameStride: number;
  outputStride: number;
  trackBuffer: number;
  tracker: "bytetrack";
  categories?: string[] | null;
  tiling?: "off" | "2x2" | "scheduled" | "roi" | "adaptive";
  stage?: string;
  exportStatus?: "skipped" | "queued" | "running" | "completed" | "failed" | null;
  exportId?: string | null;
  exportError?: string | null;
  deviceNote?: string | null;
  activityRan?: boolean;
  activityState?: "not_computed" | "completed" | "failed";
  activityEngine?: string | null;
  activityEstimator?: string | null;
  activityIntervalCount?: number;
  activityAbstentionRate?: number | null;
  activityError?: string | null;
  diagnostics?: {
    detectionCount: number;
    smallObjectCount: number;
    tracksInitiated: number;
    tracksEndedBeforeLastFrame: number;
    fragmentedTracks: number;
    inferenceSeconds: number | null;
    inferenceFps: number | null;
    gpuPeakMb: number | null;
    tiledFrames: number;
    enhancedFrames: number;
    enhancedFramesKept: number;
    note: string;
  } | null;
  unsupportedCategories?: string[];
  trackerWarning: string | null;
  analysisMode?: "detection" | "segmentation" | "combined";
  segmentationStride?: number;
  segmentationCheckpoint?: string | null;
  segmentationClasses?: string[];
  segmentationFrames?: number;
  segmentationMeanConfidence?: number | null;
  segmentationFramesPerSecond?: number | null;
  gpuPeakMb?: number | null;
  segmentationNote?: string | null;
  source: "detector";
}

export interface TrackStatistics {
  jobId: string;
  source: "tracker";
  observationCount: number;
  trackCount: number;
  framesWithTracks: number;
  longestTrackObservations: number;
  classCounts: Record<string, number>;
}

export interface DetectionStatistics {
  jobId: string;
  uploadId: string;
  status: AnalysisJob["status"];
  source: "detector";
  detectionCount: number;
  framesWithAircraft: number;
  framesProcessed: number;
  framesRead: number;
  maxConfidence: number | null;
  meanConfidence: number | null;
  classCounts: Record<string, number>;
}

export interface ContinuityReport {
  jobId: string;
  uploadId: string;
  status: AnalysisJob["status"];
  weights: string;
  imageSize: number;
  confidence: number;
  iou: number;
  tracker: "bytetrack";
  source: "detection-continuity";
  accuracyEstablished: false;
  framesProcessed: number;
  framesWithAircraft: number;
  leadingEmptyFrames: number;
  internalGapFrames: number;
  internalGapRuns: number;
  longestRunFrames: number;
  fullWidthDetections: number;
  overlappingOrNestedFrames: number;
  isolatedExtraDetections: number;
  trackCount: number;
  fragmentedTracks: number;
  fragmentationGaps: number;
  maxSimultaneousTracks: number;
  processingSec: number | null;
  note: string;
}

const TERMINAL = new Set<AnalysisJob["status"]>(["completed", "failed", "cancelled"]);

async function readJson(response: Response): Promise<unknown> {
  return response.json().catch(() => null);
}

export function useAnalysis() {
  const [job, setJob] = useState<AnalysisJob | null>(null);
  const [detections, setDetections] = useState<Detection[]>([]);
  const [tracks, setTracks] = useState<TrackObservation[]>([]);
  const [statistics, setStatistics] = useState<DetectionStatistics | null>(null);
  const [trackStatistics, setTrackStatistics] = useState<TrackStatistics | null>(null);
  const [continuity, setContinuity] = useState<ContinuityReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const jobId = job?.id ?? null;

  const reset = useCallback(() => {
    setJob(null);
    setDetections([]);
    setTracks([]);
    setStatistics(null);
    setTrackStatistics(null);
    setContinuity(null);
    setError(null);
  }, []);

  const start = useCallback(async (uploadId: string, config: DetectorConfig = DEFAULT_DETECTOR) => {
    const problem = validateDetectorConfig(config);
    if (problem) {
      setError(problem);
      throw new Error(problem);
    }
    setError(null);
    setDetections([]);
    setTracks([]);
    setStatistics(null);
    setTrackStatistics(null);
    setContinuity(null);
    const response = await fetch(apiUrl(`/api/uploads/${uploadId}/analysis`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...config, force: true }),
    });
    const payload = await readJson(response);
    if (!response.ok) {
      const message = errorDetail(payload, "Analysis could not be started");
      setError(message);
      throw new Error(message);
    }
    setJob(payload as AnalysisJob);
  }, []);

  const attach = useCallback(async (jobId: string) => {
    setError(null);
    setContinuity(null);
    const response = await fetch(apiUrl(`/api/analysis/${jobId}`));
    const payload = await readJson(response);
    if (!response.ok) {
      const message = errorDetail(payload, "Stored analysis could not be opened");
      setError(message);
      throw new Error(message);
    }
    setJob(payload as AnalysisJob);
  }, []);

  const cancel = useCallback(async () => {
    if (!jobId) return;
    const response = await fetch(apiUrl(`/api/analysis/${jobId}/cancel`), { method: "POST" });
    const payload = await readJson(response);
    if (!response.ok) {
      setError(errorDetail(payload, "Analysis could not be cancelled"));
      return;
    }
    setJob(payload as AnalysisJob);
  }, [jobId]);

  const retry = useCallback(async () => {
    if (!jobId) return;
    setError(null);
    const response = await fetch(apiUrl(`/api/analysis/${jobId}/retry`), { method: "POST" });
    const payload = await readJson(response);
    if (!response.ok) {
      const message = errorDetail(payload, "Analysis could not be retried");
      setError(message);
      throw new Error(message);
    }
    setDetections([]);
    setTracks([]);
    setStatistics(null);
    setTrackStatistics(null);
    setContinuity(null);
    setJob(payload as AnalysisJob);
  }, [jobId]);

  useEffect(() => {
    if (!jobId) return;
    let stopped = false;
    let timer = 0;

    async function poll() {
      const response = await fetch(apiUrl(`/api/analysis/${jobId}`));
      const payload = await readJson(response);
      if (stopped || !response.ok || !payload || typeof payload !== "object") return;
      const next = payload as AnalysisJob;
      setJob(next);
      if (next.status === "failed" || next.status === "cancelled") {
        setError(next.error || "Analysis failed");
        setDetections([]);
        setTracks([]);
      } else {
        setError(null);
      }
      if (next.status === "running" || next.status === "completed") {
        const [detectionResponse, statsResponse, trackResponse, trackStatsResponse, continuityResponse] = await Promise.all([
          fetch(apiUrl(`/api/analysis/${jobId}/detections`)),
          fetch(apiUrl(`/api/analysis/${jobId}/statistics`)),
          fetch(apiUrl(`/api/analysis/${jobId}/tracks`)),
          fetch(apiUrl(`/api/analysis/${jobId}/tracks/statistics`)),
          fetch(apiUrl(`/api/analysis/${jobId}/continuity`)),
        ]);
        if (stopped) return;
        if (detectionResponse.ok) {
          const body = (await readJson(detectionResponse)) as { detections?: Detection[] } | null;
          setDetections(body?.detections ?? []);
        }
        if (statsResponse.ok) {
          setStatistics((await readJson(statsResponse)) as DetectionStatistics);
        }
        if (trackResponse.ok) {
          const body = (await readJson(trackResponse)) as { tracks?: TrackObservation[] } | null;
          setTracks(body?.tracks ?? []);
        }
        if (trackStatsResponse.ok) {
          setTrackStatistics((await readJson(trackStatsResponse)) as TrackStatistics);
        }
        if (continuityResponse.ok) {
          setContinuity((await readJson(continuityResponse)) as ContinuityReport);
        }
      }
      const exportSettled = !next.exportStatus || next.exportStatus === "skipped" || next.exportStatus === "completed" || next.exportStatus === "failed";
      if (TERMINAL.has(next.status) && exportSettled) window.clearInterval(timer);
    }

    void poll();
    timer = window.setInterval(() => void poll(), 400);
    return () => {
      stopped = true;
      window.clearInterval(timer);
    };
  }, [jobId]);

  return { job, detections, tracks, statistics, trackStatistics, continuity, error, start, cancel, retry, reset, attach };
}
