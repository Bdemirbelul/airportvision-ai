import type { Detection } from "../types/pipeline.ts";

export type ViewMode = "simulation" | "detector" | "tracks" | "zones" | "scene";

export interface TrackObservation {
  trackId: string;
  frameIndex: number;
  timestampSec: number;
  bbox: { x1: number; y1: number; x2: number; y2: number };
  confidence: number;
  className: string;
  source: "tracker";
  status?: "new" | "tracked" | "lost" | null;
}

export interface Letterbox {
  scale: number;
  offsetX: number;
  offsetY: number;
  contentWidth: number;
  contentHeight: number;
}

export interface OverlayBox {
  x: number;
  y: number;
  width: number;
  height: number;
  label: string;
  frameIndex: number;
  trackId?: string;
}

export function letterbox(
  containerWidth: number,
  containerHeight: number,
  videoWidth: number,
  videoHeight: number,
): Letterbox {
  if (containerWidth <= 0 || containerHeight <= 0 || videoWidth <= 0 || videoHeight <= 0) {
    return { scale: 0, offsetX: 0, offsetY: 0, contentWidth: 0, contentHeight: 0 };
  }
  const scale = Math.min(containerWidth / videoWidth, containerHeight / videoHeight);
  const contentWidth = videoWidth * scale;
  const contentHeight = videoHeight * scale;
  return {
    scale,
    offsetX: (containerWidth - contentWidth) / 2,
    offsetY: (containerHeight - contentHeight) / 2,
    contentWidth,
    contentHeight,
  };
}

export function mapBox(
  bbox: { x1: number; y1: number; x2: number; y2: number },
  layout: Letterbox,
): { x: number; y: number; width: number; height: number } | null {
  if (layout.scale <= 0) return null;
  const width = (bbox.x2 - bbox.x1) * layout.scale;
  const height = (bbox.y2 - bbox.y1) * layout.scale;
  if (width <= 0 || height <= 0) return null;
  return {
    x: layout.offsetX + bbox.x1 * layout.scale,
    y: layout.offsetY + bbox.y1 * layout.scale,
    width,
    height,
  };
}

export function sampleTolerance(frameStride: number, fps: number | null): number {
  if (fps && fps > 0 && frameStride > 0) return frameStride / fps;
  return 0.5;
}

export function detectionsAtTime(detections: Detection[], time: number, tolerance: number): Detection[] {
  const real = detections.filter((item) => item.source === "detector");
  if (real.length === 0) return [];
  let nearest = real[0]?.timestampSec ?? 0;
  let distance = Math.abs(nearest - time);
  for (const item of real) {
    const next = Math.abs(item.timestampSec - time);
    if (next < distance) {
      nearest = item.timestampSec;
      distance = next;
    }
  }
  if (distance > tolerance) return [];
  return real.filter((item) => Math.abs(item.timestampSec - nearest) < 0.0001);
}

export function visibleDetections(
  mode: ViewMode,
  detections: Detection[],
  time: number,
  tolerance: number,
): Detection[] {
  if (mode !== "detector") return [];
  return detectionsAtTime(detections, time, tolerance);
}

export function observationsAtTime<T extends { timestampSec: number; source: string }>(
  items: T[],
  time: number,
  tolerance: number,
  source: string,
): T[] {
  const real = items.filter((item) => item.source === source);
  if (real.length === 0) return [];
  let nearest = real[0]?.timestampSec ?? 0;
  let distance = Math.abs(nearest - time);
  for (const item of real) {
    const next = Math.abs(item.timestampSec - time);
    if (next < distance) {
      nearest = item.timestampSec;
      distance = next;
    }
  }
  if (distance > tolerance) return [];
  return real.filter((item) => Math.abs(item.timestampSec - nearest) < 0.0001);
}

export function showsTrackOverlay(mode: ViewMode): boolean {
  return mode === "tracks" || mode === "zones" || mode === "scene";
}

export function visibleTracks(
  mode: ViewMode,
  tracks: TrackObservation[],
  time: number,
  tolerance: number,
): TrackObservation[] {
  if (!showsTrackOverlay(mode)) return [];
  return observationsAtTime(tracks, time, tolerance, "tracker");
}

export interface Trail {
  trackId: string;
  points: { x: number; y: number }[];
}

export function trackTrails(
  mode: ViewMode,
  tracks: TrackObservation[],
  time: number,
  maxGapSec: number,
  layout: Letterbox,
): Trail[] {
  if (!showsTrackOverlay(mode) || layout.scale <= 0) return [];
  const groups = new Map<string, TrackObservation[]>();
  for (const track of tracks) {
    if (track.source !== "tracker" || track.timestampSec > time + 0.0001) continue;
    const list = groups.get(track.trackId) ?? [];
    list.push(track);
    groups.set(track.trackId, list);
  }
  const trails: Trail[] = [];
  for (const [trackId, items] of groups) {
    const ordered = [...items].sort((left, right) => left.timestampSec - right.timestampSec);
    let current: { x: number; y: number }[] = [];
    let previousTime: number | null = null;
    for (const item of ordered) {
      if (previousTime !== null && item.timestampSec - previousTime > maxGapSec) {
        if (current.length > 1) trails.push({ trackId, points: current });
        current = [];
      }
      const centerX = (item.bbox.x1 + item.bbox.x2) / 2;
      const centerY = (item.bbox.y1 + item.bbox.y2) / 2;
      current.push({
        x: layout.offsetX + centerX * layout.scale,
        y: layout.offsetY + centerY * layout.scale,
      });
      previousTime = item.timestampSec;
    }
    if (current.length > 1) trails.push({ trackId, points: current });
  }
  return trails;
}

export function trackBoxes(
  tracks: TrackObservation[],
  layout: Letterbox,
  zoneNames?: ReadonlyMap<string, string>,
): OverlayBox[] {
  return tracks.flatMap((track) => {
    const mapped = mapBox(track.bbox, layout);
    if (!mapped) return [];
    const state = track.status === "new" ? " new" : "";
    const zone = zoneNames?.get(`${track.trackId}:${track.frameIndex}`);
    const place = zone ? `${zone} · ` : "";
    return [
      {
        ...mapped,
        label: `T${track.trackId} ${place}${track.className} ${Math.round(track.confidence * 100)}%${state}`,
        frameIndex: track.frameIndex * 1000 + Number(track.trackId),
        trackId: track.trackId,
      },
    ];
  });
}

export function overlayBoxes(detections: Detection[], layout: Letterbox): OverlayBox[] {
  const boxes: OverlayBox[] = [];
  detections.forEach((detection, index) => {
    const mapped = mapBox(detection.bbox, layout);
    if (!mapped) return;
    boxes.push({
      ...mapped,
      label: `${detection.className} ${Math.round(detection.confidence * 100)}%`,
      frameIndex: detection.frameIndex * 1000 + index,
    });
  });
  return boxes;
}

export function analysisProgressLabel(status: string, progress: number, processedFrames: number, error: string | null): string {
  if (status === "queued") return "Queued";
  if (status === "running") {
    return `Analyzing ${Math.round(progress * 100)}% · ${processedFrames} frames inferred`;
  }
  if (status === "completed") return "Analysis complete";
  if (status === "cancelled") return "Analysis cancelled";
  return error && error.trim() ? error : "Analysis failed";
}
