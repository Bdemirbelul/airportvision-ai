import { useEffect, useState, type RefObject } from "react";
import {
  letterbox,
  overlayBoxes,
  sampleTolerance,
  showsTrackOverlay,
  trackBoxes,
  trackTrails,
  visibleDetections,
  visibleTracks,
  type TrackObservation,
  type ViewMode,
} from "../lib/detectionOverlay.ts";
import type { ZoneAssociation } from "../lib/zones.ts";
import type { Detection } from "../types/pipeline.ts";

interface DetectionOverlayProps {
  videoRef: RefObject<HTMLVideoElement | null>;
  detections: Detection[];
  tracks: TrackObservation[];
  mode: ViewMode;
  frameStride: number;
  fps: number | null;
  maxGapSec: number;
  active: boolean;
  associations?: ZoneAssociation[];
  showTrails?: boolean;
  showZoneNames?: boolean;
}

const TRACK_COLORS = ["#5ce1ff", "#f5b942", "#3dd68c", "#ff5d73", "#b9a6ff"];

function trackColor(trackId: string): string {
  const index = [...trackId].reduce((sum, char) => sum + char.charCodeAt(0), 0) % TRACK_COLORS.length;
  return TRACK_COLORS[index] ?? TRACK_COLORS[0];
}

export function DetectionOverlay({
  videoRef,
  detections,
  tracks,
  mode,
  frameStride,
  fps,
  maxGapSec,
  active,
  associations = [],
  showTrails = true,
  showZoneNames = false,
}: DetectionOverlayProps) {
  const [time, setTime] = useState(0);
  const [size, setSize] = useState({ width: 0, height: 0, videoWidth: 0, videoHeight: 0 });

  useEffect(() => {
    const video = videoRef.current;
    if (!video || !active) return;
    const update = () => {
      setTime(video.currentTime || 0);
      setSize({
        width: video.clientWidth,
        height: video.clientHeight,
        videoWidth: video.videoWidth,
        videoHeight: video.videoHeight,
      });
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(video);
    video.addEventListener("timeupdate", update);
    video.addEventListener("seeked", update);
    video.addEventListener("loadedmetadata", update);
    return () => {
      observer.disconnect();
      video.removeEventListener("timeupdate", update);
      video.removeEventListener("seeked", update);
      video.removeEventListener("loadedmetadata", update);
    };
  }, [videoRef, active, detections, tracks, mode]);

  if (!active || mode === "simulation") return null;
  const layout = letterbox(size.width, size.height, size.videoWidth, size.videoHeight);
  const tolerance = sampleTolerance(frameStride, fps);
  const zoneNames = new Map<string, string>();
  if (mode === "zones" || (mode === "scene" && showZoneNames)) {
    for (const item of associations) {
      if (item.source === "camera-zone" && item.zoneName) zoneNames.set(`${item.trackId}:${item.frameIndex}`, item.zoneName);
    }
  }
  const boxes = showsTrackOverlay(mode)
    ? trackBoxes(visibleTracks(mode, tracks, time, tolerance), layout, zoneNames)
    : overlayBoxes(visibleDetections(mode, detections, time, tolerance), layout);
  const trails = showTrails ? trackTrails(mode, tracks, time, maxGapSec, layout) : [];
  if (boxes.length === 0 && trails.length === 0) return null;

  return (
    <div className="pointer-events-none absolute inset-0" data-testid={showsTrackOverlay(mode) ? "track-overlay" : "detection-overlay"}>
      <svg className="absolute inset-0 h-full w-full" data-testid="track-trails">
        {trails.map((trail) => (
          <polyline
            key={`${trail.trackId}-${trail.points[0]?.x ?? 0}`}
            data-testid="track-trail"
            fill="none"
            stroke={trackColor(trail.trackId)}
            strokeWidth="2"
            points={trail.points.map((point) => `${point.x},${point.y}`).join(" ")}
          />
        ))}
      </svg>
      {boxes.map((box) => (
        <div
          key={box.frameIndex}
          data-testid={showsTrackOverlay(mode) ? "track-box" : "detection-box"}
          className="absolute border-2"
          style={{
            left: box.x,
            top: box.y,
            width: box.width,
            height: box.height,
            borderColor: showsTrackOverlay(mode) ? trackColor(box.trackId ?? "1") : "#5ce1ff",
          }}
        >
          <span
            className="absolute left-0 top-0 -translate-y-full px-1 text-[10px] font-semibold text-bg"
            style={{ backgroundColor: showsTrackOverlay(mode) ? trackColor(box.trackId ?? "1") : "#5ce1ff" }}
          >
            {box.label}
          </span>
        </div>
      ))}
    </div>
  );
}
