import { useEffect, useState, type RefObject } from "react";
import { apiUrl } from "../lib/api.ts";
import { letterbox } from "../lib/detectionOverlay.ts";

export interface SegmentationClass {
  id: number;
  name: string;
  color: string;
}

export interface SegmentationIndex {
  classes: SegmentationClass[];
  note: string;
  frames: { frameIndex: number; timestampSec: number; meanConfidence: number }[];
}

interface SegmentationOverlayProps {
  videoRef: RefObject<HTMLVideoElement | null>;
  jobId: string | null;
  index: SegmentationIndex | null;
  active: boolean;
  opacity: number;
  fps: number | null;
  stride: number;
}

export function useSegmentationIndex(jobId: string | null, enabled: boolean): SegmentationIndex | null {
  const [index, setIndex] = useState<SegmentationIndex | null>(null);
  useEffect(() => {
    if (!jobId || !enabled) {
      setIndex(null);
      return;
    }
    let stopped = false;
    void fetch(apiUrl(`/api/analysis/${jobId}/segmentation`))
      .then(async (response) => {
        if (!response.ok) return null;
        return (await response.json()) as SegmentationIndex;
      })
      .then((payload) => {
        if (!stopped) setIndex(payload);
      })
      .catch(() => {
        if (!stopped) setIndex(null);
      });
    return () => {
      stopped = true;
    };
  }, [jobId, enabled]);
  return index;
}

export function SegmentationOverlay({ videoRef, jobId, index, active, opacity, fps, stride }: SegmentationOverlayProps) {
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
  }, [videoRef, active, jobId]);

  if (!active || !jobId || !index || index.frames.length === 0) return null;
  const tolerance = fps && fps > 0 ? Math.max(stride, 1) / fps : 0.5;
  const frame = nearestFrame(index.frames, time, tolerance);
  if (!frame) return null;
  const layout = letterbox(size.width, size.height, size.videoWidth, size.videoHeight);
  if (layout.contentWidth <= 0) return null;
  return (
    <img
      data-testid="segmentation-overlay"
      alt=""
      className="pointer-events-none absolute"
      style={{
        left: layout.offsetX,
        top: layout.offsetY,
        width: layout.contentWidth,
        height: layout.contentHeight,
        opacity,
        imageRendering: "pixelated",
      }}
      src={apiUrl(`/api/analysis/${jobId}/segmentation/${frame.frameIndex}`)}
    />
  );
}

export function SegmentationLegend({
  classes,
  note,
  meanConfidence,
}: {
  classes: SegmentationClass[];
  note: string | null;
  meanConfidence: number | null;
}) {
  if (classes.length === 0) return null;
  return (
    <div className="px-4 pb-3 text-xs" data-testid="aeroscapes-legend">
      <p className="text-ink">AeroScapes overlay. {note}</p>
      {meanConfidence != null ? (
        <p className="mt-1 text-muted">Mean max-softmax confidence {meanConfidence.toFixed(2)}. Pixel alpha follows that confidence.</p>
      ) : null}
      <ul className="mt-2 flex flex-wrap gap-x-3 gap-y-1">
        {classes.map((item) => (
          <li key={item.id} className="flex items-center gap-1">
            <span className="inline-block h-2.5 w-2.5 border border-line" style={{ backgroundColor: item.color }} />
            {item.name}
          </li>
        ))}
      </ul>
    </div>
  );
}

function nearestFrame(
  frames: SegmentationIndex["frames"],
  time: number,
  tolerance: number,
): SegmentationIndex["frames"][number] | null {
  let best = frames[0];
  let distance = Math.abs(best.timestampSec - time);
  for (const frame of frames) {
    const next = Math.abs(frame.timestampSec - time);
    if (next < distance) {
      best = frame;
      distance = next;
    }
  }
  if (!best || distance > tolerance + 1e-3) return null;
  return best;
}
