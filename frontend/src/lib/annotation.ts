export type AnnotationAction = "mark-in" | "mark-out" | "step-back" | "step-forward" | "slower" | "faster";

export function stepFrame(time: number, fps: number, direction: -1 | 1, duration: number): number {
  const step = fps > 0 ? 1 / fps : 0;
  const next = time + direction * step;
  return Math.min(Math.max(duration, 0), Math.max(0, next));
}

export function orderedInterval(start: number, end: number): { start: number; end: number } | null {
  if (!(end > start)) return null;
  return { start, end };
}

export function annotationShortcut(key: string): AnnotationAction | null {
  if (key === "[") return "mark-in";
  if (key === "]") return "mark-out";
  if (key === "," || key === "ArrowLeft") return "step-back";
  if (key === "." || key === "ArrowRight") return "step-forward";
  if (key === "-" || key === "1") return "slower";
  if (key === "=" || key === "2") return "faster";
  return null;
}

export function nextRate(current: 1 | 2 | 4, direction: "slower" | "faster"): 1 | 2 | 4 {
  const order: (1 | 2 | 4)[] = [1, 2, 4];
  const index = order.indexOf(current);
  if (direction === "slower") return order[Math.max(0, index - 1)] ?? 1;
  return order[Math.min(order.length - 1, index + 1)] ?? 4;
}

export function boundaryStyle(start: number, end: number, duration: number): { left: string; width: string } | null {
  if (!(duration > 0) || !(end > start)) return null;
  const left = Math.max(0, Math.min(100, (start / duration) * 100));
  const width = Math.max(0.4, Math.min(100 - left, ((end - start) / duration) * 100));
  return { left: `${left}%`, width: `${width}%` };
}

export interface StoredLabel {
  id: string;
  videoId: string;
  activity: string;
  startTimestampSec: number;
  endTimestampSec: number;
  trackId: string | null;
  aircraftIdentity: string | null;
  annotatorId: string;
  notes: string;
  license: string;
  aircraftVisible: boolean | null;
  transitionReviewed: boolean;
  expectedZone: string | null;
}

export function resumeFields(label: StoredLabel) {
  return {
    editingId: label.id,
    videoId: label.videoId,
    activity: label.activity,
    start: String(label.startTimestampSec),
    end: String(label.endTimestampSec),
    trackId: label.trackId ?? "",
    identity: label.aircraftIdentity ?? "",
    annotator: label.annotatorId,
    notes: label.notes,
    license: label.license,
    visible: label.aircraftVisible === true ? "visible" : label.aircraftVisible === false ? "absent" : "unspecified",
    reviewed: label.transitionReviewed,
    expectedZone: label.expectedZone ?? "",
  };
}

export function labelReady(annotator: string, license: string, start: number, end: number): string | null {
  if (annotator.trim().length < 2) return "Enter an annotator id of at least 2 characters before saving.";
  if (license.trim().length < 2) return "Enter the license before saving. It is not taken from the file name.";
  if (!(end > start)) return "The interval end must be after the start.";
  return null;
}

export function benchmarkCoverage(recordings: number, labelsOnVideo: number): string {
  const recording =
    recordings >= 2
      ? `${recordings} recordings are registered. Each needs its own human labels.`
      : "No second recording is imported.";
  return `Dataset videos: ${recordings}. Human labels on this video: ${labelsOnVideo}. ${recording} The benchmark stays incomplete until a person labels more than one recording.`;
}
