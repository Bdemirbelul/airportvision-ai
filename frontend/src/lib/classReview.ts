import { OFFICIAL_DETECTION_CLASSES, type FrameStatus, type ReviewBox } from "./unifiedReview.ts";

export interface ClassBox extends ReviewBox {
  id: string;
  cx: number;
  cy: number;
  width: number;
  height: number;
  agreement?: string;
  tier?: "gold" | "silver" | "quarantine";
}

export interface ClassFrame {
  id: string;
  sequenceId: string;
  imageUrl: string;
  width: number;
  height: number;
  status: FrameStatus;
  annotatorId: string;
  boxes: ClassBox[];
  history: string[];
  practice: boolean;
}

export function cycleClass(current: string, direction: -1 | 1): string {
  const names = OFFICIAL_DETECTION_CLASSES;
  const index = Math.max(0, names.indexOf(current as (typeof names)[number]));
  return names[(index + direction + names.length) % names.length] ?? names[0];
}

export function classCompleteness(boxes: ClassBox[], supervised: readonly string[]): Record<string, "empty" | "partial" | "present"> {
  const result = {} as Record<string, "empty" | "partial" | "present">;
  for (const name of supervised) {
    const matches = boxes.filter((box) => box.className === name);
    if (matches.length === 0) result[name] = "empty";
    else if (matches.every((box) => box.verified && box.origin === "human")) result[name] = "present";
    else result[name] = "partial";
  }
  return result;
}

export function nextSequenceIndex(frames: { sequenceId: string }[], index: number): number {
  if (frames.length === 0) return 0;
  const current = frames[index]?.sequenceId;
  for (let step = 1; step <= frames.length; step += 1) {
    const candidate = (index + step) % frames.length;
    if (frames[candidate]?.sequenceId !== current) return candidate;
  }
  return (index + 1) % frames.length;
}

export function reviewExportBlocker(frame: ClassFrame): string | null {
  if (frame.practice) return "A practice canvas is not an airport image and cannot enter the training manifest.";
  if (frame.annotatorId.trim().length < 2) return "Enter an annotator id before export.";
  if (frame.status === "unreviewed") return "Choose verified, verified-empty, partial, or rejected before export.";
  if (frame.status === "verified-empty" && frame.boxes.length > 0) return "Remove boxes before marking the frame verified-empty.";
  const pending = frame.boxes.find((box) => box.origin !== "human" || !box.verified);
  if (pending && frame.status === "verified") return "Verify each box. A suggestion is not ground truth.";
  return null;
}
