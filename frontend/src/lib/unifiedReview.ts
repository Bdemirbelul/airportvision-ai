/** Research review rules for the 18-class detector. Aircraft YOLO saves stay on class 0. */

export const OFFICIAL_DETECTION_CLASSES = [
  "aircraft",
  "tug",
  "connected-boarding-bridge",
  "cargo-loading-equipment",
  "connected-catering-truck",
  "connected-pushback-tug",
  "worker",
  "safety-vest",
  "cone",
  "baggage-truck",
  "catering-truck",
  "fuel-truck",
  "ground-power-unit",
  "jet-bridge",
  "ramp-loader",
  "rolling-stairway",
  "stairway",
  "tank-hose",
] as const;

export const RARE_REVIEW_CLASSES = [
  "baggage-truck",
  "catering-truck",
  "ground-power-unit",
  "jet-bridge",
  "ramp-loader",
  "rolling-stairway",
  "stairway",
  "tank-hose",
] as const;

export type BoxOrigin = "human" | "detector" | "quarantine-proposal";
export type FrameStatus = "unreviewed" | "partial" | "verified" | "verified-empty" | "rejected";

export interface ReviewBox {
  className: string;
  origin: BoxOrigin;
  verified: boolean;
}

export interface ReviewFrame {
  id: string;
  sequenceId: string;
  status: FrameStatus;
  annotatorId: string;
  boxes: ReviewBox[];
}

export function reviewShortcut(key: string): "save" | "empty" | "partial" | "next-rare" | "reject" | null {
  if (key === "s" || key === "S") return "save";
  if (key === "e" || key === "E") return "empty";
  if (key === "p" || key === "P") return "partial";
  if (key === "n" || key === "N") return "next-rare";
  if (key === "x" || key === "X") return "reject";
  return null;
}

export function suggestionIsProvisional(origin: BoxOrigin): boolean {
  return origin !== "human";
}

export function exportBlocker(frame: ReviewFrame): string | null {
  if (frame.annotatorId.trim().length < 2) return "An annotator id is required before a frame can be exported.";
  if (frame.status === "unreviewed") return "An unreviewed frame cannot be exported as ground truth.";
  const unofficial = frame.boxes.find((box) => !OFFICIAL_DETECTION_CLASSES.includes(box.className as (typeof OFFICIAL_DETECTION_CLASSES)[number]));
  if (unofficial) return `${unofficial.className} is not an official detection class.`;
  const unverified = frame.boxes.find((box) => suggestionIsProvisional(box.origin) || !box.verified);
  if (unverified && frame.status === "verified") return "A detector or quarantine suggestion stays provisional until a person verifies that box.";
  if (frame.status === "verified-empty" && frame.boxes.length > 0) return "A verified-empty frame cannot also contain boxes.";
  return null;
}

export function preferDiverseFrames<T extends { sequenceId: string; rare: boolean }>(frames: T[]): T[] {
  const rare = frames.filter((frame) => frame.rare);
  const rest = frames.filter((frame) => !frame.rare);
  const ordered: T[] = [];
  const seen = new Set<string>();
  for (const frame of rare) {
    if (seen.has(frame.sequenceId)) continue;
    seen.add(frame.sequenceId);
    ordered.push(frame);
  }
  for (const frame of rare) {
    if (!ordered.includes(frame)) ordered.push(frame);
  }
  return ordered.concat(rest);
}
