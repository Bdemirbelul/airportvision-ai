export interface NormBox {
  cx: number;
  cy: number;
  width: number;
  height: number;
  occlusion?: "none" | "partial" | "heavy";
  difficult?: boolean;
}

export interface PixelRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface ImageBounds {
  left: number;
  top: number;
  width: number;
  height: number;
}

export type Corner = "nw" | "ne" | "sw" | "se";

export type DetectionAction =
  | "next"
  | "previous"
  | "save"
  | "delete"
  | "zoom-in"
  | "zoom-out"
  | "zoom-reset"
  | "verified-empty"
  | "needs-review"
  | "next-unreviewed";

const MIN_PIXELS = 2;

export function clientToImage(
  clientX: number,
  clientY: number,
  bounds: ImageBounds,
  imageWidth: number,
  imageHeight: number,
): { x: number; y: number } | null {
  if (bounds.width <= 0 || bounds.height <= 0 || imageWidth <= 0 || imageHeight <= 0) return null;
  const x = ((clientX - bounds.left) / bounds.width) * imageWidth;
  const y = ((clientY - bounds.top) / bounds.height) * imageHeight;
  if (x < -0.5 || y < -0.5 || x > imageWidth + 0.5 || y > imageHeight + 0.5) return null;
  return {
    x: Math.min(imageWidth, Math.max(0, x)),
    y: Math.min(imageHeight, Math.max(0, y)),
  };
}

export function yoloToPixels(box: NormBox, imageWidth: number, imageHeight: number): PixelRect {
  return {
    x: (box.cx - box.width / 2) * imageWidth,
    y: (box.cy - box.height / 2) * imageHeight,
    w: box.width * imageWidth,
    h: box.height * imageHeight,
  };
}

export function pixelsToYolo(rect: PixelRect, imageWidth: number, imageHeight: number): NormBox | null {
  if (imageWidth <= 0 || imageHeight <= 0) return null;
  const left = clamp(rect.x, 0, imageWidth);
  const top = clamp(rect.y, 0, imageHeight);
  const right = clamp(rect.x + rect.w, 0, imageWidth);
  const bottom = clamp(rect.y + rect.h, 0, imageHeight);
  const width = right - left;
  const height = bottom - top;
  if (width < MIN_PIXELS || height < MIN_PIXELS) return null;
  return {
    cx: (left + right) / 2 / imageWidth,
    cy: (top + bottom) / 2 / imageHeight,
    width: width / imageWidth,
    height: height / imageHeight,
  };
}

export function clampNormBox(box: NormBox): NormBox | null {
  if (!(box.width > 0) || !(box.height > 0)) return null;
  const width = Math.min(box.width, 1);
  const height = Math.min(box.height, 1);
  const cx = clamp(box.cx, width / 2, 1 - width / 2);
  const cy = clamp(box.cy, height / 2, 1 - height / 2);
  if (!(width > 0 && width <= 1 && height > 0 && height <= 1)) return null;
  return { cx, cy, width, height };
}

export function moveNormBox(box: NormBox, dx: number, dy: number): NormBox | null {
  return clampNormBox({ ...box, cx: box.cx + dx, cy: box.cy + dy });
}

export function resizeFromCorner(
  box: NormBox,
  corner: Corner,
  x: number,
  y: number,
  imageWidth: number,
  imageHeight: number,
): NormBox | null {
  const rect = yoloToPixels(box, imageWidth, imageHeight);
  let left = rect.x;
  let top = rect.y;
  let right = rect.x + rect.w;
  let bottom = rect.y + rect.h;
  if (corner === "nw" || corner === "sw") left = x;
  else right = x;
  if (corner === "nw" || corner === "ne") top = y;
  else bottom = y;
  const nextLeft = Math.min(left, right);
  const nextTop = Math.min(top, bottom);
  return pixelsToYolo(
    { x: nextLeft, y: nextTop, w: Math.abs(right - left), h: Math.abs(bottom - top) },
    imageWidth,
    imageHeight,
  );
}

export function hitTest(boxes: Array<{ id: string } & NormBox>, x: number, y: number, imageWidth: number, imageHeight: number): string | null {
  const hits = boxes.filter((item) => contains(item, x, y, imageWidth, imageHeight));
  if (hits.length === 0) return null;
  hits.sort((left, right) => left.width * left.height - right.width * right.height);
  return hits[0]?.id ?? null;
}

export function hitCorner(
  box: NormBox,
  x: number,
  y: number,
  imageWidth: number,
  imageHeight: number,
  handlePixels: number,
): Corner | null {
  const rect = yoloToPixels(box, imageWidth, imageHeight);
  const corners: Array<[Corner, number, number]> = [
    ["nw", rect.x, rect.y],
    ["ne", rect.x + rect.w, rect.y],
    ["sw", rect.x, rect.y + rect.h],
    ["se", rect.x + rect.w, rect.y + rect.h],
  ];
  for (const [corner, cx, cy] of corners) {
    if (Math.abs(x - cx) <= handlePixels && Math.abs(y - cy) <= handlePixels) return corner;
  }
  return null;
}

export function overlapPairs(boxes: NormBox[]): number {
  let count = 0;
  for (let left = 0; left < boxes.length; left += 1) {
    for (let right = left + 1; right < boxes.length; right += 1) {
      const a = boxes[left];
      const b = boxes[right];
      if (a && b && intersection(a, b) > 0) count += 1;
    }
  }
  return count;
}

export function smallBoxCount(boxes: NormBox[]): number {
  return boxes.filter((box) => box.width * box.height < 0.002).length;
}

export function duplicateDropIndexes(boxes: NormBox[], imageWidth: number, imageHeight: number, minimumIou = 0.9): number[] {
  const dropped: number[] = [];
  const pixels = boxes.map((box) => yoloToPixels(box, imageWidth, imageHeight));
  for (let index = 0; index < pixels.length; index += 1) {
    if (dropped.includes(index)) continue;
    for (let later = index + 1; later < pixels.length; later += 1) {
      if (dropped.includes(later)) continue;
      if (pixelIou(pixels[index], pixels[later]) >= minimumIou) dropped.push(later);
    }
  }
  return dropped;
}

function pixelIou(left: PixelRect, right: PixelRect): number {
  const x1 = Math.max(left.x, right.x);
  const y1 = Math.max(left.y, right.y);
  const x2 = Math.min(left.x + left.w, right.x + right.w);
  const y2 = Math.min(left.y + left.h, right.y + right.h);
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (intersection <= 0) return 0;
  const union = left.w * left.h + right.w * right.h - intersection;
  return union > 0 ? intersection / union : 0;
}

export function sameBoxes(saved: NormBox[], draft: NormBox[]): boolean {
  if (saved.length !== draft.length) return false;
  return saved.every((box, index) => {
    const other = draft[index];
    if (!other) return false;
    return Math.abs(box.cx - other.cx) < 1e-6
      && Math.abs(box.cy - other.cy) < 1e-6
      && Math.abs(box.width - other.width) < 1e-6
      && Math.abs(box.height - other.height) < 1e-6
      && (box.occlusion ?? "none") === (other.occlusion ?? "none")
      && Boolean(box.difficult) === Boolean(other.difficult);
  });
}

export function detectionShortcut(key: string, meta: boolean): DetectionAction | null {
  if ((meta && key.toLowerCase() === "s") || key.toLowerCase() === "s") return "save";
  if (key === "ArrowRight" || key === ".") return "next";
  if (key === "ArrowLeft" || key === ",") return "previous";
  if (key === "Delete" || key === "Backspace") return "delete";
  if (key === "+" || key === "=") return "zoom-in";
  if (key === "-" || key === "_") return "zoom-out";
  if (key === "0") return "zoom-reset";
  if (key.toLowerCase() === "e") return "verified-empty";
  if (key.toLowerCase() === "r") return "needs-review";
  if (key.toLowerCase() === "u") return "next-unreviewed";
  return null;
}

export function nextZoom(current: number, direction: "in" | "out" | "reset"): number {
  const steps = [0.5, 0.75, 1, 1.5, 2, 3];
  if (direction === "reset") return 1;
  if (direction === "in") return steps.find((step) => step > current + 0.001) ?? 3;
  return [...steps].reverse().find((step) => step < current - 0.001) ?? 0.5;
}

function contains(box: NormBox, x: number, y: number, imageWidth: number, imageHeight: number): boolean {
  const rect = yoloToPixels(box, imageWidth, imageHeight);
  return x >= rect.x && y >= rect.y && x <= rect.x + rect.w && y <= rect.y + rect.h;
}

function intersection(left: NormBox, right: NormBox): number {
  const a = edges(left);
  const b = edges(right);
  const width = Math.min(a.right, b.right) - Math.max(a.left, b.left);
  const height = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
  if (width <= 0 || height <= 0) return 0;
  return width * height;
}

function edges(box: NormBox): { left: number; top: number; right: number; bottom: number } {
  return {
    left: box.cx - box.width / 2,
    top: box.cy - box.height / 2,
    right: box.cx + box.width / 2,
    bottom: box.cy + box.height / 2,
  };
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}
