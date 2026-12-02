import { letterbox, type Letterbox } from "./detectionOverlay.ts";

export type ZoneType = "RUNWAY" | "TAXIWAY" | "APRON" | "STAND" | "OTHER";

export interface NormPoint {
  x: number;
  y: number;
}

export interface CameraZone {
  id: string;
  name: string;
  zoneType: ZoneType;
  vertices: NormPoint[];
  visible: boolean;
  priority: number | null;
}

export interface ZoneAssociation {
  trackId: string;
  frameIndex: number;
  timestampSec: number;
  anchorX: number;
  anchorY: number;
  zoneId: string | null;
  zoneName: string | null;
  zoneType: ZoneType | null;
  motion: "moving" | "static" | "unknown";
  source: "camera-zone";
}

export interface ZoneOccupancy {
  zoneId: string;
  zoneName: string;
  zoneType: ZoneType;
  status: "occupied" | "clear" | "unknown";
  occupyingTrackIds: string[];
  uncertainTrackIds: string[];
  firstEntrySec: number | null;
  lastObservedSec: number | null;
  evidence: string;
  note: string;
  source: "camera-zone";
}

export interface OccupancyReport {
  atSec: number;
  covered: boolean;
  zones: ZoneOccupancy[];
  limitation: string;
  source: "camera-zone";
}

export interface ZoneTimelineEntry {
  zoneId: string;
  zoneName: string;
  zoneType: ZoneType;
  trackId: string;
  motion: "moving" | "static" | "unknown";
  startSec: number;
  endSec: number;
  countsAsAircraft: boolean;
  source: "camera-zone";
}

export interface CalibrationDraft {
  uploadId: string;
  cameraId: string;
  status: "unset" | "insufficient" | "invalid" | "ready_for_estimation";
  statusReason: string;
  pointCount: number;
  points: { id: string; image: NormPoint; schematic: NormPoint }[];
  projectionActive: false;
  homographyVerified: false;
  matrix: null;
  source: "calibration-draft";
}

export interface EditorState {
  zones: CameraZone[];
  draft: NormPoint[];
  drawing: boolean;
  selectedId: string | null;
}

export const ZONE_COLORS: Record<ZoneType, string> = {
  RUNWAY: "#f5b942",
  TAXIWAY: "#5ce1ff",
  APRON: "#93a4c0",
  STAND: "#3dd68c",
  OTHER: "#b9a6ff",
};

const ORIENT_EPS = 1e-8;
const AREA_EPS = 1e-6;

export function zoneOverlayEnabled(mode: string): boolean {
  return mode === "zones";
}

export function mapNormalized(point: NormPoint, layout: Letterbox): { x: number; y: number } | null {
  if (layout.contentWidth <= 0 || layout.contentHeight <= 0) return null;
  return {
    x: layout.offsetX + point.x * layout.contentWidth,
    y: layout.offsetY + point.y * layout.contentHeight,
  };
}

export function displayToNormalized(x: number, y: number, layout: Letterbox): NormPoint | null {
  if (layout.contentWidth <= 0 || layout.contentHeight <= 0) return null;
  const nx = (x - layout.offsetX) / layout.contentWidth;
  const ny = (y - layout.offsetY) / layout.contentHeight;
  if (nx < -0.001 || ny < -0.001 || nx > 1.001 || ny > 1.001) return null;
  return { x: clamp01(nx), y: clamp01(ny) };
}

export function polygonAttribute(vertices: NormPoint[], layout: Letterbox): string {
  return vertices
    .map((vertex) => {
      const point = mapNormalized(vertex, layout);
      return point ? `${point.x},${point.y}` : "";
    })
    .filter(Boolean)
    .join(" ");
}

export function playerLayout(containerWidth: number, containerHeight: number, videoWidth: number, videoHeight: number): Letterbox {
  return letterbox(containerWidth, containerHeight, videoWidth, videoHeight);
}

function clamp01(value: number): number {
  return Math.min(1, Math.max(0, value));
}

function orient(a: NormPoint, b: NormPoint, c: NormPoint): number {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

function polygonArea(vertices: NormPoint[]): number {
  let total = 0;
  for (let index = 0; index < vertices.length; index += 1) {
    const start = vertices[index];
    const end = vertices[(index + 1) % vertices.length];
    if (!start || !end) continue;
    total += start.x * end.y - end.x * start.y;
  }
  return Math.abs(total) / 2;
}

function same(left: NormPoint, right: NormPoint): boolean {
  return Math.abs(left.x - right.x) <= AREA_EPS && Math.abs(left.y - right.y) <= AREA_EPS;
}

function onSegment(a: NormPoint, b: NormPoint, point: NormPoint): boolean {
  return (
    point.x >= Math.min(a.x, b.x) - ORIENT_EPS &&
    point.x <= Math.max(a.x, b.x) + ORIENT_EPS &&
    point.y >= Math.min(a.y, b.y) - ORIENT_EPS &&
    point.y <= Math.max(a.y, b.y) + ORIENT_EPS &&
    Math.abs(orient(a, b, point)) <= ORIENT_EPS
  );
}

function edgesConflict(a: NormPoint, b: NormPoint, c: NormPoint, d: NormPoint): boolean {
  const o1 = orient(a, b, c);
  const o2 = orient(a, b, d);
  const o3 = orient(c, d, a);
  const o4 = orient(c, d, b);
  if (o1 * o2 < 0 && o3 * o4 < 0) return true;
  if (Math.abs(o1) <= ORIENT_EPS && onSegment(a, b, c)) return true;
  if (Math.abs(o2) <= ORIENT_EPS && onSegment(a, b, d)) return true;
  if (Math.abs(o3) <= ORIENT_EPS && onSegment(c, d, a)) return true;
  if (Math.abs(o4) <= ORIENT_EPS && onSegment(c, d, b)) return true;
  return false;
}

export function validatePolygon(vertices: NormPoint[]): string | null {
  const points = vertices.length >= 2 && same(vertices[0] as NormPoint, vertices[vertices.length - 1] as NormPoint)
    ? vertices.slice(0, -1)
    : vertices.slice();
  if (points.length < 3) return "A zone needs at least 3 vertices.";
  for (const point of points) {
    if (point.x < 0 || point.x > 1 || point.y < 0 || point.y > 1) return "A vertex is outside the video.";
  }
  for (let index = 0; index < points.length; index += 1) {
    for (let follow = index + 1; follow < points.length; follow += 1) {
      if (same(points[index] as NormPoint, points[follow] as NormPoint)) return "Vertices must be distinct.";
    }
  }
  for (let left = 0; left < points.length; left += 1) {
    for (let right = left + 1; right < points.length; right += 1) {
      if (right === left + 1 || (left === 0 && right === points.length - 1)) continue;
      const a = points[left];
      const b = points[(left + 1) % points.length];
      const c = points[right];
      const d = points[(right + 1) % points.length];
      if (a && b && c && d && edgesConflict(a, b, c, d)) return "The polygon crosses itself.";
    }
  }
  if (polygonArea(points) <= AREA_EPS) return "The polygon area is too small.";
  return null;
}

export function applyZoneEdit(
  state: EditorState,
  action:
    | { type: "replace"; zones: CameraZone[] }
    | { type: "begin" }
    | { type: "cancel" }
    | { type: "add"; point: NormPoint }
    | { type: "move"; zoneId: string; index: number; point: NormPoint }
    | { type: "finish"; id: string; name: string; zoneType: ZoneType }
    | { type: "rename"; id: string; name: string }
    | { type: "type"; id: string; zoneType: ZoneType }
    | { type: "visible"; id: string }
    | { type: "delete"; id: string }
    | { type: "select"; id: string | null },
): { state: EditorState; error: string | null } {
  if (action.type === "replace") return { state: { ...state, zones: action.zones, draft: [], drawing: false }, error: null };
  if (action.type === "begin") return { state: { ...state, drawing: true, draft: [], selectedId: null }, error: null };
  if (action.type === "cancel") return { state: { ...state, drawing: false, draft: [] }, error: null };
  if (action.type === "add") return { state: { ...state, drawing: true, draft: [...state.draft, action.point] }, error: null };
  if (action.type === "select") return { state: { ...state, selectedId: action.id }, error: null };
  if (action.type === "finish") {
    const problem = validatePolygon(state.draft);
    if (problem) return { state, error: problem };
    const zone: CameraZone = {
      id: action.id,
      name: action.name.trim() || "Zone",
      zoneType: action.zoneType,
      vertices: state.draft,
      visible: true,
      priority: null,
    };
    return { state: { zones: [...state.zones, zone], draft: [], drawing: false, selectedId: zone.id }, error: null };
  }
  const zones = state.zones.map((zone) => {
    if (zone.id !== ("id" in action ? action.id : "") && action.type !== "move") return zone;
    if (action.type === "rename" && zone.id === action.id) return { ...zone, name: action.name };
    if (action.type === "type" && zone.id === action.id) return { ...zone, zoneType: action.zoneType };
    if (action.type === "visible" && zone.id === action.id) return { ...zone, visible: !zone.visible };
    if (action.type === "move" && zone.id === action.zoneId) {
      const vertices = zone.vertices.map((vertex, index) => (index === action.index ? action.point : vertex));
      return { ...zone, vertices };
    }
    return zone;
  });
  if (action.type === "move") {
    const zone = zones.find((item) => item.id === action.zoneId);
    const problem = zone ? validatePolygon(zone.vertices) : "Zone not found.";
    if (problem) return { state, error: problem };
  }
  if (action.type === "delete") {
    return {
      state: {
        ...state,
        zones: state.zones.filter((zone) => zone.id !== action.id),
        selectedId: state.selectedId === action.id ? null : state.selectedId,
      },
      error: null,
    };
  }
  return { state: { ...state, zones }, error: null };
}

export function zoneLabel(associations: ZoneAssociation[], trackId: string, frameIndex: number): string | null {
  const match = associations.find((item) => item.source === "camera-zone" && item.trackId === trackId && item.frameIndex === frameIndex);
  return match?.zoneName ?? null;
}
