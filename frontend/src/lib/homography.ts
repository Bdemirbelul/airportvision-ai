import { letterbox, type Letterbox } from "./detectionOverlay.ts";
import { displayToNormalized, mapNormalized, type NormPoint } from "./zones.ts";

export type CalibrationState =
  | "unconfigured"
  | "insufficient_points"
  | "estimated"
  | "validation_failed"
  | "verified"
  | "invalidated";

export interface PlanePoint {
  x: number;
  y: number;
}

export interface ReferenceMapRecord {
  id: string;
  name: string;
  kind: "synthetic" | "uploaded";
  width: number;
  height: number;
  revision: string;
  surveyed: false;
  geographic: false;
  disclaimer: string;
}

export interface CorrespondencePoint {
  id: string;
  image: PlanePoint;
  map: PlanePoint;
  role: "fit" | "validation";
}

export interface Residual {
  id: string;
  role: "fit" | "validation";
  errorPx: number | null;
  inlier: boolean | null;
  projectedX: number | null;
  projectedY: number | null;
}

export interface HomographySession {
  uploadId: string;
  referenceMapId: string | null;
  state: CalibrationState;
  stateReason: string;
  revision: number;
  verifiedRevision: number | null;
  projectionEnabled: boolean;
  points: CorrespondencePoint[];
  matrix: number[][] | null;
  diagnostics: {
    inlierCount: number;
    inlierRatio: number | null;
    rmsReprojectionPx: number | null;
    maxReprojectionPx: number | null;
    validationMaxPx: number | null;
    conditionNumber: number | null;
    distributionOk: boolean;
    stable: boolean;
    blocksVerification: string[];
    residuals: Residual[];
  } | null;
  overrides: { id: string; trackId: string; frameIndex: number | null; reason: string; label: string }[];
  disclaimer: string;
  surveyed: false;
  geographic: false;
  source: "homography";
}

export interface ProjectedObservation {
  analysisId: string;
  trackId: string;
  frameIndex: number;
  timestampSec: number;
  source: string;
  cameraPoint: PlanePoint;
  mapPoint: PlanePoint | null;
  calibrationRevision: number | null;
  projectionStatus: "projected" | "unavailable";
  unavailableReason: string | null;
  eligibility: string;
  surveyed: false;
  geographic: false;
}

export interface ProjectionStatusReport {
  state: CalibrationState;
  compatible: boolean;
  projectedCount: number;
  unavailableCount: number;
  reason: string;
  projectionEnabled: boolean;
  surveyed: false;
  geographic: false;
  source: "homography";
}

export function pairNumber(points: CorrespondencePoint[], id: string): number {
  const index = points.findIndex((point) => point.id === id);
  return index < 0 ? 0 : index + 1;
}

export function referenceLayout(
  containerWidth: number,
  containerHeight: number,
  mapWidth: number,
  mapHeight: number,
): Letterbox {
  return letterbox(containerWidth, containerHeight, mapWidth, mapHeight);
}

export function roundTripNormalized(point: NormPoint, layout: Letterbox): NormPoint | null {
  const display = mapNormalized(point, layout);
  if (!display) return null;
  return displayToNormalized(display.x, display.y, layout);
}

export function calibrationTestPoints(residuals: Residual[]): { id: string; point: PlanePoint }[] {
  return residuals.flatMap((item) => {
    if (item.projectedX == null || item.projectedY == null) return [];
    if (!Number.isFinite(item.projectedX) || !Number.isFinite(item.projectedY)) return [];
    if (item.projectedX < 0 || item.projectedY < 0 || item.projectedX > 1 || item.projectedY > 1) return [];
    return [{ id: item.id, point: { x: item.projectedX, y: item.projectedY } }];
  });
}

export interface RealMarker {
  trackId: string;
  source: string;
  projectionStatus: string;
  mapPoint: PlanePoint | null;
  eligibility?: string;
}

export function realMapMarkers(observations: RealMarker[]): RealMarker[] {
  return observations.filter(
    (item) =>
      item.source === "homography" &&
      item.projectionStatus === "projected" &&
      item.eligibility === "manual-ground-contact" &&
      item.mapPoint != null &&
      Number.isFinite(item.mapPoint.x) &&
      Number.isFinite(item.mapPoint.y) &&
      item.mapPoint.x >= 0 &&
      item.mapPoint.y >= 0 &&
      item.mapPoint.x <= 1 &&
      item.mapPoint.y <= 1,
  );
}

export function harborfieldAircraft<T extends { id: string }>(aircraft: T[]): T[] {
  return aircraft.filter((item) => {
    const source = "source" in item ? (item as { source?: string }).source : undefined;
    return source !== "homography";
  });
}

export function surfacesStaySeparate(aircraft: { id: string }[], observations: RealMarker[]): boolean {
  const scripted = new Set(harborfieldAircraft(aircraft).map((item) => item.id));
  return realMapMarkers(observations).every((item) => !scripted.has(item.trackId));
}
