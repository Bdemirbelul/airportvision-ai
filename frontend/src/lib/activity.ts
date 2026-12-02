export type ActivityName = "parked" | "taxiing" | "takeoff" | "landing" | "unknown";
export type ActivityStatus = "provisional" | "confirmed" | "unknown";

export interface ActivityInterval {
  analysisId: string;
  trackId: string;
  startTimestampSec: number;
  endTimestampSec: number;
  activity: ActivityName;
  evidenceScore: number;
  evidenceKind: "evidence-score";
  evidence: string[];
  warnings: string[];
  status: ActivityStatus;
  source: "activity-classifier";
  classifierVersion: string;
  groundContactEvidence: "supporting" | "insufficient";
  trail: { timestampSec: number; x: number; y: number }[];
  reliability?: number | null;
  unknownReason?: string | null;
  motionFeatures?: string[];
  cameraMotionStatus?: "unavailable" | "estimated" | "invalid" | null;
  metricSpeedMps?: null;
}

export interface ActivityEvent {
  analysisId: string;
  trackId: string;
  eventType: string;
  timestampSec: number;
  endTimestampSec: number;
  activity: ActivityName;
  status: ActivityStatus;
  evidence: string[];
  warnings: string[];
  source: "activity-classifier";
  classifierVersion: string;
  countsAsOperation: false;
}

export type ActivityViewState = "not_computed" | "recognized" | "unknown" | "failed";

export function activityPresentation(input: {
  jobStatus: string | null;
  loadError: string | null;
  activities: ActivityInterval[];
  classifierVersion: string | null;
}): { state: ActivityViewState; headline: string } {
  if (input.loadError) return { state: "failed", headline: "Activity processing failed" };
  const settled = input.jobStatus === "running" || input.jobStatus === "completed";
  if (!settled) return { state: "not_computed", headline: "Activity has not been computed" };
  if (input.jobStatus === "running" && input.activities.length === 0 && !input.classifierVersion) {
    return { state: "not_computed", headline: "Activity has not been computed" };
  }
  if (!input.activities.some((item) => item.activity !== "unknown")) {
    return { state: "unknown", headline: "Activity completed with UNKNOWN" };
  }
  return { state: "recognized", headline: "Activity completed" };
}

export function currentActivity(intervals: ActivityInterval[], time: number, trackId?: string): ActivityInterval | null {
  const matches = intervals.filter(
    (item) =>
      item.source === "activity-classifier" &&
      (trackId === undefined || item.trackId === trackId) &&
      item.startTimestampSec <= time &&
      time <= item.endTimestampSec,
  );
  return matches[0] ?? null;
}

export function classifierEvents(events: ActivityEvent[]): ActivityEvent[] {
  return events.filter((event) => event.source === "activity-classifier" && event.countsAsOperation === false);
}

export function simulationEventsStayScripted<T extends { source: string }>(events: T[]): T[] {
  return events.filter((event) => event.source === "simulation");
}
