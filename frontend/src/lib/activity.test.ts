import { describe, expect, it } from "vitest";
import { activityPresentation, classifierEvents, currentActivity, simulationEventsStayScripted, type ActivityEvent, type ActivityInterval } from "./activity.ts";

const interval = (start: number, end: number, activity: ActivityInterval["activity"]): ActivityInterval => ({
  analysisId: "job",
  trackId: "6",
  startTimestampSec: start,
  endTimestampSec: end,
  activity,
  evidenceScore: 0.8,
  evidenceKind: "evidence-score",
  evidence: ["Image motion continues in one direction."],
  warnings: ["Image speed is not converted to knots or meters per second."],
  status: "confirmed",
  source: "activity-classifier",
  classifierVersion: "temporal-rules-1",
  groundContactEvidence: "supporting",
  trail: [
    { timestampSec: start, x: 0.2, y: 0.4 },
    { timestampSec: end, x: 0.5, y: 0.4 },
  ],
});

describe("real activity timeline", () => {
  it("selects the classifier interval that contains the video clock", () => {
    const rows = [interval(0, 2, "parked"), interval(2, 4, "taxiing")];
    expect(currentActivity(rows, 1.2)?.activity).toBe("parked");
    expect(currentActivity(rows, 3)?.activity).toBe("taxiing");
    expect(currentActivity(rows, 3, "9")).toBeNull();
    expect(currentActivity(rows, 8)).toBeNull();
    expect(rows[1]?.trail[0]?.x).toBe(0.2);
  });

  it("keeps classifier events out of the scripted list", () => {
    const scripted = [
      { id: "sim-1", source: "simulation", title: "Simulated taxi" },
      { id: "bad", source: "activity-classifier", title: "Should not appear" },
    ];
    expect(simulationEventsStayScripted(scripted).map((event) => event.id)).toEqual(["sim-1"]);
    const events: ActivityEvent[] = [
      {
        analysisId: "job",
        trackId: "6",
        eventType: "TAXIING_OBSERVED",
        timestampSec: 2,
        endTimestampSec: 4,
        activity: "taxiing",
        status: "confirmed",
        evidence: [],
        warnings: [],
        source: "activity-classifier",
        classifierVersion: "temporal-rules-1",
        countsAsOperation: false,
      },
    ];
    expect(classifierEvents(events)).toHaveLength(1);
    expect(classifierEvents(events)[0]?.source).toBe("activity-classifier");
  });

  it("keeps recognized, unknown, failed, and not-yet-computed activity states apart", () => {
    expect(activityPresentation({ jobStatus: null, loadError: null, activities: [], classifierVersion: null }).state).toBe("not_computed");
    expect(activityPresentation({ jobStatus: "completed", loadError: "Activity processing failed: camera read", activities: [], classifierVersion: null }).state).toBe("failed");
    expect(activityPresentation({ jobStatus: "completed", loadError: null, activities: [interval(0, 2, "unknown")], classifierVersion: "scene-intelligence-1.1" }).headline).toBe("Activity completed with UNKNOWN");
    expect(activityPresentation({ jobStatus: "completed", loadError: null, activities: [interval(0, 2, "landing")], classifierVersion: "scene-intelligence-1.1" }).state).toBe("recognized");
  });
});
