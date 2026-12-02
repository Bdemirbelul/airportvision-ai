import { describe, expect, it } from "vitest";
import { clocksAfterSeek, switchAnalysis } from "./clocks.ts";
import { accuracyHeadline, annotationsStayIndependent, importKeepsPredictionsOut, milestoneText } from "./evaluation.ts";
import { simulationEventsStayScripted } from "./activity.ts";

describe("real analysis clocks", () => {
  it("keeps the scenario clock when the video is seeked during review", () => {
    const clocks = { scenarioTime: 12, videoTime: 4 };
    expect(clocksAfterSeek(clocks, 7.5, "video", false)).toEqual({ scenarioTime: 12, videoTime: 7.5 });
    expect(clocksAfterSeek(clocks, 7.5, "scenario", false)).toEqual({ scenarioTime: 7.5, videoTime: 4 });
  });

  it("moves both clocks only while the simulation view is coupled", () => {
    const clocks = { scenarioTime: 2, videoTime: 2 };
    expect(clocksAfterSeek(clocks, 9, "video", true)).toEqual({ scenarioTime: 9, videoTime: 9 });
  });

  it("switches the active analysis without merging tracks", () => {
    expect(switchAnalysis("job-a", "job-b")).toEqual({ activeId: "job-b", previousId: "job-a", mergedTracks: false });
  });
});

describe("evaluation display", () => {
  it("states that accuracy is not established when labels are missing", () => {
    expect(accuracyHeadline(false, 0)).toBe("Accuracy not established");
    expect(accuracyHeadline(false, 3)).toBe("Accuracy not established");
    expect(annotationsStayIndependent({ source: "human", includesPredictions: false })).toBe(true);
    expect(annotationsStayIndependent({ source: "activity-classifier", includesPredictions: false })).toBe(false);
    expect(simulationEventsStayScripted([{ source: "simulation" }, { source: "activity-classifier" }])).toHaveLength(1);
    expect(milestoneText(0, 0, false)).toContain("Accuracy not established");
    expect(milestoneText(20, 2, true)).toContain("not a claim of statistical significance");
    expect(importKeepsPredictionsOut({ predictionsWritten: false })).toBe(true);
  });
});
