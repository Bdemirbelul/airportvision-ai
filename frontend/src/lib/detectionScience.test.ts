import { describe, expect, it } from "vitest";
import { evaluationHeadline, metricText } from "./detectionScience.ts";

describe("detection science display", () => {
  it("does not replace a missing metric with a number", () => {
    expect(metricText(null)).toBe("unavailable");
    expect(evaluationHeadline({
      status: "blocked",
      frames: 24,
      approved: 0,
      remaining: 24,
      metrics: null,
    }, null)).toContain("Accuracy is unavailable");
  });
});
