import { describe, expect, it } from "vitest";
import { classCompleteness, cycleClass, nextSequenceIndex, reviewExportBlocker, type ClassFrame } from "./classReview.ts";

describe("18-class editor rules", () => {
  it("cycles official classes and skips to another sequence", () => {
    expect(cycleClass("aircraft", 1)).toBe("tug");
    expect(cycleClass("tank-hose", 1)).toBe("aircraft");
    expect(nextSequenceIndex([{ sequenceId: "a" }, { sequenceId: "a" }, { sequenceId: "b" }], 0)).toBe(2);
  });

  it("refuses a practice canvas and an unverified box", () => {
    const practice: ClassFrame = {
      id: "practice",
      sequenceId: "practice",
      imageUrl: "",
      width: 10,
      height: 10,
      status: "verified",
      annotatorId: "reviewer",
      boxes: [],
      history: [],
      practice: true,
    };
    expect(reviewExportBlocker(practice)).toContain("practice");
    const pending: ClassFrame = { ...practice, practice: false, id: "real", boxes: [{ id: "b", className: "cone", origin: "detector", verified: false, cx: 0.5, cy: 0.5, width: 0.1, height: 0.1 }] };
    expect(reviewExportBlocker(pending)).toContain("not ground truth");
    expect(classCompleteness(pending.boxes, ["cone"]).cone).toBe("partial");
  });
});
