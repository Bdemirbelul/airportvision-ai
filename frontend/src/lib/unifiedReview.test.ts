import { describe, expect, it } from "vitest";
import { exportBlocker, OFFICIAL_DETECTION_CLASSES, preferDiverseFrames, reviewShortcut, suggestionIsProvisional } from "./unifiedReview.ts";

describe("18-class review", () => {
  it("keeps detector and quarantine suggestions provisional", () => {
    expect(OFFICIAL_DETECTION_CLASSES).toHaveLength(18);
    expect(suggestionIsProvisional("detector")).toBe(true);
    expect(suggestionIsProvisional("quarantine-proposal")).toBe(true);
    expect(suggestionIsProvisional("human")).toBe(false);
    expect(reviewShortcut("e")).toBe("empty");
    expect(reviewShortcut("n")).toBe("next-rare");
  });

  it("refuses to export an unverified suggestion as ground truth", () => {
    const blocker = exportBlocker({
      id: "frame-1",
      sequenceId: "turnaround:1",
      status: "verified",
      annotatorId: "reviewer",
      boxes: [{ className: "ramp-loader", origin: "quarantine-proposal", verified: false }],
    });
    expect(blocker).toContain("provisional");
    expect(exportBlocker({
      id: "frame-2",
      sequenceId: "turnaround:1",
      status: "verified-empty",
      annotatorId: "reviewer",
      boxes: [],
    })).toBeNull();
  });

  it("visits a new sequence before another frame of the same clip", () => {
    const ordered = preferDiverseFrames([
      { sequenceId: "a", rare: true, id: 1 },
      { sequenceId: "a", rare: true, id: 2 },
      { sequenceId: "b", rare: true, id: 3 },
    ]);
    expect(ordered.map((frame) => frame.id)).toEqual([1, 3, 2]);
  });
});
