import { describe, expect, it } from "vitest";
import { annotationShortcut, benchmarkCoverage, boundaryStyle, labelReady, nextRate, orderedInterval, resumeFields, stepFrame, type StoredLabel } from "./annotation.ts";
import { COMMONS_MIG, registrationPending } from "./commonsClip.ts";

describe("annotation controls", () => {
  it("steps one frame and keeps an interval ordered", () => {
    expect(stepFrame(1, 30, 1, 10)).toBeCloseTo(1 + 1 / 30);
    expect(stepFrame(0, 30, -1, 10)).toBe(0);
    expect(orderedInterval(2, 1)).toBeNull();
    expect(orderedInterval(1, 2)).toEqual({ start: 1, end: 2 });
  });

  it("maps review keys without treating a tracker id as an identity", () => {
    expect(annotationShortcut("[")).toBe("mark-in");
    expect(annotationShortcut("]")).toBe("mark-out");
    expect(annotationShortcut(",")).toBe("step-back");
    expect(annotationShortcut(".")).toBe("step-forward");
    expect(nextRate(1, "faster")).toBe(2);
    expect(boundaryStyle(0, 1, 10)?.left).toBe("0%");
  });

  it("keeps the Commons license separate from the file title", () => {
    expect(COMMONS_MIG.license).toContain("GODL-India");
    expect(COMMONS_MIG.license.includes("MiG")).toBe(false);
    expect(COMMONS_MIG.provenance.length).toBeLessThanOrEqual(300);
    expect(COMMONS_MIG.license.length).toBeLessThanOrEqual(200);
    expect(registrationPending("", "")).toContain("Registration pending");
    expect(registrationPending(COMMONS_MIG.provenance, COMMONS_MIG.license)).toBeNull();
  });

  it("reloads a stored label without filling it from a prediction", () => {
    const stored: StoredLabel = {
      id: "label-1",
      videoId: "mig29k-vikrant-r11",
      activity: "landing",
      startTimestampSec: 1.2,
      endTimestampSec: 4.5,
      trackId: "6",
      aircraftIdentity: "visible airframe",
      annotatorId: "reviewer",
      notes: "gear down over the deck",
      license: COMMONS_MIG.license,
      aircraftVisible: true,
      transitionReviewed: true,
      expectedZone: "runway",
    };
    const draft = resumeFields(stored);
    expect(draft.activity).toBe("landing");
    expect(draft.annotator).toBe("reviewer");
    expect(draft.notes).toBe("gear down over the deck");
    expect(draft.reviewed).toBe(true);
    expect(draft.trackId).toBe("6");
    expect(draft.identity).toBe("visible airframe");
    expect(draft.expectedZone).toBe("runway");
    expect(labelReady("", COMMONS_MIG.license, 0, 1)).toContain("annotator");
    expect(labelReady("reviewer", COMMONS_MIG.license, 2, 1)).toContain("end");
    expect(labelReady("reviewer", COMMONS_MIG.license, 1, 2)).toBeNull();
    expect(benchmarkCoverage(1, 0)).toContain("No second recording");
    expect(benchmarkCoverage(2, 0)).toContain("2 recordings are registered");
  });
});