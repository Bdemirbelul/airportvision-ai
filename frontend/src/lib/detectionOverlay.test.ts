import { describe, expect, it } from "vitest";
import {
  analysisProgressLabel,
  letterbox,
  mapBox,
  overlayBoxes,
  sampleTolerance,
  trackTrails,
  visibleDetections,
  visibleTracks,
  type TrackObservation,
} from "./detectionOverlay.ts";
import type { Detection } from "../types/pipeline.ts";

function detection(timestampSec: number, source: Detection["source"] = "detector"): Detection {
  return {
    frameIndex: Math.round(timestampSec * 10),
    timestampSec,
    bbox: { x1: 10, y1: 20, x2: 110, y2: 80 },
    confidence: 0.82,
    className: "airplane",
    source,
  };
}

describe("detection overlay", () => {
  it("letterboxes a 4:3 frame inside a 16:9 surface and keeps the box on the picture", () => {
    const layout = letterbox(1600, 900, 640, 480);
    expect(layout.scale).toBeCloseTo(1.875);
    expect(layout.offsetX).toBeCloseTo(200);
    expect(layout.offsetY).toBeCloseTo(0);
    const box = mapBox({ x1: 10, y1: 20, x2: 110, y2: 80 }, layout);
    expect(box).toEqual({ x: 218.75, y: 37.5, width: 187.5, height: 112.5 });
    const drawn = overlayBoxes([detection(0)], layout);
    expect(drawn[0]?.label).toBe("airplane 82%");
  });

  it("returns no overlay when the video size is unknown", () => {
    const layout = letterbox(1600, 900, 0, 0);
    expect(mapBox({ x1: 10, y1: 20, x2: 110, y2: 80 }, layout)).toBeNull();
    expect(overlayBoxes([detection(0)], layout)).toEqual([]);
  });

  it("describes queued, running, and failed analysis", () => {
    expect(analysisProgressLabel("queued", 0, 0, null)).toBe("Queued");
    expect(analysisProgressLabel("running", 0.4, 8, null)).toBe("Analyzing 40% · 8 frames inferred");
    expect(analysisProgressLabel("completed", 1, 20, null)).toBe("Analysis complete");
    expect(analysisProgressLabel("failed", 0.2, 3, "weights failed")).toBe("weights failed");
    expect(analysisProgressLabel("cancelled", 0.2, 3, "Analysis was cancelled.")).toBe("Analysis cancelled");
  });

  it("shows detector boxes only in detector mode and only near the sampled frame", () => {
    const detections = [detection(0), detection(0.5), detection(1, "simulation")];
    const tolerance = sampleTolerance(5, 10);
    expect(tolerance).toBeCloseTo(0.5);
    expect(visibleDetections("simulation", detections, 0, tolerance)).toEqual([]);
    expect(visibleDetections("detector", detections, 0.05, tolerance)).toEqual([detections[0]]);
    expect(visibleDetections("detector", detections, 0.5, tolerance).every((item) => item.source === "detector")).toBe(
      true,
    );
    expect(visibleDetections("detector", detections, 9, tolerance)).toEqual([]);
    expect(visibleDetections("detector", [], 0, tolerance)).toEqual([]);
    expect(visibleDetections("tracks", detections, 0, tolerance)).toEqual([]);
  });

  it("draws separate scaled trails and hides them from simulation and detector mode", () => {
    const layout = letterbox(1600, 900, 640, 480);
    const first: TrackObservation = {
      trackId: "1",
      frameIndex: 0,
      timestampSec: 0,
      bbox: { x1: 10, y1: 20, x2: 110, y2: 80 },
      confidence: 0.8,
      className: "airplane",
      source: "tracker",
      status: "new",
    };
    const second: TrackObservation = { ...first, frameIndex: 1, timestampSec: 0.1, status: "tracked" };
    const otherEarly: TrackObservation = {
      ...first,
      trackId: "2",
      frameIndex: 0,
      timestampSec: 0.05,
      bbox: { x1: 200, y1: 40, x2: 260, y2: 90 },
    };
    const other: TrackObservation = {
      ...otherEarly,
      frameIndex: 1,
      timestampSec: 0.1,
      bbox: { x1: 210, y1: 44, x2: 270, y2: 94 },
    };
    const distant: TrackObservation = { ...first, frameIndex: 40, timestampSec: 4, status: "tracked" };
    const tracks = [first, second, otherEarly, other, distant];
    expect(visibleTracks("simulation", tracks, 0, 0.5)).toEqual([]);
    expect(visibleTracks("detector", tracks, 0, 0.5)).toEqual([]);
    expect(visibleTracks("tracks", [first, second], 0.05, 0.5)).toEqual([first]);
    const trails = trackTrails("tracks", tracks, 0.1, 0.5, layout);
    const firstTrail = trails.find((trail) => trail.trackId === "1");
    const secondTrail = trails.find((trail) => trail.trackId === "2");
    expect(firstTrail?.points).toEqual([
      { x: 312.5, y: 93.75 },
      { x: 312.5, y: 93.75 },
    ]);
    expect(secondTrail?.points).toEqual([
      { x: 631.25, y: 121.875 },
      { x: 650, y: 129.375 },
    ]);
    expect(trackTrails("tracks", [first, distant], 4, 0.5, layout)).toEqual([]);
    expect(trackTrails("simulation", tracks, 4, 5, layout)).toEqual([]);
  });
});
