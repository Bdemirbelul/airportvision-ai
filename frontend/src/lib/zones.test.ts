import { describe, expect, it } from "vitest";
import { letterbox } from "./detectionOverlay.ts";
import { visibleTracks, type TrackObservation } from "./detectionOverlay.ts";
import {
  applyZoneEdit,
  displayToNormalized,
  mapNormalized,
  polygonAttribute,
  validatePolygon,
  zoneLabel,
  zoneOverlayEnabled,
  type EditorState,
} from "./zones.ts";

const square = [
  { x: 0.1, y: 0.1 },
  { x: 0.9, y: 0.1 },
  { x: 0.9, y: 0.9 },
  { x: 0.1, y: 0.9 },
];

const empty: EditorState = { zones: [], draft: [], drawing: false, selectedId: null };

describe("camera zones", () => {
  it("maps normalized vertices through the same letterbox as detector boxes", () => {
    const layout = letterbox(1600, 900, 640, 480);
    expect(mapNormalized({ x: 60 / 640, y: 50 / 480 }, layout)).toEqual({ x: 312.5, y: 93.75 });
    expect(displayToNormalized(312.5, 93.75, layout)).toEqual({ x: 60 / 640, y: 50 / 480 });
    expect(displayToNormalized(20, 20, layout)).toBeNull();
    const drawn = polygonAttribute(square, layout);
    expect(drawn.startsWith("320,90")).toBe(true);
    expect(zoneOverlayEnabled("simulation")).toBe(false);
    expect(zoneOverlayEnabled("detector")).toBe(false);
    expect(zoneOverlayEnabled("tracks")).toBe(false);
    expect(zoneOverlayEnabled("zones")).toBe(true);
  });

  it("rejects a self-crossing polygon and keeps a valid edit", () => {
    expect(validatePolygon(square)).toBeNull();
    expect(validatePolygon([{ x: 0, y: 0 }, { x: 1, y: 1 }, { x: 0, y: 1 }, { x: 1, y: 0 }])).toMatch(/crosses itself/);
    let state = empty;
    for (const point of square) {
      state = applyZoneEdit(state, { type: "add", point }).state;
    }
    const finished = applyZoneEdit(state, { type: "finish", id: "runway", name: "Runway 09", zoneType: "RUNWAY" });
    expect(finished.error).toBeNull();
    expect(finished.state.zones[0]?.name).toBe("Runway 09");
    const hidden = applyZoneEdit(finished.state, { type: "visible", id: "runway" });
    expect(hidden.state.zones[0]?.visible).toBe(false);
    const moved = applyZoneEdit(finished.state, { type: "move", zoneId: "runway", index: 0, point: { x: 0.9, y: 0.9 } });
    expect(moved.error).toMatch(/distinct|crosses|small/);
    expect(moved.state.zones[0]?.vertices[0]).toEqual(square[0]);
    const renamed = applyZoneEdit(finished.state, { type: "rename", id: "runway", name: "Runway 27" });
    expect(renamed.state.zones[0]?.name).toBe("Runway 27");
    const removed = applyZoneEdit(renamed.state, { type: "delete", id: "runway" });
    expect(removed.state.zones).toEqual([]);
  });

  it("does not label simulated playback and ignores a different track id", () => {
    const track: TrackObservation = {
      trackId: "6",
      frameIndex: 2,
      timestampSec: 0.2,
      bbox: { x1: 1, y1: 1, x2: 4, y2: 4 },
      confidence: 0.5,
      className: "airplane",
      source: "tracker",
    };
    expect(visibleTracks("simulation", [track], 0.2, 0.5)).toEqual([]);
    expect(visibleTracks("zones", [track], 0.2, 0.5)).toEqual([track]);
    expect(
      zoneLabel(
        [
          {
            trackId: "6",
            frameIndex: 2,
            timestampSec: 0.2,
            anchorX: 0.5,
            anchorY: 0.5,
            zoneId: "runway",
            zoneName: "Runway 09",
            zoneType: "RUNWAY",
            motion: "moving",
            source: "camera-zone",
          },
        ],
        "9",
        2,
      ),
    ).toBeNull();
    expect(zoneLabel([{ trackId: "6", frameIndex: 2, timestampSec: 0.2, anchorX: 0.5, anchorY: 0.5, zoneId: "runway", zoneName: "Runway 09", zoneType: "RUNWAY", motion: "moving", source: "camera-zone" }], "6", 2)).toBe(
      "Runway 09",
    );
  });
});
