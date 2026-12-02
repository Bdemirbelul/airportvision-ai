import { describe, expect, it } from "vitest";
import { DEFAULT_SCENE_LAYERS, filteredDetections, filteredTracks } from "./sceneLayers.ts";
import { sceneInventory } from "./sceneInventory.ts";

const box = { x1: 1, y1: 1, x2: 8, y2: 8 };

function detection(className: string) {
  return { frameIndex: 0, timestampSec: 0, className, classId: 0, confidence: 0.5, bbox: box };
}

function track(trackId: string, className: string, timestampSec: number) {
  return { frameIndex: 0, timestampSec, trackId, className, confidence: 0.4 + timestampSec / 10, bbox: box };
}

describe("scene layers", () => {
  it("keeps the aircraft overlay independent of vehicles and people", () => {
    const items = [detection("airplane"), detection("car"), detection("person")];
    expect(filteredDetections(items, DEFAULT_SCENE_LAYERS, true).map((item) => item.className)).toEqual(["airplane"]);
    expect(filteredDetections(items, { ...DEFAULT_SCENE_LAYERS, groundVehicles: true, people: true }, true)).toHaveLength(3);
    expect(filteredDetections(items, DEFAULT_SCENE_LAYERS, false)).toHaveLength(3);
  });

  it("hides a track when its category switch is off", () => {
    const tracks = [track("1", "airplane", 1), track("2", "truck", 1)];
    expect(filteredTracks(tracks, DEFAULT_SCENE_LAYERS, true).map((item) => item.trackId)).toEqual(["1"]);
  });
});

describe("scene inventory", () => {
  it("names an operator zone and leaves an unassigned track unknown", () => {
    const rows = sceneInventory(
      [track("1", "airplane", 1), track("1", "airplane", 2), track("4", "car", 3)],
      [{ trackId: "1", zoneName: "Taxiway A", source: "camera-zone", timestampSec: 2 }],
    );
    expect(rows).toHaveLength(2);
    expect(rows[0]).toMatchObject({
      trackId: "1",
      category: "aircraft",
      regionName: "Taxiway A",
      regionSource: "camera-zone",
      physicalCountVerified: false,
    });
    expect(rows[1]).toMatchObject({ trackId: "4", regionName: "region unknown", regionSource: "unassigned" });
    expect(rows.length).not.toBe(1);
  });
});
