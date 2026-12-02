import { describe, expect, it } from "vitest";
import { mapNormalized } from "./zones.ts";
import {
  calibrationTestPoints,
  harborfieldAircraft,
  pairNumber,
  realMapMarkers,
  referenceLayout,
  roundTripNormalized,
  surfacesStaySeparate,
  type CorrespondencePoint,
} from "./homography.ts";

const point = { x: 60 / 640, y: 50 / 480 };

describe("reference map correspondence", () => {
  it("keeps normalized coordinates when the map is resized and letterboxed", () => {
    const wide = referenceLayout(1600, 900, 640, 480);
    const narrow = referenceLayout(800, 500, 640, 480);
    expect(mapNormalized(point, wide)).toEqual({ x: 312.5, y: 93.75 });
    const wideTrip = roundTripNormalized(point, wide);
    const narrowTrip = roundTripNormalized(point, narrow);
    expect(wideTrip?.x).toBeCloseTo(point.x, 8);
    expect(wideTrip?.y).toBeCloseTo(point.y, 8);
    expect(narrowTrip?.x).toBeCloseTo(point.x, 8);
    expect(narrowTrip?.y).toBeCloseTo(point.y, 8);
    expect(mapNormalized(point, wide)).not.toEqual(mapNormalized(point, narrow));
  });

  it("numbers the same pair on the camera and the reference map", () => {
    const pairs: CorrespondencePoint[] = [
      { id: "a", image: { x: 0.1, y: 0.2 }, map: { x: 0.3, y: 0.4 }, role: "fit" },
      { id: "b", image: { x: 0.5, y: 0.6 }, map: { x: 0.7, y: 0.8 }, role: "validation" },
    ];
    expect(pairNumber(pairs, "a")).toBe(1);
    expect(pairNumber(pairs, "b")).toBe(2);
    const second = pairs[pairNumber(pairs, "b") - 1];
    expect(second?.image).toEqual({ x: 0.5, y: 0.6 });
    expect(second?.map).toEqual({ x: 0.7, y: 0.8 });
  });

  it("drops test points that fall outside the reference image", () => {
    expect(
      calibrationTestPoints([
        { id: "inside", role: "fit", errorPx: 0.2, inlier: true, projectedX: 0.25, projectedY: 0.5 },
        { id: "outside", role: "fit", errorPx: 40, inlier: false, projectedX: 1.4, projectedY: 0.2 },
      ]),
    ).toEqual([{ id: "inside", point: { x: 0.25, y: 0.5 } }]);
  });
});

describe("simulation isolation", () => {
  it("keeps scripted Harborfield aircraft off the real map", () => {
    const aircraft = [{ id: "AC1" }, { id: "AC2" }];
    const projections = [
      {
        trackId: "6",
        source: "homography",
        projectionStatus: "projected",
        eligibility: "manual-ground-contact",
        mapPoint: { x: 0.2, y: 0.3 },
      },
      {
        trackId: "9",
        source: "homography",
        projectionStatus: "unavailable",
        eligibility: "unavailable",
        mapPoint: null,
      },
      {
        trackId: "AC1",
        source: "simulation",
        projectionStatus: "projected",
        eligibility: "manual-ground-contact",
        mapPoint: { x: 0.1, y: 0.1 },
      },
    ];
    expect(harborfieldAircraft(aircraft).map((item) => item.id)).toEqual(["AC1", "AC2"]);
    expect(realMapMarkers(projections).map((item) => item.trackId)).toEqual(["6"]);
    expect(surfacesStaySeparate(aircraft, projections)).toBe(true);
  });
});
