import { describe, expect, it } from "vitest";
import {
  clientToImage,
  detectionShortcut,
  hitCorner,
  hitTest,
  moveNormBox,
  nextZoom,
  overlapPairs,
  pixelsToYolo,
  resizeFromCorner,
  duplicateDropIndexes,
  sameBoxes,
  smallBoxCount,
  yoloToPixels,
} from "./detectionBoxes.ts";

const image = { width: 200, height: 100 };

describe("detection box coordinates", () => {
  it("keeps normalized boxes aligned when the viewport changes", () => {
    const box = { cx: 0.5, cy: 0.5, width: 0.5, height: 0.4 };
    const wide = clientToImage(150, 40, { left: 0, top: 0, width: 400, height: 200 }, image.width, image.height);
    const narrow = clientToImage(75, 20, { left: 10, top: 5, width: 200, height: 100 }, image.width, image.height);
    expect(wide).toEqual({ x: 75, y: 20 });
    expect(narrow).toEqual({ x: 65, y: 15 });
    const pixels = yoloToPixels(box, image.width, image.height);
    expect(pixels).toEqual({ x: 50, y: 30, w: 100, h: 40 });
    expect(pixelsToYolo(pixels, image.width, image.height)).toEqual(box);
    const larger = yoloToPixels(box, 400, 200);
    expect(larger).toEqual({ x: 100, y: 60, w: 200, h: 80 });
    expect(pixelsToYolo(larger, 400, 200)).toEqual(box);
  });

  it("moves, resizes, and rejects a box that leaves the frame", () => {
    const box = { cx: 0.5, cy: 0.5, width: 0.2, height: 0.2 };
    expect(moveNormBox(box, 0.6, 0)).toEqual({ cx: 0.9, cy: 0.5, width: 0.2, height: 0.2 });
    const grown = resizeFromCorner(box, "se", 180, 90, image.width, image.height);
    expect(grown?.cx).toBeGreaterThan(box.cx);
    expect(grown && grown.cx + grown.width / 2).toBeLessThanOrEqual(1);
    expect(pixelsToYolo({ x: 0, y: 0, w: 1, h: 1 }, image.width, image.height)).toBeNull();
    expect(clientToImage(-20, 10, { left: 0, top: 0, width: 100, height: 50 }, image.width, image.height)).toBeNull();
  });

  it("selects the smaller overlapping box and flags small aircraft", () => {
    const large = { id: "large", cx: 0.5, cy: 0.5, width: 0.8, height: 0.8 };
    const small = { id: "small", cx: 0.5, cy: 0.5, width: 0.04, height: 0.04 };
    expect(hitTest([large, small], 100, 50, image.width, image.height)).toBe("small");
    expect(hitCorner(large, 20, 10, image.width, image.height, 6)).toBe("nw");
    expect(overlapPairs([large, small])).toBe(1);
    expect(smallBoxCount([small, large])).toBe(1);
    expect(sameBoxes([large], [{ ...large }])).toBe(true);
    expect(sameBoxes([large], [small])).toBe(false);
  });

  it("maps studio shortcuts and zoom steps", () => {
    expect(detectionShortcut("ArrowRight", false)).toBe("next");
    expect(detectionShortcut(",", false)).toBe("previous");
    expect(detectionShortcut("s", false)).toBe("save");
    expect(detectionShortcut("Delete", false)).toBe("delete");
    expect(detectionShortcut("+", false)).toBe("zoom-in");
    expect(detectionShortcut("0", false)).toBe("zoom-reset");
    expect(detectionShortcut("e", false)).toBe("verified-empty");
    expect(detectionShortcut("r", false)).toBe("needs-review");
    expect(detectionShortcut("u", false)).toBe("next-unreviewed");
    expect(nextZoom(1, "in")).toBe(1.5);
    expect(nextZoom(1, "out")).toBe(0.75);
    expect(nextZoom(2, "reset")).toBe(1);
  });

  it("marks a later copy as a duplicate and keeps the first box", () => {
    const boxes = [
      { cx: 0.5, cy: 0.5, width: 0.2, height: 0.2 },
      { cx: 0.5, cy: 0.5, width: 0.2, height: 0.2 },
    ];
    expect(duplicateDropIndexes(boxes, 200, 100)).toEqual([1]);
  });
});
