import { describe, expect, it } from "vitest";
import { DEFAULT_DETECTOR, YOLO11M_EXPERIMENT, detectorFromRuntime, validateDetectorConfig, type DetectorConfig } from "./detectorConfig.ts";

describe("detector configuration", () => {
  it("keeps an offline fallback and copies the resolved server runtime into the manual form", () => {
    expect(DEFAULT_DETECTOR.weights).toBe("yolo11n.pt");
    expect(DEFAULT_DETECTOR.imageSize).toBe(640);
    expect(YOLO11M_EXPERIMENT.weights).toBe("yolo11m.pt");
    expect(validateDetectorConfig(DEFAULT_DETECTOR)).toBeNull();
    expect(validateDetectorConfig({ ...DEFAULT_DETECTOR, confidence: 0.15 })).toBeNull();
    expect(validateDetectorConfig({ ...DEFAULT_DETECTOR, confidence: 0.5 })).toBeNull();
    expect(
      detectorFromRuntime({
        detectionModel: "yolo11m.pt",
        imageSize: 960,
        confidence: 0.2,
        tracker: "bytetrack",
        tilingPolicy: "off",
        analysisMode: "combined",
        segmentationStride: 4,
      }),
    ).toEqual({
      weights: "yolo11m.pt",
      imageSize: 960,
      confidence: 0.2,
      tracker: "bytetrack",
      categories: ["aircraft"],
      tiling: "off",
      analysisMode: "combined",
      segmentationStride: 4,
    });
    expect(detectorFromRuntime({
      detectionModel: "yolo11m.pt",
      imageSize: 960,
      confidence: 0.05,
      tracker: "bytetrack",
      tilingPolicy: "off",
      analysisMode: "combined",
      segmentationStride: 4,
    })).toMatch(/0\.15/);
  });

  it("rejects models, sizes, confidence, and trackers outside the controlled set", () => {
    const wrongModel = { ...DEFAULT_DETECTOR, weights: "yolo11x.pt" } as DetectorConfig;
    const wrongSize = { ...DEFAULT_DETECTOR, imageSize: 512 } as DetectorConfig;
    expect(validateDetectorConfig(wrongModel)).toMatch(/YOLO11n/);
    expect(validateDetectorConfig(wrongSize)).toMatch(/640 or 960/);
    expect(validateDetectorConfig({ ...DEFAULT_DETECTOR, confidence: 0.14 })).toMatch(/0\.15/);
    expect(validateDetectorConfig({ ...DEFAULT_DETECTOR, confidence: 0.51 })).toMatch(/0\.50/);
    expect(validateDetectorConfig({ ...DEFAULT_DETECTOR, tracker: "botsort" } as DetectorConfig)).toMatch(/ByteTrack/);
  });
});
