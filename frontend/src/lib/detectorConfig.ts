export const DETECTOR_MODELS = ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"] as const;
export const DETECTOR_SIZES = [640, 960] as const;

export type DetectorWeights = (typeof DETECTOR_MODELS)[number];
export type DetectorImageSize = (typeof DETECTOR_SIZES)[number];

export const SCENE_CATEGORIES = ["aircraft", "ground_vehicle", "person"] as const;
export const TILING_MODES = ["off", "2x2", "scheduled", "roi", "adaptive"] as const;

export type SceneCategory = (typeof SCENE_CATEGORIES)[number];
export type TilingMode = (typeof TILING_MODES)[number];
export type AnalysisMode = "detection" | "segmentation" | "combined";

export interface DetectorConfig {
  weights: DetectorWeights;
  imageSize: DetectorImageSize;
  confidence: number;
  tracker: "bytetrack";
  categories: SceneCategory[];
  tiling: TilingMode;
  analysisMode: AnalysisMode;
  segmentationStride: number;
}

export const DEFAULT_DETECTOR: DetectorConfig = {
  weights: "yolo11n.pt",
  imageSize: 640,
  confidence: 0.25,
  tracker: "bytetrack",
  categories: ["aircraft"],
  tiling: "off",
  analysisMode: "detection",
  segmentationStride: 4,
};

export interface RuntimeFormSource {
  detectionModel: string;
  imageSize: number;
  confidence: number;
  tracker: string;
  tilingPolicy: string;
  analysisMode: string;
  segmentationStride: number;
}

export function detectorFromRuntime(runtime: RuntimeFormSource): DetectorConfig | string {
  if (runtime.tracker !== "bytetrack") return "Server tracker is not ByteTrack.";
  if (!TILING_MODES.includes(runtime.tilingPolicy as TilingMode)) return "Server tiling policy is not available in the manual form.";
  const config: DetectorConfig = {
    weights: runtime.detectionModel as DetectorWeights,
    imageSize: runtime.imageSize as DetectorImageSize,
    confidence: runtime.confidence,
    tracker: "bytetrack",
    categories: ["aircraft"],
    tiling: runtime.tilingPolicy as TilingMode,
    analysisMode: runtime.analysisMode as AnalysisMode,
    segmentationStride: runtime.segmentationStride,
  };
  return validateDetectorConfig(config) ?? config;
}

export const YOLO11M_EXPERIMENT: DetectorConfig = {
  weights: "yolo11m.pt",
  imageSize: 960,
  confidence: 0.25,
  tracker: "bytetrack",
  categories: ["aircraft"],
  tiling: "off",
  analysisMode: "detection",
  segmentationStride: 4,
};

export function detectorLabel(weights: string): string {
  return weights.replace(/\.pt$/i, "").toUpperCase();
}

export function validateDetectorConfig(config: DetectorConfig): string | null {
  if (!DETECTOR_MODELS.includes(config.weights)) return "Model must be YOLO11n, YOLO11s, or YOLO11m.";
  if (!DETECTOR_SIZES.includes(config.imageSize)) return "Image size must be 640 or 960.";
  if (!Number.isFinite(config.confidence) || config.confidence < 0.15 || config.confidence > 0.5) {
    return "Confidence must be between 0.15 and 0.50.";
  }
  if (config.tracker !== "bytetrack") return "Tracker must be ByteTrack.";
  if (config.categories.length === 0 || config.categories.some((item) => !SCENE_CATEGORIES.includes(item))) {
    return "Select at least one supported category.";
  }
  if (!TILING_MODES.includes(config.tiling)) return "Tiling must be off, 2x2, scheduled, roi, or adaptive.";
  if (!["detection", "segmentation", "combined"].includes(config.analysisMode)) {
    return "Analysis mode must be detection, segmentation, or combined.";
  }
  if (!Number.isInteger(config.segmentationStride) || config.segmentationStride < 1 || config.segmentationStride > 60) {
    return "Segmentation stride must be from 1 to 60 frames.";
  }
  return null;
}
