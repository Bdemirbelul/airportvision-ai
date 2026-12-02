export interface FailureCategory {
  id: string;
  count: number | null;
  status: string;
  reason: string;
}

export interface DetectionEvaluationStatus {
  datasetId?: string;
  status: string;
  frames: number;
  approved: number;
  remaining: number;
  unverifiedPrelabels?: number;
  metrics: null | {
    precision: number | null;
    recall: number | null;
    f1: number | null;
    ap50: number | null;
    ap75: number | null;
    map50To95: number | null;
  };
  productionEvidence?: boolean;
  airportVisionNet?: string;
  researchBaseline?: string;
  activeModel?: string;
  failureCategories?: FailureCategory[];
  note?: string;
}

export interface BaselineStatus {
  baselineId: string;
  customTrained: boolean;
  identityMatchesFrozenRecord: boolean;
  configuration: { weights: string; imageSize: number; confidence: number };
  note: string;
}

export function metricText(value: number | null | undefined): string {
  if (value === null || value === undefined) return "unavailable";
  return value.toFixed(3);
}

export function evaluationHeadline(report: DetectionEvaluationStatus | null, error: string | null): string {
  if (error) return error;
  if (!report) return "Detection evaluation has not loaded.";
  if (report.metrics == null) {
    return `${report.remaining} of ${report.frames} frames still need human approval. Accuracy is unavailable.`;
  }
  return `Diagnostic AP50 ${metricText(report.metrics.ap50)}. This is not production evidence.`;
}
