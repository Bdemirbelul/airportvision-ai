export interface ClassScore {
  support: number;
  precision: number | null;
  recall: number | null;
  f1: number | null;
}

export function accuracyHeadline(established: boolean, labelCount: number): string {
  if (!established || labelCount === 0) return "Accuracy not established";
  return "Labeled evaluation";
}

export function annotationsStayIndependent(record: { source: string; includesPredictions: boolean }): boolean {
  return record.source === "human" && record.includesPredictions === false;
}

export function formatMetric(value: number | null): string {
  return value == null ? "n/a" : value.toFixed(2);
}

export function milestoneText(independentLabels: number, sessions: number, milestoneMet: boolean): string {
  if (milestoneMet) return "Coverage milestone met. This is not a claim of statistical significance.";
  return `Annotation queue open. ${independentLabels} independent labels across ${sessions} recording sessions. Accuracy not established.`;
}

export function importKeepsPredictionsOut(ledger: { predictionsWritten: boolean }): boolean {
  return ledger.predictionsWritten === false;
}
