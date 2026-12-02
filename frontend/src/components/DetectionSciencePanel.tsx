import { useEffect, useState } from "react";
import { apiUrl } from "../lib/api.ts";
import {
  evaluationHeadline,
  metricText,
  type BaselineStatus,
  type DetectionEvaluationStatus,
} from "../lib/detectionScience.ts";

interface Inventory {
  detectionDatasets: { id: string; images: number; approved: number; trainingUse: string | null; splits: Record<string, number> }[];
  aeroscapesImages: number;
  ontologyAmbiguous: number;
  downloadedThisRequest: boolean;
}

export function DetectionSciencePanel() {
  const [evaluation, setEvaluation] = useState<DetectionEvaluationStatus | null>(null);
  const [baseline, setBaseline] = useState<BaselineStatus | null>(null);
  const [inventory, setInventory] = useState<Inventory | null>(null);
  const [unified, setUnified] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const [evaluationResponse, baselineResponse, inventoryResponse, unifiedResponse] = await Promise.all([
          fetch(apiUrl("/api/research/detection-evaluation")),
          fetch(apiUrl("/api/research/baseline")),
          fetch(apiUrl("/api/research/dataset-inventory")),
          fetch(apiUrl("/api/research/unified-readiness")),
        ]);
        if (!evaluationResponse.ok || !baselineResponse.ok || !inventoryResponse.ok || !unifiedResponse.ok) {
          throw new Error("The research status could not be loaded.");
        }
        const [evaluationBody, baselineBody, inventoryBody, unifiedBody] = await Promise.all([
          evaluationResponse.json() as Promise<DetectionEvaluationStatus>,
          baselineResponse.json() as Promise<BaselineStatus>,
          inventoryResponse.json() as Promise<Inventory>,
          unifiedResponse.json() as Promise<Record<string, unknown>>,
        ]);
        if (!cancelled) {
          setEvaluation(evaluationBody);
          setBaseline(baselineBody);
          setInventory(inventoryBody);
          setUnified(unifiedBody);
        }
      } catch (caught) {
        if (!cancelled) setError(caught instanceof Error ? caught.message : "Research status failed.");
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="space-y-2 border border-line p-3 text-xs" data-testid="detection-science">
      <p className="font-semibold">Detection baseline</p>
      <p data-testid="science-headline">{evaluationHeadline(evaluation, error)}</p>
      <p>
        Active runtime detector remains the resolved production model. Research baseline{" "}
        {baseline ? `${baseline.baselineId} · ${baseline.configuration.weights} · ${baseline.configuration.imageSize}px · confidence ${baseline.configuration.confidence.toFixed(2)}` : "unavailable"}.
        Checkpoint match: {baseline ? (baseline.identityMatchesFrozenRecord ? "yes" : "no") : "unavailable"}. Custom-trained: {baseline?.customTrained ? "yes" : "no"}.
      </p>
      <p>
        AirportVisionNet {String(unified?.architectureStatus ?? "specified")} · {String(unified?.modelVersion ?? "unversioned")}. CUDA validated {String(unified?.cudaValidated ?? false)}. Micro-trained {String(unified?.microTrained ?? false)}. Fully trained {String(unified?.fullyTrained ?? false)}. Independently evaluated {String(unified?.independentlyEvaluated ?? false)}. Production approved {String(unified?.productionApproved ?? false)}. Recall-benchmark status {evaluation?.airportVisionNet ?? "not-trained"}.
      </p>
      <p>
        Ground truth {evaluation ? `${evaluation.approved} approved, ${evaluation.remaining} remaining, ${evaluation.unverifiedPrelabels ?? 0} unverified prelabels` : "unavailable"}.
      </p>
      <p>
        Precision {metricText(evaluation?.metrics?.precision)} · recall {metricText(evaluation?.metrics?.recall)} · F1 {metricText(evaluation?.metrics?.f1)} · AP50 {metricText(evaluation?.metrics?.ap50)} · AP75 {metricText(evaluation?.metrics?.ap75)} · mAP50–95 {metricText(evaluation?.metrics?.map50To95)}
      </p>
      <div data-testid="detection-failures">
        {(evaluation?.failureCategories ?? []).map((category) => (
          <p key={category.id}>{category.id}: {category.count === null ? "unavailable" : category.count}. {category.reason}</p>
        ))}
      </div>
      <p>
        Local detection sets {inventory ? inventory.detectionDatasets.map((item) => `${item.id} ${item.images} images, ${item.approved} approved`).join("; ") : "unavailable"}.
        AeroScapes images {inventory?.aeroscapesImages ?? "unavailable"}. Ambiguous ontology rows {inventory?.ontologyAmbiguous ?? "unavailable"}. Downloaded by this panel: {inventory?.downloadedThisRequest ? "yes" : "no"}.
      </p>
      <p className="text-muted">{baseline?.note} {evaluation?.note}</p>
      <div data-testid="experiment-readiness">
        {(["B", "C", "D"] as const).map((name) => {
          const experiment = (unified?.experiments as Record<string, { ready?: boolean; blockers?: string[] }> | undefined)?.[name];
          return (
            <p key={name}>
              Experiment {name}: {experiment ? (experiment.ready ? "ready" : "blocked") : "unavailable"}. {(experiment?.blockers ?? []).join(" ")}
            </p>
          );
        })}
      </div>
      <p>
        Eligible detection images {String(unified?.eligibleDetectionImages ?? "unavailable")}. Eligible segmentation images {String(unified?.eligibleSegmentationImages ?? "unavailable")}. Multi-task images {String(unified?.eligibleMultiTaskImages ?? "unavailable")}. AVSS paired frames {String(unified?.pairedFrames ?? "unavailable")}. Release {String(unified?.publisherSource ?? "none")}. Full-training decision {String(unified?.trainingDecision ?? "unavailable")}. Architecture {String((unified?.decisions as Record<string, string> | undefined)?.architecture ?? "unavailable")}. Detection training {String((unified?.decisions as Record<string, string> | undefined)?.detectionTraining ?? "unavailable")}. Person training {String((unified?.decisions as Record<string, string> | undefined)?.personTraining ?? "unavailable")}. Segmentation training {String((unified?.decisions as Record<string, string> | undefined)?.segmentationTraining ?? "unavailable")}. Frozen-test evaluation {String((unified?.decisions as Record<string, string> | undefined)?.frozenTestEvaluation ?? "unavailable")}. Production deployment {String((unified?.decisions as Record<string, string> | undefined)?.productionDeployment ?? "unavailable")}.
      </p>
      <LearningStatus learning={unified?.learning} decisions={unified?.decisions as Record<string, string> | undefined} />
      <p className="text-muted">Full multi-task training remains NO-GO. Person mapping and ground-support-equipment are unresolved. The production runtime remains YOLO11m.</p>
    </div>
  );
}

interface LearningEpoch {
  epoch?: number;
  trainLoss?: number;
  validationLoss?: number;
  ap50?: number | null;
  precisionAt50?: number | null;
  recallAt50?: number | null;
  smallAp50?: number | null;
  meanMatchedIou?: number | null;
}

interface LearningView {
  originalsIdentified?: number;
  groundPairedStems?: number;
  aircraftShare?: number | null;
  backgroundPixels?: number | null;
  experimentAEpochs?: number;
  experimentABestEpoch?: number | null;
  experimentABestValidationLoss?: number | null;
  experimentACheckpoint?: string;
  experimentACheckpointPresent?: boolean;
  frozenTestUsed?: boolean;
  experimentA?: { task?: string; imageSize?: number; batchSize?: number; seed?: number; epochs?: number; amp?: boolean };
  history?: LearningEpoch[];
  perClass?: { name?: string; groundTruth?: number; ap50?: number | null; recallAt50?: number | null }[];
  blockers?: string[];
}

function learningNumber(value: number | null | undefined): string {
  if (typeof value !== "number" || Number.isNaN(value)) return "unavailable";
  return value.toFixed(4);
}

function LearningStatus({ learning, decisions }: { learning: unknown; decisions: Record<string, string> | undefined }) {
  const view = (learning ?? {}) as LearningView;
  const config = view.experimentA ?? {};
  const history = view.history ?? [];
  const classes = view.perClass ?? [];
  return (
    <>
      <p data-testid="learning-status">
        Originals identified {String(view.originalsIdentified ?? "unavailable")}. Ground paired stems {String(view.groundPairedStems ?? "unavailable")}. Aircraft share of supervised pixels {learningNumber(view.aircraftShare ?? null)}. Verified background pixels {String(view.backgroundPixels ?? "unavailable")}. Experiment A epochs {String(view.experimentAEpochs ?? 0)}. Best epoch {String(view.experimentABestEpoch ?? "not-run")}. Experiment A best validation loss {view.experimentABestValidationLoss == null ? "not-run" : learningNumber(view.experimentABestValidationLoss)}. Frozen test used {String(view.frozenTestUsed ?? false)}.
      </p>
      <p data-testid="learning-config">
        Experiment A configuration {config.task ?? "not-run"} at {String(config.imageSize ?? "unavailable")} px, batch {String(config.batchSize ?? "unavailable")}, seed {String(config.seed ?? "unavailable")}, planned epochs {String(config.epochs ?? "unavailable")}, mixed precision {String(config.amp ?? false)}. Checkpoint {view.experimentACheckpoint ?? "unavailable"} {view.experimentACheckpointPresent ? "present" : "absent"}. Detection decision {decisions?.detectionTraining ?? "unavailable"}.
      </p>
      <div data-testid="learning-curves">
        {history.length === 0 ? <p>No measured epoch has been written.</p> : history.map((row) => (
          <p key={row.epoch}>
            Epoch {row.epoch}: train {learningNumber(row.trainLoss)} · validation {learningNumber(row.validationLoss)} · AP50 {learningNumber(row.ap50)} · precision {learningNumber(row.precisionAt50)} · recall {learningNumber(row.recallAt50)} · small AP50 {learningNumber(row.smallAp50)} · mean matched IoU {learningNumber(row.meanMatchedIou)}
          </p>
        ))}
      </div>
      <div data-testid="learning-classes">
        <p>Per-class metrics are from the lowest validation-loss epoch.</p>
        {classes.length === 0 ? <p>Per-class validation metrics are not available.</p> : classes.map((row) => (
          <p key={row.name}>{row.name}: ground truth {row.groundTruth}, AP50 {learningNumber(row.ap50)}, recall {learningNumber(row.recallAt50)}</p>
        ))}
      </div>
      <div data-testid="learning-blockers">
        {(view.blockers ?? []).map((item) => <p key={item}>{item}</p>)}
      </div>
    </>
  );
}
