import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AvssReview } from "./AvssReview.tsx";
import { apiUrl } from "../lib/api.ts";
import {
  clientToImage,
  detectionShortcut,
  hitCorner,
  hitTest,
  moveNormBox,
  nextZoom,
  duplicateDropIndexes,
  overlapPairs,
  pixelsToYolo,
  resizeFromCorner,
  sameBoxes,
  smallBoxCount,
  yoloToPixels,
  type Corner,
  type NormBox,
} from "../lib/detectionBoxes.ts";
import { ResearchAnnotationEditor } from "./ResearchAnnotationEditor.tsx";
import { OFFICIAL_DETECTION_CLASSES, RARE_REVIEW_CLASSES } from "../lib/unifiedReview.ts";
import { errorDetail } from "../lib/upload.ts";

type StudioStatus = "unlabeled" | "labeled" | "verified-empty" | "needs-review" | "invalid";
type Filter = "all" | StudioStatus;

interface Progress {
  total: number;
  unlabeled: number;
  labeled: number;
  verifiedNegative: number;
  needsReview: number;
  invalid: number;
}

interface SampleSummary {
  sampleId: string;
  imageUrl: string;
  width: number;
  height: number;
  frameIndex: number;
  timestampSec: number;
  sourceId: string;
  videoId: string | null;
  uploadId: string | null;
  sessionId: string;
  cameraGroup: string;
  provenance: string;
  license: string;
  split: string;
  reviewState: string;
  studioStatus: StudioStatus;
  boxCount: number;
  labelRevision: number;
  errors: string[];
  labelOrigin?: string;
  reviewReasons?: string[];
  sequenceId?: string | null;
  semanticMaskUrl?: string | null;
  airplaneMaskUrl?: string | null;
  evaluationApproved?: boolean;
}

interface StoredBox extends NormBox {
  classId: number;
  className: string;
  source: string;
}

interface SampleDetail extends SampleSummary {
  boxes: StoredBox[];
}

interface DatasetCard {
  id: string;
  name: string;
  progress: Progress;
}

interface DatasetDetail {
  id: string;
  name: string;
  labelBoundary: string;
  progress: Progress;
  samples: SampleSummary[];
  trainingUse?: string;
  redistribution?: string;
  usageTerms?: string;
}

interface Suggestion extends NormBox {
  confidence: number;
  source: "detector";
}

interface DraftBox extends NormBox {
  id: string;
}

interface DragState {
  kind: "draw" | "move" | "resize";
  id?: string;
  corner?: Corner;
  startX: number;
  startY: number;
  currentX: number;
  currentY: number;
  origin?: NormBox;
}

const FILTERS: Array<{ id: Filter; label: string }> = [
  { id: "all", label: "All" },
  { id: "unlabeled", label: "Unlabeled" },
  { id: "labeled", label: "Labeled" },
  { id: "verified-empty", label: "Verified empty" },
  { id: "needs-review", label: "Needs review" },
];

export function DatasetStudio() {
  const stageRef = useRef<SVGSVGElement>(null);
  const [datasets, setDatasets] = useState<DatasetCard[]>([]);
  const [datasetId, setDatasetId] = useState("");
  const [dataset, setDataset] = useState<DatasetDetail | null>(null);
  const [sampleId, setSampleId] = useState("");
  const [detail, setDetail] = useState<SampleDetail | null>(null);
  const [draft, setDraft] = useState<DraftBox[]>([]);
  const [suggestions, setSuggestions] = useState<Suggestion[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [filter, setFilter] = useState<Filter>("all");
  const [zoom, setZoom] = useState(1);
  const [drag, setDrag] = useState<DragState | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [confirmEmpty, setConfirmEmpty] = useState(false);
  const [studioMode, setStudioMode] = useState<"aircraft" | "research">("aircraft");
  const idRef = useRef(1);

  const dirty = useMemo(() => {
    if (!detail) return false;
    return !sameBoxes(detail.boxes, draft);
  }, [detail, draft]);

  const visible = useMemo(() => {
    const samples = dataset?.samples ?? [];
    if (filter === "all") return samples;
    return samples.filter((sample) => sample.studioStatus === filter);
  }, [dataset, filter]);

  const loadDatasets = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const payload = await readJson<{ datasets: DatasetCard[] }>("/api/detection-datasets");
      setDatasets(payload.datasets);
      setDatasetId((current) => current || payload.datasets.find((item) => item.id === "aircraft-v1")?.id || payload.datasets[0]?.id || "");
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : "The detection datasets could not be loaded.");
    } finally {
      setLoading(false);
    }
  }, []);

  const loadDataset = useCallback(async (id: string) => {
    if (!id) {
      setDataset(null);
      return;
    }
    setError(null);
    try {
      const payload = await readJson<DatasetDetail>(`/api/detection-datasets/${id}`);
      setDataset(payload);
      const stored = window.localStorage.getItem(`av-studio:${id}`);
      setSampleId((current) => {
        if (payload.samples.some((sample) => sample.sampleId === current)) return current;
        if (stored && payload.samples.some((sample) => sample.sampleId === stored)) return stored;
        return payload.samples[0]?.sampleId ?? "";
      });
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : "The detection dataset could not be loaded.");
    }
  }, []);

  const loadSample = useCallback(async (id: string, nextSampleId: string) => {
    if (!id || !nextSampleId) {
      setDetail(null);
      setDraft([]);
      return;
    }
    setError(null);
    try {
      const payload = await readJson<SampleDetail>(`/api/detection-datasets/${id}/samples/${nextSampleId}`);
      setDetail(payload);
      setDraft(payload.boxes.map((box) => ({
        id: `box-${idRef.current++}`,
        cx: box.cx,
        cy: box.cy,
        width: box.width,
        height: box.height,
        occlusion: box.occlusion ?? "none",
        difficult: Boolean(box.difficult),
      })));
      setSuggestions([]);
      setSelected(null);
      setConfirmEmpty(false);
      setNotice(null);
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : "The frame could not be loaded.");
    }
  }, []);

  useEffect(() => {
    void loadDatasets();
  }, [loadDatasets]);

  useEffect(() => {
    void loadDataset(datasetId);
  }, [datasetId, loadDataset]);

  useEffect(() => {
    void loadSample(datasetId, sampleId);
    if (datasetId && sampleId) window.localStorage.setItem(`av-studio:${datasetId}`, sampleId);
  }, [datasetId, sampleId, loadSample]);

  useEffect(() => {
    if (dirty) return;
    setNotice((current) => (
      current === "Save or discard changes before leaving this frame."
      || current === "Save or discard changes before changing datasets."
        ? null
        : current
    ));
  }, [dirty]);

  useEffect(() => {
    const onLeave = (event: BeforeUnloadEvent) => {
      if (!dirty) return;
      event.preventDefault();
    };
    window.addEventListener("beforeunload", onLeave);
    return () => window.removeEventListener("beforeunload", onLeave);
  }, [dirty]);

  const commands = useRef({
    next: () => undefined as void,
    previous: () => undefined as void,
    save: () => undefined as void,
    remove: () => undefined as void,
    empty: () => undefined as void,
    review: () => undefined as void,
    unreviewed: () => undefined as void,
  });
  commands.current.next = () => chooseRelative(1);
  commands.current.previous = () => chooseRelative(-1);
  commands.current.save = () => void save();
  commands.current.remove = () => removeSelected();
  commands.current.empty = () => void verifyEmpty();
  commands.current.review = () => void markReview();
  commands.current.unreviewed = () => chooseNextUnreviewed();

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.tagName === "SELECT")) return;
      const action = detectionShortcut(event.key, event.metaKey || event.ctrlKey);
      if (!action) return;
      event.preventDefault();
      if (action === "next") commands.current.next();
      if (action === "previous") commands.current.previous();
      if (action === "save") commands.current.save();
      if (action === "delete") commands.current.remove();
      if (action === "zoom-in") setZoom((current) => nextZoom(current, "in"));
      if (action === "zoom-out") setZoom((current) => nextZoom(current, "out"));
      if (action === "zoom-reset") setZoom(1);
      if (action === "verified-empty") commands.current.empty();
      if (action === "needs-review") commands.current.review();
      if (action === "next-unreviewed") commands.current.unreviewed();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  function chooseNextUnreviewed() {
    if (!dataset) return;
    const start = dataset.samples.findIndex((sample) => sample.sampleId === sampleId);
    const ordered = dataset.samples.slice(start + 1).concat(dataset.samples.slice(0, start + 1));
    const next = ordered.find((sample) => sample.sampleId !== sampleId && (sample.studioStatus === "unlabeled" || sample.labelOrigin === "detector-prelabel" || sample.evaluationApproved === false));
    if (next) chooseSample(next.sampleId);
  }

  function chooseSample(next: string) {
    if (next === sampleId) return;
    if (dirty) {
      setNotice("Save or discard changes before leaving this frame.");
      return;
    }
    setSampleId(next);
  }

  function chooseRelative(direction: -1 | 1) {
    const index = visible.findIndex((sample) => sample.sampleId === sampleId);
    const next = visible[index + direction];
    if (next) chooseSample(next.sampleId);
  }

  function removeSelected() {
    if (!selected) return;
    setDraft((current) => current.filter((box) => box.id !== selected));
    setSelected(null);
  }

  async function save() {
    if (!datasetId || !detail) return;
    if (draft.length === 0) {
      setNotice("Save stores aircraft boxes. Use verified empty for a frame with no aircraft.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const payload = await sendJson<SampleDetail>(
        `/api/detection-datasets/${datasetId}/samples/${detail.sampleId}/labels`,
        "PUT",
        {
          expectedRevision: detail.labelRevision,
          boxes: draft.map((box) => ({
            classId: 0,
            cx: box.cx,
            cy: box.cy,
            width: box.width,
            height: box.height,
            occlusion: box.occlusion ?? "none",
            difficult: Boolean(box.difficult),
          })),
        },
      );
      applySaved(payload);
      setNotice("Aircraft boxes saved. Approve the frame before it is used for scoring.");
      await loadDataset(datasetId);
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : "The boxes could not be saved.");
    } finally {
      setBusy(false);
    }
  }

  async function verifyEmpty() {
    if (!datasetId || !detail) return;
    if (draft.length > 0 && !confirmEmpty) {
      setConfirmEmpty(true);
      setNotice("Verified empty replaces every box on this frame with an empty YOLO file.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const payload = await sendJson<SampleDetail>(
        `/api/detection-datasets/${datasetId}/samples/${detail.sampleId}/verified-empty`,
        "POST",
        { expectedRevision: detail.labelRevision },
      );
      applySaved(payload);
      setNotice("Frame stored as a verified empty negative.");
      await loadDataset(datasetId);
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : "The empty label could not be saved.");
    } finally {
      setBusy(false);
    }
  }

  async function markReview() {
    if (!datasetId || !detail) return;
    if (dirty) {
      setNotice("Save or discard box changes before marking this frame for review.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const payload = await sendJson<SampleDetail>(
        `/api/detection-datasets/${datasetId}/samples/${detail.sampleId}/needs-review`,
        "POST",
        { expectedRevision: detail.labelRevision },
      );
      applySaved(payload);
      setNotice("Frame marked for review. Existing boxes were kept and were not changed.");
      await loadDataset(datasetId);
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : "The review flag could not be saved.");
    } finally {
      setBusy(false);
    }
  }

  async function prelabelFrames() {
    if (!datasetId) return;
    if (dirty) {
      setNotice("Save or discard changes before prelabeling.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const payload = await sendJson<{ written: number; emptyPredictions: number; skippedOperator: number }>(
        `/api/detection-datasets/${datasetId}/prelabel`,
        "POST",
        {},
      );
      setNotice(
        `${payload.written} unverified prelabels written. ${payload.emptyPredictions} frames had no prediction and stayed unlabeled. ${payload.skippedOperator} operator frames were left unchanged.`,
      );
      await loadDataset(datasetId);
      if (sampleId) await loadSample(datasetId, sampleId);
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : "Prelabeling failed. No approved labels were written.");
    } finally {
      setBusy(false);
    }
  }

  async function approveFrame() {
    if (!datasetId || !detail) return;
    if (dirty) {
      setNotice("Save the boxes before approving this frame.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const payload = await sendJson<SampleDetail>(
        `/api/detection-datasets/${datasetId}/samples/${detail.sampleId}/approve`,
        "POST",
        { expectedRevision: detail.labelRevision },
      );
      applySaved(payload);
      setNotice(
        payload.split === "test"
          ? "Held-out frame approved. It is not used to choose a configuration."
          : "Saved label approved for validation scoring.",
      );
      await loadDataset(datasetId);
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : "The frame could not be approved.");
    } finally {
      setBusy(false);
    }
  }

  async function suggest() {
    if (!datasetId || !detail) return;
    setBusy(true);
    setError(null);
    try {
      const payload = await sendJson<{ saved: false; boxes: Suggestion[]; note: string }>(
        `/api/detection-datasets/${datasetId}/samples/${detail.sampleId}/suggestions`,
        "POST",
        {},
      );
      setSuggestions(payload.boxes);
      setNotice(payload.boxes.length ? payload.note : "YOLO11n returned no aircraft boxes. Nothing was saved.");
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : "Suggestions could not be created.");
    } finally {
      setBusy(false);
    }
  }

  function acceptSuggestions() {
    if (suggestions.length === 0) return;
    setDraft((current) => [
      ...current,
      ...suggestions.map((box) => ({ id: `box-${idRef.current++}`, cx: box.cx, cy: box.cy, width: box.width, height: box.height })),
    ]);
    setSuggestions([]);
    setNotice("Predictions were copied into the draft. They become ground truth only after Save.");
  }

  function applySaved(payload: SampleDetail) {
    setDetail(payload);
    setDraft(payload.boxes.map((box) => ({
      id: `box-${idRef.current++}`,
      cx: box.cx,
      cy: box.cy,
      width: box.width,
      height: box.height,
      occlusion: "none" as const,
      difficult: false,
    })));
    setSuggestions([]);
    setSelected(null);
    setConfirmEmpty(false);
  }

  function pointFrom(event: { clientX: number; clientY: number }) {
    const stage = stageRef.current;
    if (!stage || !detail) return null;
    const bounds = stage.getBoundingClientRect();
    return clientToImage(event.clientX, event.clientY, bounds, detail.width, detail.height);
  }

  function onPointerDown(event: React.PointerEvent<SVGSVGElement>) {
    if (!detail) return;
    const point = pointFrom(event);
    if (!point) return;
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // A synthetic pointer can still draw, move, and resize the draft.
    }
    const selectedBox = draft.find((box) => box.id === selected);
    const bounds = event.currentTarget.getBoundingClientRect();
    const handlePixels = bounds.width > 0 ? (10 / bounds.width) * detail.width : 10;
    if (selectedBox) {
      const corner = hitCorner(selectedBox, point.x, point.y, detail.width, detail.height, handlePixels);
      if (corner) {
        setDrag({ kind: "resize", id: selectedBox.id, corner, startX: point.x, startY: point.y, currentX: point.x, currentY: point.y, origin: selectedBox });
        return;
      }
    }
    const hit = hitTest(draft, point.x, point.y, detail.width, detail.height);
    if (hit) {
      const box = draft.find((item) => item.id === hit);
      setSelected(hit);
      if (box) setDrag({ kind: "move", id: hit, startX: point.x, startY: point.y, currentX: point.x, currentY: point.y, origin: box });
      return;
    }
    setSelected(null);
    setDrag({ kind: "draw", startX: point.x, startY: point.y, currentX: point.x, currentY: point.y });
  }

  function onPointerMove(event: React.PointerEvent<SVGSVGElement>) {
    if (!drag || !detail) return;
    const point = pointFrom(event);
    if (!point) return;
    if (drag.kind === "draw") {
      setDrag({ ...drag, currentX: point.x, currentY: point.y });
      return;
    }
    if (drag.kind === "move" && drag.origin && drag.id) {
      const next = moveNormBox(
        drag.origin,
        (point.x - drag.startX) / detail.width,
        (point.y - drag.startY) / detail.height,
      );
      if (!next) return;
      setDraft((current) => current.map((box) => box.id === drag.id ? { ...box, ...next } : box));
    }
    if (drag.kind === "resize" && drag.origin && drag.id && drag.corner) {
      const next = resizeFromCorner(drag.origin, drag.corner, point.x, point.y, detail.width, detail.height);
      if (!next) return;
      setDraft((current) => current.map((box) => box.id === drag.id ? { ...box, ...next } : box));
    }
  }

  function onPointerUp(event: React.PointerEvent<SVGSVGElement>) {
    if (!drag || !detail) {
      setDrag(null);
      return;
    }
    const point = pointFrom(event);
    if (drag.kind === "draw" && point) {
      const drawn = pixelsToYolo(
        {
          x: Math.min(drag.startX, point.x),
          y: Math.min(drag.startY, point.y),
          w: Math.abs(point.x - drag.startX),
          h: Math.abs(point.y - drag.startY),
        },
        detail.width,
        detail.height,
      );
      if (drawn) {
        const id = `box-${idRef.current++}`;
        setDraft((current) => [...current, { id, ...drawn }]);
        setSelected(id);
      }
    }
    setDrag(null);
  }

  const progress = dataset?.progress;
  const done = (progress?.labeled ?? 0) + (progress?.verifiedNegative ?? 0);
  const percent = progress && progress.total > 0 ? Math.round((done / progress.total) * 100) : 0;
  const overlaps = overlapPairs(draft);
  const small = smallBoxCount(draft);
  const drawPreview = drag?.kind === "draw"
    ? {
        x: Math.min(drag.startX, drag.currentX),
        y: Math.min(drag.startY, drag.currentY),
        w: Math.abs(drag.currentX - drag.startX),
        h: Math.abs(drag.currentY - drag.startY),
      }
    : null;

  return (
    <section className="flex h-full min-h-0 min-w-0 flex-col overflow-hidden bg-panel p-4" data-testid="dataset-studio">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-[15px] font-semibold">Aircraft detection labels</h2>
          <p className="mt-1 max-w-3xl text-xs text-muted">
            Class 0 is aircraft. Boxes save as YOLO files. Activity labels stay in their own store. Model suggestions stay unverified until you save and approve.
          </p>
          <details className="mt-2 max-w-3xl text-xs text-muted" data-testid="unified-review-queue">
            <summary className="cursor-pointer text-ink">18-class research queue</summary>
            <p className="mt-1">
              This panel does not write the aircraft YOLO files. Official classes: {OFFICIAL_DETECTION_CLASSES.join(", ")}.
              Rare-class review order: {RARE_REVIEW_CLASSES.join(", ")}.
              Keys in the research queue are S save, E verified empty, P partial, N next rare frame, X reject.
              A detector box or a quarantine proposal stays provisional until a person verifies that box. Quarantine names person and ground support equipment are not official classes.
            </p>
          </details>
          <div className="mt-2 flex gap-2" role="group" aria-label="Annotation studio mode">
            <button type="button" data-testid="studio-aircraft" className={`rounded border px-2 py-1 text-xs ${studioMode === "aircraft" ? "border-cyan text-cyan" : "border-line text-muted"}`} onClick={() => setStudioMode("aircraft")}>Aircraft labels</button>
            <button type="button" data-testid="studio-research" className={`rounded border px-2 py-1 text-xs ${studioMode === "research" ? "border-cyan text-cyan" : "border-line text-muted"}`} onClick={() => setStudioMode("research")}>18-class research editor</button>
          </div>
        </div>
        <label className="text-sm text-muted">
          Dataset
          <select
            aria-label="Detection dataset"
            data-testid="dataset-select"
            className="ml-2 rounded border border-line bg-transparent px-2 py-1 text-ink"
            value={datasetId}
            onChange={(event) => {
              if (dirty) {
                setNotice("Save or discard changes before changing datasets.");
                return;
              }
              setDatasetId(event.target.value);
            }}
          >
            {datasets.length === 0 ? <option value="">No detection datasets</option> : null}
            {datasets.map((item) => (
              <option key={item.id} value={item.id}>
                {item.name}
              </option>
            ))}
          </select>
        </label>
      </div>

      {loading ? <p className="mt-4 text-sm text-muted">Loading detection datasets…</p> : null}
      {error ? (
        <p className="mt-4 rounded border border-alert/50 bg-alert/10 px-3 py-2 text-sm text-alert" role="alert">
          {error}
        </p>
      ) : null}
      {notice ? <p className="mt-3 text-sm text-amber">{notice}</p> : null}
      <AvssReview />
      {dataset?.labelBoundary ? <p className="mt-2 text-xs text-muted">{dataset.labelBoundary}</p> : null}
      {dataset?.usageTerms && (!dataset.trainingUse || dataset.trainingUse === "not-applicable") ? (
        <p className="mt-2 text-sm text-muted" data-testid="evaluation-terms">{dataset.usageTerms}</p>
      ) : null}
      {datasetId === "airport-recall-eval" ? (
        <button
          type="button"
          data-testid="prelabel-recall"
          className="mt-3 block w-fit rounded border border-amber px-3 py-1 text-sm text-amber"
          disabled={busy}
          onClick={() => void prelabelFrames()}
        >
          Prelabel unverified boxes
        </button>
      ) : null}
      {dataset && dataset.trainingUse && dataset.trainingUse !== "not-applicable" ? (
        <p className="mt-2 text-sm text-amber" data-testid="usage-terms">
          Redistribution is {dataset.redistribution}. Training use is {dataset.trainingUse}.
          {dataset.usageTerms ? ` ${dataset.usageTerms}` : ""}
        </p>
      ) : null}

      {progress ? (
        <div className="mt-4" data-testid="progress-summary">
          <div className="mb-1 flex justify-between text-xs text-muted">
            <span>{done} of {progress.total} frames labeled or verified empty</span>
            <span>{percent}%</span>
          </div>
          <div className="h-2 overflow-hidden rounded bg-line">
            <div className="h-full bg-cyan" style={{ width: `${percent}%` }} />
          </div>
          <p className="mt-2 text-xs text-muted">
            Total {progress.total} · Unlabeled {progress.unlabeled} · Labeled {progress.labeled} · Verified empty {progress.verifiedNegative} · Needs review {progress.needsReview}
            {progress.invalid ? ` · Invalid ${progress.invalid}` : ""}
          </p>
        </div>
      ) : null}

      {studioMode === "research" ? <ResearchAnnotationEditor /> : <>
      <div className="mt-4 flex flex-wrap gap-2" role="group" aria-label="Annotation filters">
        {FILTERS.map((item) => (
          <button
            key={item.id}
            type="button"
            data-testid={`filter-${item.id}`}
            aria-pressed={filter === item.id}
            className={`rounded border px-2 py-1 text-xs ${filter === item.id ? "border-cyan text-cyan" : "border-line text-muted"}`}
            onClick={() => setFilter(item.id)}
          >
            {item.label}
          </button>
        ))}
      </div>

      <div className="mt-3 grid min-h-0 flex-1 grid-cols-1 gap-3 overflow-hidden xl:grid-cols-12">
        <div className="min-h-0 overflow-auto xl:col-span-3">
          <div className="overflow-auto rounded border border-line">
            {visible.length === 0 ? <p className="p-3 text-sm text-muted">No frames in this filter.</p> : null}
            {visible.map((sample) => (
              <button
                key={sample.sampleId}
                type="button"
                className={`block w-full border-b border-line px-3 py-2 text-left text-sm ${sample.sampleId === sampleId ? "bg-cyan/10 text-cyan" : "text-ink"}`}
                onClick={() => chooseSample(sample.sampleId)}
              >
                <span className="font-mono text-xs">{sample.sampleId}</span>
                <span className="mt-1 block text-xs text-muted">
                  {sample.labelOrigin === "detector-prelabel" ? "Unverified prelabel" : statusLabel(sample.studioStatus)} · frame {sample.frameIndex}
                  {sample.split === "test" ? " · held out" : ""}
                </span>
              </button>
            ))}
          </div>
        </div>
        <div className="flex min-h-0 min-w-0 flex-col overflow-hidden xl:col-span-6">
          <div className="min-h-0 flex-1 overflow-auto rounded border border-line bg-[#0b1220]" data-testid="annotation-stage">
            {detail?.semanticMaskUrl && detail.airplaneMaskUrl ? (
              <div className="grid grid-cols-2 gap-2 border-b border-line p-2" data-testid="avss-preview">
                <figure>
                  <img src={apiUrl(detail.semanticMaskUrl)} alt="Semantic mask preview" className="block h-auto w-full" />
                  <figcaption className="mt-1 text-xs text-muted">Semantic mask. Index colors are a preview palette, not an official legend.</figcaption>
                </figure>
                <figure>
                  <img src={apiUrl(detail.airplaneMaskUrl)} alt="Airplane mask" className="block h-auto w-full" />
                  <figcaption className="mt-1 text-xs text-muted">Airplane mask from the verified class mapping.</figcaption>
                </figure>
              </div>
            ) : null}
            {detail ? (
              <div className="relative" style={{ width: `${100 * zoom}%` }}>
                <img
                  src={apiUrl(detail.imageUrl)}
                  alt={`Frame ${detail.frameIndex} from ${detail.sourceId}`}
                  data-testid="sample-image"
                  className="block h-auto w-full select-none"
                  draggable={false}
                />
                <svg
                  ref={stageRef}
                  className="absolute inset-0 h-full w-full touch-none"
                  role="application"
                  aria-label="Draw aircraft boxes"
                  viewBox={`0 0 ${detail.width} ${detail.height}`}
                  preserveAspectRatio="none"
                  data-testid="box-layer"
                  onPointerDown={onPointerDown}
                  onPointerMove={onPointerMove}
                  onPointerUp={onPointerUp}
                >
                  {suggestions.map((box, index) => {
                    const rect = yoloToPixels(box, detail.width, detail.height);
                    return (
                      <g key={`suggestion-${index}`} pointerEvents="none">
                        <rect
                          x={rect.x}
                          y={rect.y}
                          width={rect.w}
                          height={rect.h}
                          fill="none"
                          stroke="#f5b942"
                          strokeDasharray="6 4"
                          strokeWidth={2}
                          vectorEffect="non-scaling-stroke"
                        />
                      </g>
                    );
                  })}
                  {draft.map((box) => {
                    const rect = yoloToPixels(box, detail.width, detail.height);
                    const active = box.id === selected;
                    const prelabel = detail.labelOrigin === "detector-prelabel" && !dirty;
                    return (
                      <g key={box.id}>
                        <rect
                          x={rect.x}
                          y={rect.y}
                          width={rect.w}
                          height={rect.h}
                          fill={prelabel ? "rgba(245,185,66,0.12)" : active ? "rgba(92,225,255,0.18)" : "rgba(92,225,255,0.08)"}
                          stroke={prelabel ? "#f5b942" : "#5ce1ff"}
                          strokeDasharray={prelabel ? "6 4" : undefined}
                          strokeWidth={active ? 2.5 : 1.5}
                          vectorEffect="non-scaling-stroke"
                        />
                        {active ? (["nw", "ne", "sw", "se"] as Corner[]).map((corner) => {
                          const cx = corner.includes("w") ? rect.x : rect.x + rect.w;
                          const cy = corner.includes("n") ? rect.y : rect.y + rect.h;
                          return <circle key={corner} cx={cx} cy={cy} r={4} fill="#5ce1ff" vectorEffect="non-scaling-stroke" />;
                        }) : null}
                      </g>
                    );
                  })}
                  {drawPreview ? (
                    <rect
                      x={drawPreview.x}
                      y={drawPreview.y}
                      width={drawPreview.w}
                      height={drawPreview.h}
                      fill="rgba(92,225,255,0.12)"
                      stroke="#5ce1ff"
                      strokeDasharray="4 3"
                      vectorEffect="non-scaling-stroke"
                    />
                  ) : null}
                </svg>
              </div>
            ) : (
              <p className="p-6 text-sm text-[#cbd5e1]">Select a frame to label.</p>
            )}
          </div>
          <div className="mt-2 flex shrink-0 flex-wrap gap-2">
            <button type="button" data-testid="previous-sample" className="rounded border border-line px-2 py-1 text-sm" onClick={() => chooseRelative(-1)}>Previous</button>
            <button type="button" data-testid="next-sample" className="rounded border border-line px-2 py-1 text-sm" onClick={() => chooseRelative(1)}>Next</button>
            <button type="button" data-testid="next-unreviewed" className="rounded border border-line px-2 py-1 text-sm" onClick={chooseNextUnreviewed}>Next unreviewed</button>
            <button type="button" data-testid="save-boxes" className="rounded bg-cyan px-3 py-1 text-sm font-semibold text-bg" disabled={busy} onClick={() => void save()}>Save</button>
            <button
              type="button"
              data-testid="approve-frame"
              className="rounded border border-cyan px-3 py-1 text-sm"
              disabled={busy || dirty || (detail?.studioStatus !== "labeled" && detail?.studioStatus !== "verified-empty")}
              onClick={() => void approveFrame()}
            >
              Approve for scoring
            </button>
            <button type="button" data-testid="discard-changes" className="rounded border border-line px-2 py-1 text-sm" onClick={() => detail && setDraft(detail.boxes.map((box) => ({ id: `box-${idRef.current++}`, cx: box.cx, cy: box.cy, width: box.width, height: box.height, occlusion: box.occlusion ?? "none", difficult: Boolean(box.difficult) })))} disabled={!dirty}>Discard</button>
            <button type="button" data-testid="delete-box" className="rounded border border-line px-2 py-1 text-sm" onClick={removeSelected} disabled={!selected}>Delete box</button>
            <button type="button" data-testid="not-aircraft" className="rounded border border-line px-2 py-1 text-sm" onClick={removeSelected} disabled={!selected}>Not an aircraft</button>
            <button
              type="button"
              data-testid="remove-duplicates"
              className="rounded border border-line px-2 py-1 text-sm"
              onClick={() => {
                if (!detail) return;
                const indexes = duplicateDropIndexes(draft, detail.width, detail.height);
                setDraft((current) => current.filter((_, index) => !indexes.includes(index)));
              }}
              disabled={!detail || draft.length < 2}
            >
              Remove duplicate boxes
            </button>
            <button type="button" className="rounded border border-line px-2 py-1 text-sm" onClick={() => setZoom((current) => nextZoom(current, "out"))}>Zoom out</button>
            <button type="button" data-testid="zoom-reset" className="rounded border border-line px-2 py-1 text-sm" onClick={() => setZoom(1)}>Reset zoom</button>
            <button type="button" className="rounded border border-line px-2 py-1 text-sm" onClick={() => setZoom((current) => nextZoom(current, "in"))}>Zoom in</button>
          </div>
          <p className="mt-2 text-xs text-muted">
            Keys: arrows or comma and period move frames, U jumps to the next unreviewed frame, S saves, Delete removes the selected box, minus and plus zoom, 0 resets zoom, E verifies empty, R marks review.
            {dirty ? " This frame has unsaved changes." : ""}
          </p>
        </div>
        <div className="min-h-0 overflow-auto text-sm xl:col-span-3">
          {detail ? (
            <>
              <p className="font-semibold">{detail.labelOrigin === "detector-prelabel" ? "Unverified prelabel" : statusLabel(detail.studioStatus)}</p>
              {detail.labelOrigin === "detector-prelabel" ? (
                <p className="mt-2 text-amber" data-testid="prelabel-banner">
                  These boxes are YOLO predictions. They are not ground truth. Correct, delete, or add boxes, then Save. Approve is a separate step.
                </p>
              ) : null}
              <p className="mt-2 text-xs text-muted" data-testid="evaluation-approval">
                {detail.evaluationApproved
                  ? "Approved for scoring."
                  : "Not approved. A saved box is not ground truth until you approve it, and a prediction is never ground truth."}
                {detail.split === "test" ? " This frame is held out." : ""}
              </p>
              {detail.labelOrigin === "avss-mask-candidate" ? (
                <p className="mt-2 text-amber" data-testid="provisional-label">
                  These boxes were converted from an AVSS airplane mask. They stay provisional until you review them and Save.
                </p>
              ) : null}
              {detail.reviewReasons && detail.reviewReasons.length > 0 ? (
                <p className="mt-2 text-xs text-muted">Review flags: {detail.reviewReasons.join(", ")}.</p>
              ) : null}
              <p className="mt-2 text-muted">Class 0 · aircraft. A wrong class is removed with “Not an aircraft”; this dataset has no second class. {draft.length === 1 ? "1 draft box" : `${draft.length} draft boxes`}.</p>
              {selected ? (
                <div className="mt-2 grid gap-2 text-xs" data-testid="box-metadata">
                  <label>
                    Occlusion
                    <select
                      className="ml-2 rounded border border-line bg-transparent px-1"
                      value={draft.find((box) => box.id === selected)?.occlusion ?? "none"}
                      onChange={(event) => {
                        const value = event.target.value as "none" | "partial" | "heavy";
                        setDraft((current) => current.map((box) => box.id === selected ? { ...box, occlusion: value } : box));
                      }}
                    >
                      <option value="none">none</option>
                      <option value="partial">partial</option>
                      <option value="heavy">heavy</option>
                    </select>
                  </label>
                  <label>
                    <input
                      type="checkbox"
                      className="mr-2"
                      checked={Boolean(draft.find((box) => box.id === selected)?.difficult)}
                      onChange={(event) => setDraft((current) => current.map((box) => box.id === selected ? { ...box, difficult: event.target.checked } : box))}
                    />
                    Difficult object
                  </label>
                </div>
              ) : null}
              {overlaps > 0 ? <p className="mt-2 text-amber">{overlaps === 1 ? "1 pair of boxes overlaps" : `${overlaps} pairs of boxes overlap`}. Both can be saved.</p> : null}
              {small > 0 ? <p className="mt-2 text-amber">{small === 1 ? "1 box is" : `${small} boxes are`} under 0.2% of the frame. Small aircraft can stay.</p> : null}
              {detail.errors.map((item) => <p key={item} className="mt-2 text-alert">{item}</p>)}
              <div className="mt-3 flex flex-col gap-2">
                <button type="button" data-testid="verified-empty" className="rounded border border-line px-2 py-1 text-left" disabled={busy} onClick={() => void verifyEmpty()}>
                  {confirmEmpty ? "Confirm verified empty" : "Verified empty"}
                </button>
                <button type="button" data-testid="needs-review" className="rounded border border-line px-2 py-1 text-left" disabled={busy} onClick={() => void markReview()}>
                  Needs review
                </button>
                <button type="button" data-testid="suggest-boxes" className="rounded border border-amber/60 px-2 py-1 text-left text-amber" disabled={busy} onClick={() => void suggest()}>
                  Suggest boxes with YOLO11n
                </button>
                {suggestions.length > 0 ? (
                  <>
                    <p className="text-xs text-amber">{suggestions.length} prediction{suggestions.length === 1 ? "" : "s"} shown dashed. They are not saved.</p>
                    <button type="button" className="rounded border border-line px-2 py-1 text-left" onClick={acceptSuggestions}>Accept predictions into draft</button>
                    <button type="button" className="rounded border border-line px-2 py-1 text-left" onClick={() => setSuggestions([])}>Dismiss predictions</button>
                  </>
                ) : null}
              </div>
              <dl className="mt-4 space-y-1 text-xs text-muted">
                <div><dt className="text-ink">Source</dt><dd>{detail.sourceId}</dd></div>
                <div><dt className="text-ink">Upload</dt><dd className="font-mono">{detail.uploadId ?? "none"}</dd></div>
                <div><dt className="text-ink">Session / camera group</dt><dd>{detail.sessionId} · {detail.cameraGroup}</dd></div>
                <div><dt className="text-ink">Frame</dt><dd>{detail.frameIndex} at {detail.timestampSec.toFixed(3)} s · split {detail.split}</dd></div>
                <div><dt className="text-ink">Provenance</dt><dd>{detail.provenance}</dd></div>
                <div><dt className="text-ink">License</dt><dd>{detail.license}</dd></div>
              </dl>
            </>
          ) : (
            <p className="text-muted">Frame details appear here.</p>
          )}
        </div>
      </div>
      </>}
    </section>
  );
}

function statusLabel(status: StudioStatus): string {
  if (status === "verified-empty") return "Verified empty";
  if (status === "needs-review") return "Needs review";
  if (status === "labeled") return "Labeled";
  if (status === "invalid") return "Invalid";
  return "Unlabeled";
}

async function readJson<T>(path: string): Promise<T> {
  const response = await fetch(apiUrl(path));
  const payload = await response.json().catch(() => null);
  if (!response.ok) throw new Error(errorDetail(payload, "The detection request failed."));
  return payload as T;
}

async function sendJson<T>(path: string, method: string, body: unknown): Promise<T> {
  const response = await fetch(apiUrl(path), {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) throw new Error(errorDetail(payload, "The detection request failed."));
  return payload as T;
}
