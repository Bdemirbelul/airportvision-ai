import { useEffect, useState } from "react";
import { DetectionSciencePanel } from "./DetectionSciencePanel.tsx";
import { annotationShortcut, benchmarkCoverage, boundaryStyle, labelReady, nextRate, resumeFields, type StoredLabel } from "../lib/annotation.ts";
import { apiUrl } from "../lib/api.ts";
import { COMMONS_MIG, registrationPending } from "../lib/commonsClip.ts";
import { accuracyHeadline, formatMetric, milestoneText } from "../lib/evaluation.ts";
import { errorDetail } from "../lib/upload.ts";
import { formatClock } from "../lib/format.ts";

interface DatasetRecord {
  id: string;
  name: string;
  split: string;
  videos: { videoId: string; uploadId: string | null; annotationStatus: string; license: string; provenance: string; sessionId: string }[];
}

interface ClassRow {
  support: number;
  precision: number | null;
  recall: number | null;
  f1: number | null;
}

interface EvaluationReport {
  id: string;
  fingerprint: string;
  protocolVersion: string;
  classifierVersion: string;
  detectorWeights: string;
  detectorVersion: string;
  tracker: string;
  labelCount: number;
  predictionCount: number;
  classDistribution: Record<string, number>;
  accuracyEstablished: boolean;
  statisticallyMeaningful: boolean;
  limitation: string;
  metricDefinitions: string[];
  combined: {
    macroF1: number | null;
    abstentionRate: number | null;
    predictionCoverage: number | null;
    falsePositiveEventRate: number | null;
    medianStartErrorSec: number | null;
    perClass: Record<string, ClassRow>;
    confusion: Record<string, Record<string, number>>;
  };
  errors: { kind: string; category: string | null; startTimestampSec: number; truth: string | null; predicted: string | null; trackId: string | null }[];
  failures: { category: string; startTimestampSec: number; endTimestampSec: number; evidence: string; trackId: string | null; truth: string | null; predicted: string | null; trackObservations: number | null; associatedZone: string | null }[];
  failureCounts: Record<string, number>;
  camera: { compensationApplied: false; estimate: string; possiblePan: boolean; note: string } | null;
}

interface SourceRow {
  id: string;
  name: string;
  license: string;
  suitability: string;
  downloaded: boolean;
}

interface QueueBody {
  independentLabelCount: number;
  sessionCount: number;
  milestoneMet: boolean;
  unlabeledVideos: number;
  predictionsIncluded: boolean;
  items: { videoId: string; annotationStatus: string; pendingReason: string; labelCount: number }[];
}

const CLASSES = ["parked", "taxiing", "takeoff", "landing", "unknown"];

interface SavedLabel extends StoredLabel {
  annotationVersion: number;
  source: string;
}

export function EvaluationPanel({
  jobId,
  uploadId,
  videoTime,
  videoDuration,
  fps,
  trackIds,
  onSeek,
  onStep,
  onVideoRate,
}: {
  jobId: string | null;
  uploadId: string | null;
  videoTime: number;
  videoDuration: number | null;
  fps: number | null;
  trackIds: string[];
  onSeek: (time: number) => void;
  onStep: (direction: -1 | 1) => void;
  onVideoRate: (rate: 1 | 2 | 4) => void;
}) {
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [datasetId, setDatasetId] = useState("");
  const [report, setReport] = useState<EvaluationReport | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [videoId, setVideoId] = useState("clip");
  const [annotator, setAnnotator] = useState("");
  const [start, setStart] = useState("0");
  const [end, setEnd] = useState("1");
  const [activity, setActivity] = useState("unknown");
  const [license, setLicense] = useState("");
  const [provenance, setProvenance] = useState("");
  const [notes, setNotes] = useState("");
  const [identity, setIdentity] = useState("");
  const [visible, setVisible] = useState("unspecified");
  const [reviewed, setReviewed] = useState(false);
  const [sources, setSources] = useState<SourceRow[]>([]);
  const [queue, setQueue] = useState<QueueBody | null>(null);
  const [compareId, setCompareId] = useState("");
  const [comparison, setComparison] = useState<string | null>(null);
  const [trackId, setTrackId] = useState("");
  const [sessionId, setSessionId] = useState("");
  const [expectedZone, setExpectedZone] = useState("");
  const [saved, setSaved] = useState<SavedLabel[]>([]);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [rate, setRate] = useState<1 | 2 | 4>(1);

  async function reload() {
    const response = await fetch(apiUrl("/api/datasets"));
    if (!response.ok) return;
    const body = (await response.json()) as { datasets: DatasetRecord[] };
    setDatasets(body.datasets);
    if (!datasetId && body.datasets[0]) setDatasetId(body.datasets[0].id);
  }

  useEffect(() => {
    void reload();
    void fetch(apiUrl("/api/dataset-sources"))
      .then((response) => (response.ok ? response.json() : null))
      .then((body: { sources: SourceRow[] } | null) => setSources(body?.sources ?? []));
  }, []);

  useEffect(() => {
    if (!datasetId) {
      setQueue(null);
      return;
    }
    void fetch(apiUrl(`/api/datasets/${datasetId}/annotation-queue`))
      .then((response) => (response.ok ? response.json() : null))
      .then((body: QueueBody | null) => setQueue(body));
  }, [datasetId, message, report]);

  useEffect(() => {
    if (!datasetId) {
      setSaved([]);
      return;
    }
    void fetch(apiUrl(`/api/datasets/${datasetId}/annotations`))
      .then((response) => (response.ok ? response.json() : null))
      .then((body: { annotations?: SavedLabel[]; source?: string } | null) => {
        setSaved((body?.annotations ?? []).filter((item) => item.source === "human"));
      });
  }, [datasetId, message]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target;
      if (target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement) return;
      const action = annotationShortcut(event.key);
      if (!action) return;
      event.preventDefault();
      if (action === "mark-in") setStart(videoTime.toFixed(3));
      if (action === "mark-out") setEnd(videoTime.toFixed(3));
      if (action === "step-back") onStep(-1);
      if (action === "step-forward") onStep(1);
      if (action === "slower" || action === "faster") {
        const next = nextRate(rate, action);
        setRate(next);
        onVideoRate(next);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onStep, onVideoRate, rate, videoTime]);

  const selected = datasets.find((item) => item.id === datasetId) ?? null;

  useEffect(() => {
    if (!selected) return;
    const match = selected.videos.find((video) => video.uploadId === uploadId) ?? selected.videos[0];
    if (!match || videoId !== "clip") return;
    setVideoId(match.videoId);
    setLicense(match.license);
    setProvenance(match.provenance);
    setSessionId(match.sessionId ?? "");
  }, [selected, uploadId, videoId]);

  async function createDataset() {
    setMessage(null);
    const id = `set-${Date.now().toString(36)}`;
    const response = await fetch(apiUrl("/api/datasets"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id, name: "Local validation set", split: "test" }),
    });
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      setMessage(errorDetail(payload, "Dataset was not created"));
      return;
    }
    setDatasetId(id);
    await reload();
  }

  async function addVideo() {
    if (!datasetId) return;
    setMessage(null);
    if (provenance.trim().length < 2 || license.trim().length < 2 || sessionId.trim().length < 1) {
      setMessage(registrationPending(provenance, license) ?? "Enter a recording session id before registering this upload.");
      return;
    }
    const response = await fetch(apiUrl(`/api/datasets/${datasetId}/videos`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        videoId,
        uploadId,
        analysisId: jobId,
        provenance,
        license,
        sessionId: sessionId.trim(),
        cameraCharacter: "unspecified",
      }),
    });
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      setMessage(errorDetail(payload, "Video was not registered"));
      return;
    }
    await reload();
  }

  async function registerCommons() {
    setMessage(null);
    const created = await fetch(apiUrl("/api/datasets"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: COMMONS_MIG.datasetId, name: COMMONS_MIG.datasetName, split: "unassigned" }),
    });
    if (!created.ok && created.status !== 409) {
      setMessage(errorDetail(await created.json().catch(() => null), "Dataset was not created"));
      return;
    }
    const response = await fetch(apiUrl(`/api/datasets/${COMMONS_MIG.datasetId}/videos`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        videoId: COMMONS_MIG.videoId,
        uploadId: COMMONS_MIG.uploadId,
        analysisId: COMMONS_MIG.analysisId,
        sourceUrl: COMMONS_MIG.sourceUrl,
        provenance: COMMONS_MIG.provenance,
        license: COMMONS_MIG.license,
        sessionId: COMMONS_MIG.sessionId,
        durationSec: COMMONS_MIG.durationSec,
        recordingConditions: COMMONS_MIG.recordingConditions,
        cameraCharacter: "unknown",
      }),
    });
    const payload = await response.json().catch(() => null);
    if (!response.ok && response.status !== 409) {
      setMessage(errorDetail(payload, "The Commons clip was not registered"));
      return;
    }
    setDatasetId(COMMONS_MIG.datasetId);
    setVideoId(COMMONS_MIG.videoId);
    setProvenance(COMMONS_MIG.provenance);
    setLicense(COMMONS_MIG.license);
    setMessage("Commons clip registered. No activity label was created.");
    await reload();
  }

  async function addLabel() {
    if (!datasetId) return;
    setMessage(null);
    const blocked = labelReady(annotator, license, Number(start), Number(end));
    if (blocked) {
      setMessage(blocked);
      return;
    }
    const fields = {
      annotatorId: annotator.trim(),
      startTimestampSec: Number(start),
      endTimestampSec: Number(end),
      activity,
      license,
      notes,
      trackId: trackId || null,
      aircraftIdentity: identity || null,
      aircraftVisible: visible === "unspecified" ? null : visible === "visible",
      expectedZone: expectedZone.trim() || null,
      transitionReviewed: reviewed,
    };
    const body = JSON.stringify(editingId ? fields : { ...fields, videoId });
    const response = editingId
      ? await fetch(apiUrl(`/api/datasets/${datasetId}/annotations/${editingId}`), {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body,
        })
      : await fetch(apiUrl(`/api/datasets/${datasetId}/annotations`), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body,
        });
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      setMessage(errorDetail(payload, "Label was not saved"));
      return;
    }
    setEditingId(null);
    setMessage("Label saved. Classifier predictions were not used as the label.");
    setNotes("");
  }

  async function compare() {
    if (!report || !compareId) return;
    const response = await fetch(apiUrl(`/api/evaluations/compare?left=${report.id}&right=${compareId}`));
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      setComparison(errorDetail(payload, "Comparison did not run"));
      return;
    }
    const delta = (payload as { macroF1: { delta: number | null } }).macroF1.delta;
    setComparison(`Same classifier and thresholds. Macro F1 change ${formatMetric(delta)}. This is not a statistical claim.`);
  }

  async function evaluate() {
    if (!datasetId || !jobId) return;
    setMessage(null);
    const response = await fetch(apiUrl(`/api/datasets/${datasetId}/evaluations`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ analysisId: jobId, videoId, includeCameraDiagnostics: true }),
    });
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      setMessage(errorDetail(payload, "Evaluation did not run"));
      return;
    }
    setReport((payload as { report: EvaluationReport }).report);
  }

  const headline = accuracyHeadline(report?.accuracyEstablished ?? false, report?.labelCount ?? 0);
  const registeredHere = Boolean(selected?.videos.some((video) => video.uploadId === uploadId));
  const pending = registeredHere ? null : registrationPending(provenance, license);
  const visibleLabels = saved.filter((item) => item.videoId === videoId);
  const duration = videoDuration && videoDuration > 0 ? videoDuration : 0;

  return (
    <section className="flex h-full min-h-0 flex-col gap-3 overflow-auto border border-line bg-panel p-4" data-testid="evaluation-panel">
      <div>
        <p className="text-[11px] font-semibold uppercase tracking-[0.18em] text-muted">Evaluation</p>
        <h2 className="text-base font-semibold" data-testid="accuracy-headline">
          {headline}
        </h2>
      </div>
      <p className="text-xs text-muted">
        Enter labels before running evaluation. The form does not show classifier predictions. Takeoff and landing candidates are not verified operations.
      </p>
      <DetectionSciencePanel />
      <div className="space-y-1 text-xs" data-testid="source-catalog">
        <p className="text-muted">Investigated sources. None of these archives was downloaded, and none supplies the activity labels.</p>
        {sources.map((source) => (
          <p key={source.id}>
            {source.name}. Downloaded: {source.downloaded ? "yes" : "no"}. {source.suitability}
          </p>
        ))}
      </div>
      <div className="flex flex-wrap gap-2 text-sm">
        <button type="button" className="rounded-lg border border-line px-2 py-1" onClick={() => void createDataset()}>
          New dataset
        </button>
        <select className="rounded-lg border border-line bg-transparent px-2 py-1" value={datasetId} onChange={(event) => setDatasetId(event.target.value)}>
          <option value="">No dataset</option>
          {datasets.map((item) => (
            <option key={item.id} value={item.id}>
              {item.name} · {item.split}
            </option>
          ))}
        </select>
      </div>
      <div className="grid gap-2 text-xs">
        <p className="text-muted" data-testid="benchmark-coverage">
          {benchmarkCoverage(selected?.videos.length ?? 0, visibleLabels.length)}
        </p>
        {pending ? <p data-testid="registration-pending">{pending}</p> : null}
        {uploadId === COMMONS_MIG.uploadId ? (
          <button type="button" data-testid="register-commons" className="rounded-lg border border-line px-2 py-1 text-left" onClick={() => void registerCommons()}>
            Register the stored Commons clip
          </button>
        ) : null}
        {queue ? (
          <p data-testid="annotation-queue">
            {milestoneText(queue.independentLabelCount, queue.sessionCount, queue.milestoneMet)} Unlabeled videos {queue.unlabeledVideos}. Predictions included:{" "}
            {queue.predictionsIncluded ? "yes" : "no"}.
          </p>
        ) : null}
        {queue?.items.map((item) => (
          <p key={item.videoId}>
            {item.videoId} · {item.annotationStatus} · {item.labelCount} labels. {item.pendingReason}
          </p>
        ))}
        <input className="rounded border border-line bg-transparent px-2 py-1" placeholder="Video id" value={videoId} onChange={(event) => setVideoId(event.target.value)} />
        <input className="rounded border border-line bg-transparent px-2 py-1" placeholder="Provenance. Do not invent a source." value={provenance} onChange={(event) => setProvenance(event.target.value)} />
        <input className="rounded border border-line bg-transparent px-2 py-1" placeholder="License. Do not guess." value={license} onChange={(event) => setLicense(event.target.value)} />
        <input className="rounded border border-line bg-transparent px-2 py-1" aria-label="Recording session" placeholder="Recording session id" value={sessionId} onChange={(event) => setSessionId(event.target.value)} />
        <p className="text-muted">
          A second recording uses Browse MP4, then Register the open upload. Type the source, the license, and a recording session id. Nothing is downloaded from here.
        </p>
        <button type="button" className="rounded-lg border border-line px-2 py-1 text-left" onClick={() => void addVideo()} disabled={!datasetId || !uploadId}>
          Register the open upload
        </button>
        <div className="grid grid-cols-2 gap-2">
          <input className="rounded border border-line bg-transparent px-2 py-1" placeholder="Annotator id" value={annotator} onChange={(event) => setAnnotator(event.target.value)} />
          <select className="rounded border border-line bg-transparent px-2 py-1" value={activity} onChange={(event) => setActivity(event.target.value)}>
            {["parked", "taxiing", "takeoff", "landing", "unknown", "ambiguous"].map((label) => (
              <option key={label}>{label}</option>
            ))}
          </select>
          <input className="rounded border border-line bg-transparent px-2 py-1" value={start} onChange={(event) => setStart(event.target.value)} aria-label="Label start" />
          <input className="rounded border border-line bg-transparent px-2 py-1" value={end} onChange={(event) => setEnd(event.target.value)} aria-label="Label end" />
          <select className="rounded border border-line bg-transparent px-2 py-1" aria-label="Tracker id" value={trackId} onChange={(event) => setTrackId(event.target.value)}>
            <option value="">Tracker id, not an identity</option>
            {trackIds.map((id) => (
              <option key={id} value={id}>
                Tracker {id}
              </option>
            ))}
          </select>
          <input className="rounded border border-line bg-transparent px-2 py-1" placeholder="Aircraft identity, separate from the tracker id" value={identity} onChange={(event) => setIdentity(event.target.value)} />
          <select className="rounded border border-line bg-transparent px-2 py-1" aria-label="Aircraft visible" value={visible} onChange={(event) => setVisible(event.target.value)}>
            <option value="unspecified">visibility unspecified</option>
            <option value="visible">aircraft visible</option>
            <option value="absent">no aircraft</option>
          </select>
          <input className="rounded border border-line bg-transparent px-2 py-1" aria-label="Expected zone" placeholder="Expected zone id, optional" value={expectedZone} onChange={(event) => setExpectedZone(event.target.value)} />
        </div>
        <input className="rounded border border-line bg-transparent px-2 py-1" placeholder="Notes. Required when the interval is ambiguous." value={notes} onChange={(event) => setNotes(event.target.value)} />
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={reviewed} onChange={(event) => setReviewed(event.target.checked)} />
          Transition reviewed
        </label>
        <div className="flex flex-wrap gap-2">
          <button type="button" className="rounded border border-line px-2 py-1" onClick={() => setStart(videoTime.toFixed(3))}>
            Mark start {formatClock(videoTime)}
          </button>
          <button type="button" className="rounded border border-line px-2 py-1" onClick={() => setEnd(videoTime.toFixed(3))}>
            Mark end
          </button>
          <button type="button" className="rounded border border-line px-2 py-1" onClick={() => onStep(-1)}>
            −1 frame
          </button>
          <button type="button" className="rounded border border-line px-2 py-1" onClick={() => onStep(1)}>
            +1 frame
          </button>
        </div>
        <p className="text-muted">
          Keys: [ mark start, ] mark end, comma and period step one frame{fps ? ` at ${fps.toFixed(2)} fps` : ""}. Tracker ids can fragment and are not the aircraft identity. Speed follows the video, not the Harborfield clock.
        </p>
        <div className="relative h-3 rounded bg-line" data-testid="annotation-boundaries">
          {visibleLabels.map((label) => {
            const box = boundaryStyle(label.startTimestampSec, label.endTimestampSec, duration);
            if (!box) return null;
            return (
              <button
                key={label.id}
                type="button"
                title={`${label.activity} ${label.aircraftIdentity ?? "no identity"}`}
                className="absolute top-0 h-3 bg-cyan/70"
                style={box}
                onClick={() => onSeek(label.startTimestampSec)}
              />
            );
          })}
        </div>
        {visibleLabels.map((label) => (
          <button
            key={label.id}
            type="button"
            className="text-left text-cyan"
            onClick={() => {
              const draft = resumeFields(label);
              setEditingId(draft.editingId);
              setVideoId(draft.videoId);
              setActivity(draft.activity);
              setStart(draft.start);
              setEnd(draft.end);
              setTrackId(draft.trackId);
              setIdentity(draft.identity);
              setAnnotator(draft.annotator);
              setNotes(draft.notes);
              setLicense(draft.license);
              setVisible(draft.visible);
              setReviewed(draft.reviewed);
              setExpectedZone(draft.expectedZone);
              onSeek(label.startTimestampSec);
            }}
          >
            {formatClock(label.startTimestampSec)}–{formatClock(label.endTimestampSec)} {label.activity} identity {label.aircraftIdentity ?? "unset"} tracker {label.trackId ?? "unset"} v{label.annotationVersion}
          </button>
        ))}
        <button type="button" className="rounded-lg border border-line px-2 py-1 text-left" onClick={() => void addLabel()} disabled={!datasetId}>
          Save human label
        </button>
        <button type="button" data-testid="run-evaluation" className="rounded-lg border border-cyan px-2 py-1 text-left text-cyan" onClick={() => void evaluate()} disabled={!datasetId || !jobId}>
          Run evaluation
        </button>
      </div>
      {message ? <p className="text-xs text-muted">{message}</p> : null}
      {report ? (
        <div className="space-y-2 text-xs" data-testid="evaluation-report">
          <p>
            {report.detectorVersion} / {report.detectorWeights} / {report.tracker} / {report.classifierVersion} / {report.protocolVersion}
          </p>
          <p className="break-all text-muted">Fingerprint {report.fingerprint}</p>
          <p>
            Labels {report.labelCount} · predictions {report.predictionCount} · macro F1 {formatMetric(report.combined.macroF1)} · abstention{" "}
            {formatMetric(report.combined.abstentionRate)} · coverage {formatMetric(report.combined.predictionCoverage)} · false-positive events{" "}
            {formatMetric(report.combined.falsePositiveEventRate)} · timing {formatMetric(report.combined.medianStartErrorSec)}
          </p>
          <p>Class counts: {Object.entries(report.classDistribution).map(([name, count]) => `${name} ${count}`).join(", ") || "none"}</p>
          <table className="w-full border-collapse text-left">
            <thead>
              <tr>
                <th>Class</th>
                <th>Support</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1</th>
              </tr>
            </thead>
            <tbody>
              {CLASSES.map((name) => {
                const row = report.combined.perClass[name];
                return (
                  <tr key={name}>
                    <td>{name}</td>
                    <td>{row?.support ?? 0}</td>
                    <td>{formatMetric(row?.precision ?? null)}</td>
                    <td>{formatMetric(row?.recall ?? null)}</td>
                    <td>{formatMetric(row?.f1 ?? null)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <div data-testid="failure-categories">
            {Object.entries(report.failureCounts).map(([name, count]) => (
              <p key={name}>
                {name} {count}
              </p>
            ))}
          </div>
          <ul>
            {(report.failures ?? []).map((failure, index) => (
              <li key={`${failure.category}-${failure.startTimestampSec}-${index}`}>
                <button type="button" className="text-left text-cyan" onClick={() => onSeek(failure.startTimestampSec)}>
                  {formatClock(failure.startTimestampSec)} {failure.category}. Human {failure.truth ?? "—"} / prediction {failure.predicted ?? "—"}. Tracker {failure.trackId ?? "—"} is not an identity. Observations {failure.trackObservations ?? "—"}. Zone {failure.associatedZone ?? "—"}.
                </button>
                <span className="text-muted"> {failure.evidence} Opening this timestamp does not change the stored label.</span>
              </li>
            ))}
          </ul>
          <div className="flex gap-2">
            <input className="rounded border border-line bg-transparent px-2 py-1" placeholder="Other evaluation id" value={compareId} onChange={(event) => setCompareId(event.target.value)} />
            <button type="button" className="rounded border border-line px-2 py-1" onClick={() => void compare()}>
              Compare
            </button>
          </div>
          {comparison ? <p>{comparison}</p> : null}
          <div data-testid="confusion-matrix">
            {CLASSES.map((truth) => (
              <p key={truth}>
                {truth}: {CLASSES.map((predicted) => `${predicted} ${report.combined.confusion[truth]?.[predicted] ?? 0}`).join(" · ")}
              </p>
            ))}
          </div>
          {report.camera ? <p>{report.camera.note} Estimate {report.camera.estimate}. Compensation applied: false.</p> : null}
          <ul>
            {report.errors.map((error, index) => (
              <li key={`${error.kind}-${error.startTimestampSec}-${index}`}>
                <button type="button" className="text-left text-cyan" onClick={() => onSeek(error.startTimestampSec)}>
                  {formatClock(error.startTimestampSec)} {error.kind} {error.truth ?? "—"} / {error.predicted ?? "—"} track {error.trackId ?? "—"}
                </button>
              </li>
            ))}
          </ul>
          <p className="text-muted">{report.limitation}</p>
          <a className="text-cyan" href={apiUrl(`/api/evaluations/${report.id}/report.txt`)}>
            Text report
          </a>
        </div>
      ) : (
        <p className="text-xs text-muted">No evaluation has been run for this view. Missing labels do not produce an accuracy number.</p>
      )}
    </section>
  );
}
