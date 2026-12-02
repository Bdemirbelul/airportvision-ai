import { useEffect, useRef, useState, type ReactNode, type RefObject } from "react";
import { DetectionOverlay } from "./DetectionOverlay.tsx";
import { SegmentationLegend, SegmentationOverlay, useSegmentationIndex } from "./SegmentationOverlay.tsx";
import { CalibrationLayer } from "./CalibrationWorkspace.tsx";
import { ZoneLayer, ZonePanel } from "./ZoneEditor.tsx";
import { useAnalysis, type ContinuityReport } from "../hooks/useAnalysis.ts";
import { useAnnotatedExport, type ExportMode } from "../hooks/useAnnotatedExport.ts";
import type { MediaContext, useHomography } from "../hooks/useHomography.ts";
import { useZones } from "../hooks/useZones.ts";
import { apiUrl } from "../lib/api.ts";
import {
  DETECTOR_MODELS,
  DETECTOR_SIZES,
  SCENE_CATEGORIES,
  detectorFromRuntime,
  detectorLabel,
  validateDetectorConfig,
  type AnalysisMode,
  type DetectorConfig,
  type DetectorImageSize,
  type DetectorWeights,
} from "../lib/detectorConfig.ts";
import { DEFAULT_SCENE_LAYERS, filteredDetections, filteredTracks, type SceneLayers } from "../lib/sceneLayers.ts";
import { sceneInventory } from "../lib/sceneInventory.ts";
import { analysisProgressLabel, sampleTolerance, visibleDetections, visibleTracks, type ViewMode } from "../lib/detectionOverlay.ts";
import { errorDetail, validateMp4 } from "../lib/upload.ts";
import { formatClock } from "../lib/format.ts";
import type { VideoBindings } from "../hooks/useTimeline.ts";
import type { UploadResponse } from "../types/api.ts";
import type { RuntimeConfig } from "../types/pipeline.ts";

interface VideoPanelProps {
  videoRef: RefObject<HTMLVideoElement | null>;
  bindings: VideoBindings;
  scenarioTime: number;
  videoTime: number;
  mode: ViewMode;
  onMode: (mode: ViewMode) => void;
  onVideoTime: (time: number) => void;
  maxUploadBytes: number;
  onMedia?: (media: MediaContext) => void;
  onAnnotationContext?: (context: { fps: number | null; trackIds: string[] }) => void;
  calibration?: ReturnType<typeof useHomography> | null;
  footer?: ReactNode;
  eventsSlot?: ReactNode;
  canvasSlot?: ReactNode;
  variant?: "video" | "settings";
  onSession?: (session: { fileName: string | null; status: string | null }) => void;
}

interface StoredJob {
  id: string;
  uploadId: string;
  status: string;
  createdAt: string;
  weights: string;
  confidence: number;
  imageSize: number;
  frameWidth: number | null;
  frameHeight: number | null;
  fps: number | null;
}

function exportModeLabel(mode: ExportMode): string {
  if (mode === "tracks") return "Detection + Tracking";
  if (mode === "segmentation") return "Semantic Segmentation";
  if (mode === "combined") return "Combined Analysis";
  return "Detection Only";
}

type StoreState =
  | { kind: "idle" }
  | { kind: "uploading" }
  | { kind: "stored"; upload: UploadResponse }
  | { kind: "failed"; message: string };

export function VideoPanel({
  videoRef,
  bindings,
  scenarioTime,
  videoTime,
  mode,
  onMode,
  onVideoTime,
  maxUploadBytes,
  onMedia,
  onAnnotationContext,
  calibration = null,
  footer = null,
  eventsSlot = null,
  canvasSlot = null,
  variant = "video",
  onSession,
}: VideoPanelProps) {
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [sourceUrl, setSourceUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [store, setStore] = useState<StoreState>({ kind: "idle" });
  const [dragging, setDragging] = useState(false);
  const [playbackError, setPlaybackError] = useState<string | null>(null);
  const [catalog, setCatalog] = useState<StoredJob[]>([]);
  const [catalogTick, setCatalogTick] = useState(0);
  const [comparison, setComparison] = useState<ContinuityReport[]>([]);
  const [detector, setDetector] = useState<DetectorConfig | null>(null);
  const analysis = useAnalysis();
  const annotatedExport = useAnnotatedExport(analysis.job?.status === "completed" ? analysis.job.id : null);
  const [exportMode, setExportMode] = useState<ExportMode>("tracks");
  const [includeZones, setIncludeZones] = useState(false);
  const [overlayOutput, setOverlayOutput] = useState<"yolo" | "segmentation" | "combined">("yolo");
  const [segmentationOpacity, setSegmentationOpacity] = useState(0.45);
  const [layers, setLayers] = useState<SceneLayers>(DEFAULT_SCENE_LAYERS);
  const preserveJob = useRef(false);
  const pendingAnalysisId = useRef<string | null>(null);
  const [runtime, setRuntime] = useState<RuntimeConfig | null>(null);
  const [runtimeError, setRuntimeError] = useState<string | null>(null);
  const [runtimeLoading, setRuntimeLoading] = useState(true);
  const [runtimeReload, setRuntimeReload] = useState(0);
  const [playingAnnotated, setPlayingAnnotated] = useState(false);
  const [inspectorTab, setInspectorTab] = useState<"objects" | "layers" | "events" | "properties">("objects");
  const [drawerOpen, setDrawerOpen] = useState(false);
  const ownedBlobs = useRef<string[]>([]);
  const limitMb = Math.floor(maxUploadBytes / (1024 * 1024));
  const uploadId = store.kind === "stored" ? store.upload.id : null;
  const spatial = useZones(uploadId, analysis.job?.id ?? null, analysis.job?.status ?? null);

  useEffect(() => {
    const blobs = ownedBlobs.current;
    return () => {
      for (const url of blobs) URL.revokeObjectURL(url);
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    const loadRuntime = () => {
      setRuntimeLoading(true);
      void fetch(apiUrl("/api/pipeline/runtime"))
        .then(async (response) => {
          if (!response.ok) throw new Error(`Server configuration request failed (${response.status})`);
          return (await response.json()) as RuntimeConfig;
        })
        .then((body) => {
          if (cancelled) return;
          const resolved = detectorFromRuntime(body);
          if (typeof resolved === "string") {
            setRuntime(body);
            setDetector(null);
            setRuntimeError(resolved);
          } else {
            setRuntime(body);
            setDetector(resolved);
            setRuntimeError(null);
          }
        })
        .catch((error: unknown) => {
          if (cancelled) return;
          setRuntime(null);
          setDetector(null);
          setRuntimeError(error instanceof Error ? error.message : "Server configuration could not be loaded.");
        })
        .finally(() => {
          if (!cancelled) setRuntimeLoading(false);
        });
    };
    loadRuntime();
    return () => {
      cancelled = true;
    };
  }, [runtimeReload]);

  useEffect(() => {
    if (preserveJob.current) {
      preserveJob.current = false;
      onMode("tracks");
      return;
    }
    const queued = pendingAnalysisId.current;
    pendingAnalysisId.current = null;
    if (queued) {
      void analysis.attach(queued);
      onMode("tracks");
      return;
    }
    analysis.reset();
    setPlayingAnnotated(false);
    onMode("simulation");
  }, [uploadId, analysis.reset, analysis.attach, onMode]);

  useEffect(() => {
    const width = store.kind === "stored" ? (store.upload.probe?.width ?? null) : null;
    const height = store.kind === "stored" ? (store.upload.probe?.height ?? null) : null;
    onMedia?.({
      uploadId,
      jobId: analysis.job?.id ?? null,
      jobStatus: analysis.job?.status ?? null,
      cameraWidth: width,
      cameraHeight: height,
    });
  }, [onMedia, uploadId, analysis.job?.id, analysis.job?.status, store]);

  useEffect(() => {
    const trackIds = [...new Set(analysis.tracks.map((track) => track.trackId))].sort((left, right) => left.localeCompare(right, undefined, { numeric: true }));
    onAnnotationContext?.({ fps: analysis.job?.fps ?? null, trackIds });
  }, [onAnnotationContext, analysis.job?.fps, analysis.tracks]);

  useEffect(() => {
    if (analysis.job?.status === "completed") setCatalogTick((value) => value + 1);
  }, [analysis.job?.id, analysis.job?.status]);

  useEffect(() => {
    let cancelled = false;
    void fetch(apiUrl("/api/analyses"))
      .then(async (response) => (response.ok ? response.json() : { jobs: [] }))
      .then((body: { jobs?: StoredJob[] }) => {
        if (!cancelled) setCatalog((body.jobs ?? []).filter((job) => job.status === "completed"));
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [catalogTick]);

  useEffect(() => {
    if (!uploadId) {
      setComparison([]);
      return;
    }
    const jobs = catalog.filter((item) => item.uploadId === uploadId);
    let cancelled = false;
    void Promise.all(
      jobs.map(async (item) => {
        const response = await fetch(apiUrl(`/api/analysis/${item.id}/continuity`));
        if (!response.ok) return null;
        return (await response.json()) as ContinuityReport;
      }),
    ).then((rows) => {
      if (!cancelled) setComparison(rows.filter((row): row is ContinuityReport => row !== null));
    });
    return () => {
      cancelled = true;
    };
  }, [uploadId, catalog]);

  async function useFile(file: File) {
    const problem = validateMp4(file, maxUploadBytes);
    if (problem) {
      setStore({ kind: "failed", message: problem });
      return;
    }
    const url = URL.createObjectURL(file);
    for (const old of ownedBlobs.current) URL.revokeObjectURL(old);
    ownedBlobs.current = [url];
    setSourceUrl(url);
    setVideoUrl(url);
    setFileName(file.name);
    setPlaybackError(null);
    setStore({ kind: "uploading" });
    try {
      const body = new FormData();
      body.append("file", file);
      const response = await fetch(apiUrl("/api/uploads"), { method: "POST", body });
      const payload: unknown = await response.json().catch(() => null);
      if (!response.ok) throw new Error(errorDetail(payload, "Upload failed"));
      const uploaded = payload as UploadResponse;
      pendingAnalysisId.current = uploaded.analysisId ?? null;
      setPlayingAnnotated(false);
      setStore({ kind: "stored", upload: uploaded });
    } catch (error) {
      setStore({
        kind: "failed",
        message: error instanceof Error ? error.message : "Upload failed",
      });
    }
  }

  async function openStored(jobId: string) {
    const job = catalog.find((item) => item.id === jobId);
    if (!job) return;
    preserveJob.current = true;
    const url = apiUrl(`/api/uploads/${job.uploadId}`);
    for (const old of ownedBlobs.current) URL.revokeObjectURL(old);
    ownedBlobs.current = [];
    setSourceUrl(url);
    setVideoUrl(url);
    setFileName(job.id);
    setPlaybackError(null);
    setStore({
      kind: "stored",
      upload: {
        id: job.uploadId,
        filename: `${job.uploadId}.mp4`,
        sizeBytes: 0,
        contentType: "video/mp4",
        createdAt: job.createdAt,
        isSimulated: false,
        analyzed: false,
        message: "Opened a stored analysis. Detection was not run again.",
        probe:
          job.frameWidth && job.frameHeight && job.fps
            ? { width: job.frameWidth, height: job.frameHeight, fps: job.fps, frameCount: 0, durationSec: null }
            : null,
        probeWarning: null,
      },
    });
    try {
      await analysis.attach(job.id);
    } catch {
      // The hook stores the message.
    }
  }

  async function loadSample() {
    setStore({ kind: "uploading" });
    try {
      const response = await fetch("/samples/test-pattern.mp4");
      if (!response.ok) throw new Error("The generated test pattern is not in frontend/public/samples.");
      const blob = await response.blob();
      await useFile(new File([blob], "test-pattern.mp4", { type: blob.type || "video/mp4" }));
    } catch (error) {
      setStore({
        kind: "failed",
        message: error instanceof Error ? error.message : "The test pattern could not be loaded",
      });
    }
  }

  async function analyze() {
    if (!uploadId || !detector) return;
    const problem = validateDetectorConfig(detector);
    if (problem) return;
    onMode("tracks");
    try {
      await analysis.start(uploadId, detector);
    } catch {
      // The hook stores the message for the alert below.
    }
  }

  const duration = videoRef.current?.duration;
  const ahead = typeof duration === "number" && Number.isFinite(duration) && scenarioTime > duration + 0.2;
  const job = analysis.job;
  useEffect(() => {
    if (!job || job.status !== "completed") return;
    if ((job.segmentationFrames ?? 0) > 0 && job.analysisMode === "segmentation") setOverlayOutput("segmentation");
    else if ((job.segmentationFrames ?? 0) > 0) setOverlayOutput("combined");
    else setOverlayOutput("yolo");
  }, [job]);
  const busy = job?.status === "queued" || job?.status === "running";
  const exportBusy = annotatedExport.job?.status === "queued" || annotatedExport.job?.status === "running" || job?.exportStatus === "queued" || job?.exportStatus === "running";
  useEffect(() => {
    if (job?.exportId) annotatedExport.watch(job.exportId);
  }, [job?.exportId, annotatedExport.watch]);
  useEffect(() => {
    if (annotatedExport.job?.status !== "completed" || !annotatedExport.job.id) return;
    const url = apiUrl(`/api/exports/${annotatedExport.job.id}/file`);
    setVideoUrl(url);
    setPlayingAnnotated(true);
    onMode("tracks");
  }, [annotatedExport.job?.status, annotatedExport.job?.id, onMode]);
  const hasSegmentation = (job?.segmentationFrames ?? 0) > 0 && job?.status === "completed";
  const segmentationIndex = useSegmentationIndex(hasSegmentation ? job?.id ?? null : null, hasSegmentation);
  const showOverlay =
    !playingAnnotated &&
    (mode === "detector" || mode === "tracks" || mode === "zones" || mode === "scene") &&
    (job?.status === "running" || job?.status === "completed");
  const showSegmentation = !playingAnnotated && hasSegmentation && overlayOutput !== "yolo" && mode !== "simulation";
  const showBoxes = showOverlay && overlayOutput !== "segmentation";
  const maxGapSec = job?.fps && job.fps > 0 ? ((job.trackBuffer ?? 30) * job.frameStride) / job.fps : 1;
  const modeLabel =
    mode === "scene" ? "Scene" : mode === "zones" ? "Zones" : mode === "tracks" ? "Tracks" : mode === "detector" ? "Detector" : "Simulation";
  const sceneDetections = filteredDetections(analysis.detections, layers, mode === "scene");
  const sceneTracks = filteredTracks(analysis.tracks, layers, mode === "scene");
  const inventory = sceneInventory(analysis.tracks, spatial.associations);
  const tolerance = sampleTolerance(job?.outputStride ?? job?.frameStride ?? 1, job?.fps ?? null);
  const boxCount = visibleDetections(mode, analysis.detections, videoTime, tolerance).length;
  const visibleTrackCount = visibleTracks(mode, analysis.tracks, videoTime, tolerance).length;
  const classSummary = Object.entries(analysis.statistics?.classCounts ?? [])
    .map(([name, count]) => `${name} ${count}`)
    .join(", ");
  const trackIdList = [...new Set(analysis.tracks.map((track) => track.trackId))].sort((left, right) =>
    left.localeCompare(right, undefined, { numeric: true }),
  );
  const detectorProblem = detector ? validateDetectorConfig(detector) : runtimeError ?? "Server configuration has not loaded.";
  const annotatedReady = annotatedExport.job?.status === "completed" && Boolean(annotatedExport.job.id);
  const statusLabel =
    store.kind === "uploading"
      ? "Uploading"
      : busy
        ? "Analyzing"
        : exportBusy
          ? "Exporting"
          : job?.status === "completed"
            ? "Analysis complete"
            : job?.status === "failed"
              ? "Analysis failed"
              : null;
  useEffect(() => {
    onSession?.({ fileName, status: statusLabel });
  }, [fileName, statusLabel, onSession]);

  function showOriginal() {
    if (!sourceUrl) return;
    setVideoUrl(sourceUrl);
    setPlayingAnnotated(false);
  }

  function showAnnotated() {
    if (!annotatedExport.job?.id || annotatedExport.job.status !== "completed") return;
    setVideoUrl(apiUrl(`/api/exports/${annotatedExport.job.id}/file`));
    setPlayingAnnotated(true);
  }

  const tab = inspectorTab;
  useEffect(() => {
    if (variant === "settings") setInspectorTab("properties");
  }, [variant]);

  return (
    <section className={`relative grid h-full min-h-0 grid-cols-1 overflow-hidden bg-bg ${variant === "settings" ? "" : "min-[1100px]:grid-cols-[minmax(0,1fr)_320px]"}`}>
      <div className="flex min-h-0 min-w-0 flex-col overflow-auto">
      {variant === "settings" ? canvasSlot : null}
      <div className={variant === "settings" ? "hidden" : "contents"}>
      <div className="flex w-full min-w-0 flex-wrap items-center justify-between gap-2 px-3 py-2">
        <p className="truncate text-xs text-muted">{fileName ?? "No video"}</p>
        <div className="flex max-w-full min-w-0 flex-wrap rounded-md border border-line bg-panel p-0.5 text-xs" role="group" aria-label="Video view mode">
          <button
            type="button"
            data-testid="mode-simulation"
            aria-pressed={mode === "simulation"}
            onClick={() => onMode("simulation")}
            className={`rounded-md px-2 py-1 ${mode === "simulation" ? "bg-amber/20 text-amber" : "text-muted"}`}
          >
            Simulation
          </button>
          <button
            type="button"
            data-testid="mode-detector"
            aria-pressed={mode === "detector"}
            onClick={() => onMode("detector")}
            className={`rounded-md px-2 py-1 ${mode === "detector" ? "bg-cyan/20 text-cyan" : "text-muted"}`}
          >
            Detector
          </button>
          <button
            type="button"
            data-testid="mode-tracks"
            aria-pressed={mode === "tracks"}
            onClick={() => onMode("tracks")}
            className={`rounded-md px-2 py-1 ${mode === "tracks" ? "bg-ok/20 text-ok" : "text-muted"}`}
          >
            Tracks
          </button>
          <button
            type="button"
            data-testid="mode-zones"
            aria-pressed={mode === "zones"}
            onClick={() => onMode("zones")}
            className={`rounded-md px-2 py-1 ${mode === "zones" ? "bg-violet/20 text-violet" : "text-muted"}`}
          >
            Zones
          </button>
          <button
            type="button"
            data-testid="mode-scene"
            aria-pressed={mode === "scene"}
            onClick={() => onMode("scene")}
            className={`rounded-md px-2 py-1 ${mode === "scene" ? "bg-cyan/20 text-cyan" : "text-muted"}`}
          >
            Scene
          </button>
        </div>
      </div>
      <div
        className={`relative mx-3 min-h-[200px] flex-1 overflow-hidden rounded-md border border-dashed ${videoUrl ? "bg-black" : "bg-panel"} ${dragging ? "border-cyan" : "border-line"}`}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          const file = event.dataTransfer.files[0];
          if (file) void useFile(file);
        }}
      >
        {videoUrl ? (
          <video
            ref={videoRef}
            data-testid="video-player"
            className="h-full w-full bg-black object-contain"
            src={videoUrl}
            controls
            playsInline
            preload="metadata"
            onTimeUpdate={(event) => onVideoTime(event.currentTarget.currentTime)}
            onPlay={bindings.onPlay}
            onPause={bindings.onPause}
            onSeeked={(event) => {
              onVideoTime(event.currentTarget.currentTime);
              bindings.onSeeked();
            }}
            onLoadedMetadata={bindings.onLoadedMetadata}
            onEnded={bindings.onEnded}
            onError={() => setPlaybackError("This browser could not decode that MP4. Use an H.264 file.")}
          />
        ) : (
          <div className="grid h-full place-items-center px-6 text-center">
            <div>
              <p className="text-sm font-medium">No surveillance video loaded</p>
              <p className="mt-1 text-xs text-muted">
                Drop an MP4 here, or browse. Files up to {limitMb} MB are analyzed automatically from the server
                configuration. The map stays on the scripted scenario.
              </p>
            </div>
          </div>
        )}
        <SegmentationOverlay
          videoRef={videoRef}
          jobId={job?.id ?? null}
          index={segmentationIndex}
          active={showSegmentation}
          opacity={segmentationOpacity}
          fps={job?.fps ?? null}
          stride={job?.segmentationStride ?? 4}
        />
        <DetectionOverlay
          videoRef={videoRef}
          detections={sceneDetections}
          tracks={sceneTracks}
          mode={mode}
          frameStride={job?.outputStride ?? job?.frameStride ?? 1}
          fps={job?.fps ?? null}
          maxGapSec={maxGapSec}
          active={showBoxes}
          associations={spatial.associations}
          showTrails={mode !== "scene" || layers.trails}
          showZoneNames={mode === "scene" && layers.zoneNames}
        />
        <ZoneLayer
          videoRef={videoRef}
          spatial={spatial}
          active={(mode === "zones" || (mode === "scene" && layers.infrastructure)) && Boolean(videoUrl)}
        />
        {videoUrl && calibration ? <CalibrationLayer videoRef={videoRef} calibration={calibration} /> : null}
      </div>
      <div className="flex shrink-0 flex-wrap gap-2 px-3 py-2">
        <label className="cursor-pointer rounded-lg bg-cyan px-3 py-2 text-sm font-semibold text-bg">
          Browse MP4
          <input
            data-testid="upload-input"
            className="sr-only"
            type="file"
            accept="video/mp4,.mp4"
            onChange={(event) => {
              const file = event.target.files?.[0];
              if (file) void useFile(file);
              event.target.value = "";
            }}
          />
        </label>
        <button type="button" onClick={() => void loadSample()} className="rounded-lg border border-line px-3 py-2 text-sm">
          Use test pattern
        </button>
        <label className="rounded-lg border border-line px-3 py-2 text-sm">
          Open stored analysis
          <select
            data-testid="open-analysis"
            className="ml-2 bg-transparent"
            defaultValue=""
            onChange={(event) => {
              if (event.target.value) void openStored(event.target.value);
            }}
          >
            <option value="">Select a completed job</option>
            {catalog.map((item) => (
              <option key={item.id} value={item.id}>
                {item.id.slice(0, 8)} · {detectorLabel(item.weights)} {item.imageSize} · {item.uploadId.slice(0, 8)}
              </option>
            ))}
          </select>
        </label>
        {busy ? (
          <button type="button" onClick={() => void analysis.cancel()} className="rounded-lg border border-line px-3 py-2 text-sm">
            Cancel
          </button>
        ) : null}
        {job?.status === "failed" ? (
          <button type="button" data-testid="retry-analysis" onClick={() => void analysis.retry()} className="rounded-lg border border-line px-3 py-2 text-sm">
            Retry failed analysis
          </button>
        ) : null}
        <div className="ml-auto flex rounded-md border border-line bg-panel p-0.5 text-xs" role="group" aria-label="Video source">
          <button type="button" aria-pressed={!playingAnnotated} disabled={!sourceUrl} onClick={showOriginal} className={`rounded px-2 py-1 disabled:opacity-40 ${!playingAnnotated ? "bg-[#eff6ff] text-cyan" : "text-muted"}`}>
            Original
          </button>
          <button type="button" aria-pressed={playingAnnotated} disabled={!annotatedReady} onClick={showAnnotated} className={`rounded px-2 py-1 disabled:opacity-40 ${playingAnnotated ? "bg-[#eff6ff] text-cyan" : "text-muted"}`}>
            Annotated
          </button>
        </div>
        <button
          type="button"
          className="rounded-md border border-line bg-panel px-2 py-1 text-xs"
          onClick={() => void videoRef.current?.requestFullscreen?.()}
          disabled={!videoUrl}
        >
          Fullscreen
        </button>
      </div>
      {playingAnnotated ? (
        <p className="px-3 pb-2 text-xs text-muted">
          Detection boxes, track ids, segmentation, and activity marks in this file are rendered into the MP4. Switch to Original to use the live overlay modes.
        </p>
      ) : null}
      {footer}
      </div>
      </div>
      <button
        type="button"
        className="absolute bottom-3 right-3 z-30 rounded-md border border-line bg-panel px-2 py-1 text-xs min-[1100px]:hidden"
        onClick={() => setDrawerOpen((open) => !open)}
      >
        {drawerOpen ? "Hide inspector" : "Inspector"}
      </button>
      <aside className={`flex min-h-0 flex-col overflow-hidden border-line bg-panel max-[1099px]:absolute max-[1099px]:inset-x-0 max-[1099px]:bottom-0 max-[1099px]:z-20 max-[1099px]:max-h-[70vh] max-[1099px]:border-t min-[1100px]:border-l ${drawerOpen ? "" : "max-[1099px]:hidden"}`}>
        <div className="flex shrink-0 gap-1 border-b border-line p-2 text-xs" role="tablist" aria-label="Inspector">
          {(["objects", "layers", "events", "properties"] as const).map((item) => (
            <button
              key={item}
              type="button"
              role="tab"
              aria-selected={tab === item}
              onClick={() => setInspectorTab(item)}
              className={`rounded px-2 py-1 capitalize ${tab === item ? "bg-[#eff6ff] text-cyan" : "text-muted"}`}
            >
              {item}
            </button>
          ))}
        </div>
        <div className="min-h-0 flex-1 overflow-auto">
        <div hidden={tab !== "properties"}>
      <details className="m-3 rounded-md border border-line px-3 py-2" data-testid="advanced-settings" open={variant === "settings" || undefined}>
        <summary className="cursor-pointer text-sm font-semibold">Advanced settings</summary>
        <p className="mt-2 text-xs text-muted" data-testid="server-configuration">
          {runtimeLoading
            ? "Loading the server configuration."
            : runtimeError
              ? runtimeError
              : runtime
                ? `Server configuration: ${detectorLabel(runtime.detectionModel)} · ${runtime.imageSize}px · confidence ${runtime.confidence.toFixed(2)} · ${runtime.tilingPolicy === "off" ? "full frame, tiling off" : `${runtime.tilingPolicy} tiling every ${runtime.tilingInterval} frames`} · ${runtime.tracker} buffer ${runtime.trackBuffer} · ${runtime.analysisMode} · ${runtime.segmentationModel} stride ${runtime.segmentationStride} · ${runtime.activityEngine} · ${runtime.trajectoryEstimator}.`
                : "Server configuration is unavailable."}{" "}
          A normal upload does not use the controls below.
        </p>
        <div className="mt-2 flex flex-wrap gap-2">
        <label className="rounded-lg border border-line px-3 py-2 text-sm">
          Analysis
          <select
            data-testid="analysis-mode"
            className="ml-2 bg-transparent"
            value={detector?.analysisMode ?? "combined"}
            disabled={!detector}
            onChange={(event) => setDetector((current) => current && ({ ...current, analysisMode: event.target.value as AnalysisMode }))}
          >
            <option value="detection">Detection + Tracking</option>
            <option value="segmentation">Semantic Segmentation</option>
            <option value="combined">Combined Analysis</option>
          </select>
        </label>
        <label className="rounded-lg border border-line px-3 py-2 text-sm">
          Seg stride
          <input
            data-testid="segmentation-stride"
            className="ml-2 w-12 bg-transparent"
            type="number"
            min={1}
            max={60}
            step={1}
            value={detector?.segmentationStride ?? 4}
            disabled={!detector}
            onChange={(event) => setDetector((current) => current && ({ ...current, segmentationStride: Number(event.target.value) }))}
          />
        </label>
        <label className="rounded-lg border border-line px-3 py-2 text-sm">
          Model
          <select
            data-testid="detector-model"
            className="ml-2 bg-transparent"
            value={detector?.weights ?? "yolo11m.pt"}
            disabled={!detector}
            onChange={(event) => setDetector((current) => current && ({ ...current, weights: event.target.value as DetectorWeights }))}
          >
            {DETECTOR_MODELS.map((weights) => (
              <option key={weights} value={weights}>
                {detectorLabel(weights)}
              </option>
            ))}
          </select>
        </label>
        <label className="rounded-lg border border-line px-3 py-2 text-sm">
          Image size
          <select
            data-testid="detector-image-size"
            className="ml-2 bg-transparent"
            value={detector?.imageSize ?? 960}
            disabled={!detector}
            onChange={(event) =>
              setDetector((current) => current && ({ ...current, imageSize: Number(event.target.value) as DetectorImageSize }))
            }
          >
            {DETECTOR_SIZES.map((size) => (
              <option key={size} value={size}>
                {size}
              </option>
            ))}
          </select>
        </label>
        <label className="rounded-lg border border-line px-3 py-2 text-sm">
          Confidence
          <input
            data-testid="detector-confidence"
            className="ml-2 w-16 bg-transparent"
            type="number"
            min={0.15}
            max={0.5}
            step={0.01}
            value={detector?.confidence ?? 0.2}
            disabled={!detector}
            onChange={(event) => setDetector((current) => current && ({ ...current, confidence: Number(event.target.value) }))}
          />
        </label>
        <label className="rounded-lg border border-line px-3 py-2 text-sm">
          Tracker
          <select data-testid="detector-tracker" className="ml-2 bg-transparent" value="bytetrack" disabled>
            <option value="bytetrack">ByteTrack</option>
          </select>
        </label>
        <fieldset className="rounded-lg border border-line px-3 py-2 text-sm" data-testid="detector-categories">
          <legend className="px-1 text-xs text-muted">Categories</legend>
          {SCENE_CATEGORIES.map((category) => (
            <label key={category} className="mr-3">
              <input
                className="mr-1"
                type="checkbox"
                checked={detector?.categories.includes(category) ?? false}
                disabled={!detector}
                onChange={(event) =>
                  setDetector((current) => current && ({
                    ...current,
                    categories: event.target.checked
                      ? [...current.categories, category]
                      : current.categories.filter((item) => item !== category),
                  }))
                }
              />
              {category === "ground_vehicle" ? "ground vehicles" : category}
            </label>
          ))}
        </fieldset>
        <label className="rounded-lg border border-line px-3 py-2 text-sm">
          Tiling
          <select
            data-testid="detector-tiling"
            className="ml-2 bg-transparent"
            value={detector?.tiling ?? "off"}
            disabled={!detector}
            onChange={(event) => setDetector((current) => current && ({ ...current, tiling: event.target.value as DetectorConfig["tiling"] }))}
          >
            <option value="off">Off</option>
            <option value="2x2">2×2 overlap</option>
            <option value="scheduled">Scheduled</option>
            <option value="roi">Low-contrast ROI</option>
            <option value="adaptive">Adaptive ROI</option>
          </select>
        </label>
        <button
          type="button"
          data-testid="reload-server-configuration"
          onClick={() => setRuntimeReload((value) => value + 1)}
          className="rounded-lg border border-line px-3 py-2 text-sm"
        >
          Reload server configuration
        </button>
        <button
          type="button"
          data-testid="analyze-video"
          onClick={() => void analyze()}
          disabled={!uploadId || busy || detectorProblem !== null}
          className="rounded-lg border border-cyan px-3 py-2 text-sm font-semibold text-cyan disabled:cursor-not-allowed disabled:opacity-40"
        >
          Run with these settings
        </button>
        <label className="rounded-lg border border-line px-3 py-2 text-sm">
          Export
          <select
            data-testid="export-mode"
            className="ml-2 bg-transparent"
            value={exportMode}
            onChange={(event) => setExportMode(event.target.value as ExportMode)}
          >
            <option value="detections">Detection Only</option>
            <option value="tracks">Detection + Tracking</option>
            <option value="segmentation" disabled={!hasSegmentation}>
              Semantic Segmentation
            </option>
            <option value="combined" disabled={!hasSegmentation}>
              Combined Analysis
            </option>
          </select>
        </label>
        <label className="rounded-lg border border-line px-3 py-2 text-sm">
          Playback
          <select
            data-testid="overlay-output"
            className="ml-2 bg-transparent"
            value={hasSegmentation ? overlayOutput : "yolo"}
            onChange={(event) => setOverlayOutput(event.target.value as "yolo" | "segmentation" | "combined")}
          >
            <option value="yolo">YOLO only</option>
            <option value="segmentation" disabled={!hasSegmentation}>
              Segmentation
            </option>
            <option value="combined" disabled={!hasSegmentation}>
              Combined
            </option>
          </select>
        </label>
        <label className="rounded-lg border border-line px-3 py-2 text-sm">
          Opacity
          <input
            data-testid="segmentation-opacity"
            className="ml-2 w-16 bg-transparent"
            type="number"
            min={0.05}
            max={0.9}
            step={0.05}
            value={segmentationOpacity}
            onChange={(event) => setSegmentationOpacity(Number(event.target.value))}
          />
        </label>
        <button
          type="button"
          data-testid="export-mp4"
          onClick={() => void annotatedExport.start(exportMode, includeZones, segmentationOpacity)}
          disabled={job?.status !== "completed" || annotatedExport.job?.status === "queued" || annotatedExport.job?.status === "running"}
          className="rounded-lg border border-cyan px-3 py-2 text-sm font-semibold text-cyan disabled:cursor-not-allowed disabled:opacity-40"
        >
          Export MP4
        </button>
        <label className="rounded-lg border border-line px-3 py-2 text-sm">
          <input
            className="mr-2"
            data-testid="export-zones"
            type="checkbox"
            checked={includeZones}
            onChange={(event) => setIncludeZones(event.target.checked)}
          />
          Operator zones
        </label>
        </div>
      </details>
      </div>
      <div hidden={tab !== "layers"}>
      <p className="px-4 pt-3 text-xs text-muted">
        {playingAnnotated
          ? "The annotated MP4 has overlays rendered into the file. Those layers cannot be toggled separately. Original view uses the live modes above."
          : "Live overlays follow the view mode: Detector, Tracks, Zones, or Scene. Scene checkboxes apply only in Scene mode. Segmentation is drawn only when this analysis stored masks."}
      </p>
      {mode === "scene" ? (
        <div className="flex flex-wrap gap-3 px-4 pb-3 text-xs" data-testid="scene-layers">
          {(
            [
              ["aircraft", "Aircraft"],
              ["groundVehicles", "Ground vehicles"],
              ["people", "People"],
              ["infrastructure", "Operator zones"],
              ["trails", "Tracking trails"],
              ["zoneNames", "Zone names"],
            ] as const
          ).map(([key, label]) => (
            <label key={key}>
              <input
                className="mr-1"
                type="checkbox"
                checked={layers[key]}
                onChange={(event) => setLayers((current) => ({ ...current, [key]: event.target.checked }))}
              />
              {label}
            </label>
          ))}
          <label className="text-muted" title="AeroScapes masks are a separate overlay. Those classes are not runway, apron, or terminal.">
            <input className="mr-1" type="checkbox" checked={false} disabled data-testid="scene-segmentation" />
            Airport-surface regions unsupported
          </label>
        </div>
      ) : null}
      </div>
      <div hidden={tab !== "events"}>
      {eventsSlot}
      {annotatedExport.job && (annotatedExport.job.status === "queued" || annotatedExport.job.status === "running") ? (
        <div className="px-4 pb-3" data-testid="export-progress">
          <div className="h-1.5 overflow-hidden rounded bg-line">
            <div className="h-full bg-cyan" style={{ width: `${Math.round(annotatedExport.job.progress * 100)}%` }} />
          </div>
          <p className="mt-1 text-xs text-muted">
            Exporting {Math.round(annotatedExport.job.progress * 100)}% · {annotatedExport.job.framesWritten} frames. Stored
            boxes are copied onto a new file.
          </p>
        </div>
      ) : null}
      {annotatedExport.job?.status === "completed" ? (
        <div className="px-4 pb-3 text-xs">
          <a
            data-testid="export-download"
            className="font-semibold text-cyan"
            href={apiUrl(`/api/exports/${annotatedExport.job.id}/file`)}
            download={annotatedExport.job.filename ?? "annotated.mp4"}
          >
            Download MP4
          </a>
          <p className="mt-1 text-muted">
            {annotatedExport.job.filename} · {annotatedExport.job.width}×{annotatedExport.job.height} ·{" "}
            {exportModeLabel(annotatedExport.job.mode)}. The original video was not
            changed.
          </p>
        </div>
      ) : null}
      </div>
      <div hidden={tab !== "layers"}>
      {showSegmentation && segmentationIndex ? (
        <SegmentationLegend
          classes={segmentationIndex.classes}
          note={job?.segmentationNote ?? segmentationIndex.note}
          meanConfidence={job?.segmentationMeanConfidence ?? null}
        />
      ) : (
        <p className="px-4 pb-3 text-xs text-muted">No stored segmentation legend for the current view.</p>
      )}
      </div>
      {job && (job.status === "queued" || job.status === "running" || exportBusy) ? (
        <div className="px-4 pb-3" data-testid="analysis-progress">
          <div className="h-1.5 overflow-hidden rounded bg-line">
            <div className="h-full bg-cyan" style={{ width: `${Math.round((exportBusy && job.status === "completed" ? annotatedExport.job?.progress ?? job.progress : job.progress) * 100)}%` }} />
          </div>
          <p className="mt-1 text-xs text-muted">
            {job.status === "completed" && exportBusy
              ? `Exporting annotated video · ${Math.round((annotatedExport.job?.progress ?? 0) * 100)}%`
              : `${job.stage ?? job.status} · ${analysisProgressLabel(job.status, job.progress, job.processedFrames, job.error)}`}
          </p>
        </div>
      ) : null}
      {job?.status === "completed" ? (
        <div className="space-y-1 px-4 pb-3 text-xs" data-testid="analysis-results">
          <p className="text-ink">{fileName ?? "Uploaded video"} · analysis {job.status}{playingAnnotated ? " · annotated video ready" : ""}</p>
          <p>
            {detectorLabel(job.weights)} · {job.imageSize}px · confidence {job.confidence.toFixed(2)}
            {job.segmentationCheckpoint ? ` · ${job.segmentationCheckpoint}` : ""}
            {job.device ? ` · ${job.device}` : ""}
          </p>
          {job.diagnostics ? <p>{job.diagnostics.note}</p> : null}
          {job.exportStatus === "failed" ? <p className="text-alert">Export failed. The analysis was kept. {job.exportError}</p> : null}
        </div>
      ) : null}
      <div hidden={tab !== "objects"}>
      <div className="space-y-1 px-4 pb-4 text-xs text-muted">
        {fileName ? <p className="text-ink">{fileName}</p> : null}
        {store.kind === "uploading" ? <p>Uploading to the local API…</p> : null}
        {store.kind === "stored" ? (
          <p>
            Stored as {store.upload.id}. {store.upload.message}{" "}
            {store.upload.probe
              ? `Probe ${store.upload.probe.width}×${store.upload.probe.height} @ ${store.upload.probe.fps.toFixed(1)} fps.`
              : store.upload.probeWarning}
          </p>
        ) : null}
        {job ? (
          <p>
            {modeLabel} view. Job {job.status}. {detectorLabel(job.weights)} · confidence {job.confidence.toFixed(2)} ·{" "}
            {job.imageSize}px{job.iou != null ? ` · IoU ${job.iou.toFixed(2)}` : ""} · ByteTrack
            {job.categories?.length ? ` · ${job.categories.join(", ")}` : " · aircraft"}
            {job.tiling && job.tiling !== "off" ? ` · tiling ${job.tiling}` : ""}
            {job.device ? ` on ${job.device}` : ""}.
            {job.analysisMode && job.analysisMode !== "detection" ? ` ${job.analysisMode} segmentation.` : ""}
            {job.segmentationFramesPerSecond
              ? ` Segmentation ${job.segmentationFramesPerSecond.toFixed(1)} frames/s.`
              : ""}
            {job.gpuPeakMb != null ? ` Segmentation GPU peak ${job.gpuPeakMb.toFixed(0)} MB.` : ""} Track ids are local to
            this video.
          </p>
        ) : (
          <p>
            {modeLabel} view. No analysis job yet. Upload an MP4 and the server configuration runs the analysis.
          </p>
        )}
        {job?.trackerWarning ? <p>{job.trackerWarning}</p> : null}
        {mode === "detector" && job?.status === "completed" && analysis.statistics?.detectionCount === 0 ? (
          <p data-testid="analysis-empty" className="text-ink">
            No aircraft detected in the sampled frames.
          </p>
        ) : null}
        {mode === "tracks" && job?.status === "completed" && analysis.trackStatistics?.trackCount === 0 ? (
          <p data-testid="track-empty" className="text-ink">
            No tracked aircraft. Nothing was invented from the empty detector output.
          </p>
        ) : null}
        {mode === "tracks" && (analysis.trackStatistics?.trackCount ?? 0) > 0 ? (
          <p>
            A gap in a trail means the tracker lost the object. The next id is not the same aircraft.
          </p>
        ) : null}
        {analysis.trackStatistics && (job?.status === "completed" || job?.status === "running") ? (
          <p data-testid="track-stats">
            {analysis.trackStatistics.trackCount} tracks · ids {trackIdList.length ? trackIdList.join(", ") : "none"} ·{" "}
            {analysis.trackStatistics.observationCount} observations · longest {analysis.trackStatistics.longestTrackObservations}.
            An extra id is not another aircraft.
          </p>
        ) : null}
        {mode === "scene" && job?.status === "completed" ? (
          <div data-testid="scene-inventory" className="space-y-1">
            <p>
              Object inventory · {inventory.length} tracks. This is not a verified count of distinct physical aircraft.
              {job.unsupportedCategories?.length
                ? ` Unsupported on this model: ${job.unsupportedCategories.join(", ")}.`
                : ""}{" "}
              Segmentation is unsupported. Operator polygons are not model regions.
            </p>
            {inventory.length === 0 ? (
              <p>No tracked objects in the stored result.</p>
            ) : (
              <table className="w-full text-left">
                <thead>
                  <tr className="text-muted">
                    <th className="pr-2">Class</th>
                    <th className="pr-2">Track</th>
                    <th className="pr-2">Confidence</th>
                    <th className="pr-2">First</th>
                    <th className="pr-2">Latest</th>
                    <th className="pr-2">Region</th>
                    <th>Source</th>
                  </tr>
                </thead>
                <tbody>
                  {inventory.map((row) => (
                    <tr key={row.trackId} data-testid="scene-row">
                      <td className="pr-2">{row.className}</td>
                      <td className="pr-2">T{row.trackId}</td>
                      <td className="pr-2">{Math.round(row.confidence * 100)}%</td>
                      <td className="pr-2">{formatClock(row.firstTimestampSec)}</td>
                      <td className="pr-2">{formatClock(row.latestTimestampSec)}</td>
                      <td className="pr-2">{row.regionName}</td>
                      <td>{row.regionSource === "camera-zone" ? "operator zone" : "region unknown"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        ) : null}
        {analysis.statistics && (job?.status === "completed" || job?.status === "running") ? (
          <p data-testid="detection-stats">
            {analysis.statistics.detectionCount} detections · {analysis.statistics.framesWithAircraft} frames with
            aircraft · {analysis.statistics.framesProcessed} frames inferred
            {analysis.statistics.maxConfidence != null
              ? ` · max confidence ${Math.round(analysis.statistics.maxConfidence * 100)}%`
              : ""}
            {classSummary ? ` · ${classSummary}` : ""}
          </p>
        ) : null}
        {store.kind === "failed" ? (
          <p className="text-alert" role="alert">
            {store.message}
            {videoUrl ? " Local playback is still available." : ""}
          </p>
        ) : null}
        {annotatedExport.error ? (
          <p className="text-alert" role="alert" data-testid="export-error">
            {annotatedExport.error}
          </p>
        ) : null}
        {analysis.error ? (
          <p className="text-alert" role="alert" data-testid="analysis-error">
            {analysis.error}
          </p>
        ) : null}
        {job?.status === "failed" ? (
          <p data-testid="analysis-failed" className="text-alert">
            Analysis failed. No activity estimate was produced from this job.
          </p>
        ) : null}
        {analysis.continuity && (job?.status === "completed" || job?.status === "running") ? (
          <div data-testid="continuity-report" className="space-y-1">
            <p>{analysis.continuity.note}</p>
            <p>
              {analysis.continuity.framesWithAircraft} frames with aircraft · {analysis.continuity.internalGapFrames} internal
              gap frames · {analysis.continuity.fullWidthDetections} full-width boxes ·{" "}
              {analysis.continuity.overlappingOrNestedFrames} overlapping or nested frames ·{" "}
              {analysis.continuity.fragmentedTracks} fragmented tracks
              {analysis.continuity.processingSec != null ? ` · ${analysis.continuity.processingSec.toFixed(1)} s` : ""}
            </p>
          </div>
        ) : null}
        {comparison.length > 0 ? (
          <div data-testid="continuity-comparison" className="overflow-x-auto">
            <p>Completed jobs on this upload. These columns are continuity proxies, not a validated accuracy score.</p>
            <table className="mt-1 w-full text-left">
              <thead>
                <tr>
                  <th className="pr-3 font-medium">Model</th>
                  <th className="pr-3 font-medium">Size</th>
                  <th className="pr-3 font-medium">Confidence</th>
                  <th className="pr-3 font-medium">Frames</th>
                  <th className="pr-3 font-medium">Gaps</th>
                  <th className="pr-3 font-medium">Full-width</th>
                  <th className="pr-3 font-medium">Overlap</th>
                  <th className="pr-3 font-medium">Fragmented</th>
                  <th className="font-medium">Duration</th>
                </tr>
              </thead>
              <tbody>
                {comparison.map((row) => (
                  <tr key={row.jobId}>
                    <td className="pr-3">{detectorLabel(row.weights)}</td>
                    <td className="pr-3">{row.imageSize}</td>
                    <td className="pr-3">{row.confidence.toFixed(2)}</td>
                    <td className="pr-3">{row.framesWithAircraft}</td>
                    <td className="pr-3">{row.internalGapFrames}</td>
                    <td className="pr-3">{row.fullWidthDetections}</td>
                    <td className="pr-3">{row.overlappingOrNestedFrames}</td>
                    <td className="pr-3">{row.fragmentedTracks}</td>
                    <td>{row.processingSec != null ? `${row.processingSec.toFixed(1)} s` : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : null}
        {detectorProblem ? (
          <p className="text-alert" role="alert">
            {detectorProblem}
          </p>
        ) : null}
        {job?.status === "completed" && mode !== "simulation" ? (
          <p data-testid="overlay-readout">
            {boxCount} detector boxes · {visibleTrackCount} tracks at {formatClock(videoTime)}. Times follow the video clock.
          </p>
        ) : null}
        {mode === "zones" ? (
          <p data-testid="zone-source">
            Zone associations use the bottom-center of each ByteTrack box. Simulated aircraft stay on the schematic and are not
            moved into these polygons.
          </p>
        ) : null}
        <ZonePanel videoRef={videoRef} spatial={spatial} active={mode === "zones"} />
        {playbackError ? (
          <p className="text-alert" role="alert">
            {playbackError}
          </p>
        ) : null}
        {ahead ? <p>The scenario clock is ahead of this video. The clip stays on its last frame.</p> : null}
      </div>
      </div>
        </div>
      </aside>
    </section>
  );
}
