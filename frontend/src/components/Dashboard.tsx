import { useCallback, useMemo, useRef, useState } from "react";
import { WorkspaceShell, type WorkspaceId } from "./WorkspaceShell.tsx";
import { ActivityPanel } from "./ActivityPanel.tsx";
import { AircraftList } from "./AircraftList.tsx";
import { AirportMap } from "./AirportMap.tsx";
import { CalibrationWorkspace } from "./CalibrationWorkspace.tsx";
import { DatasetStudio } from "./DatasetStudio.tsx";
import { EvaluationPanel } from "./EvaluationPanel.tsx";
import { EventHistory } from "./EventHistory.tsx";
import { PipelineCard } from "./PipelineCard.tsx";
import { ResearchInspection } from "./ResearchInspection.tsx";
import { RunwayBoard } from "./RunwayBoard.tsx";
import { TimelineBar } from "./TimelineBar.tsx";
import { VideoPanel } from "./VideoPanel.tsx";
import { useActivity } from "../hooks/useActivity.ts";
import { useHomography, type MediaContext, type Surface } from "../hooks/useHomography.ts";
import { useTimeline } from "../hooks/useTimeline.ts";
import type { ViewMode } from "../lib/detectionOverlay.ts";
import { stepFrame } from "../lib/annotation.ts";
import { sampleScenario } from "../lib/simulation.ts";
import type { Scenario } from "../types/scenario.ts";

const emptyMedia: MediaContext = {
  uploadId: null,
  jobId: null,
  jobStatus: null,
  cameraWidth: null,
  cameraHeight: null,
};

export function Dashboard({
  scenario,
  maxUploadBytes,
  apiStatus,
  simulationWarning,
}: {
  scenario: Scenario;
  maxUploadBytes: number;
  apiStatus: "checking" | "online" | "offline";
  simulationWarning: string | null;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [workspace, setWorkspace] = useState<WorkspaceId>("video");
  const [mapDrawer, setMapDrawer] = useState(false);
  const [session, setSession] = useState<{ fileName: string | null; status: string | null }>({ fileName: null, status: null });
  const [surface, setSurface] = useState<Surface>("harborfield");
  const [mode, setMode] = useState<ViewMode>("simulation");
  const [videoTime, setVideoTime] = useState(0);
  const [media, setMedia] = useState<MediaContext>(emptyMedia);
  const [annotationContext, setAnnotationContext] = useState<{ fps: number | null; trackIds: string[] }>({ fps: null, trackIds: [] });
  const coupled = surface === "harborfield" && mode === "simulation";
  const timeline = useTimeline(scenario.durationSec, videoRef, coupled);
  const frame = useMemo(() => sampleScenario(scenario, timeline.time), [scenario, timeline.time]);
  const [selectedId, setSelectedId] = useState(scenario.aircraft[0]?.id ?? "");
  const onMedia = useCallback((next: MediaContext) => {
    setMedia((current) =>
      current.uploadId === next.uploadId &&
      current.jobId === next.jobId &&
      current.jobStatus === next.jobStatus &&
      current.cameraWidth === next.cameraWidth &&
      current.cameraHeight === next.cameraHeight
        ? current
        : next,
    );
  }, []);
  const analysisTime = media.uploadId ? videoTime : timeline.time;
  const calibration = useHomography(media, analysisTime, surface);
  const activity = useActivity(media.jobId, media.jobStatus);
  const onSession = useCallback((next: { fileName: string | null; status: string | null }) => {
    setSession((current) => (current.fileName === next.fileName && current.status === next.status ? current : next));
  }, []);
  const openWorkspace = useCallback((id: WorkspaceId) => {
    setWorkspace(id);
    if (id === "dataset") setSurface("dataset");
    else if (id === "evaluations") {
      setSurface("evaluate");
      setMode("tracks");
    } else if (id === "settings") setSurface("calibrate");
    else setSurface("harborfield");
  }, []);
  const selectSurface = useCallback((next: Surface) => {
    setSurface(next);
    if (next === "dataset") setWorkspace("dataset");
    else if (next === "evaluate") setWorkspace("evaluations");
    else setWorkspace("map");
  }, []);
  const onAnnotationContext = useCallback((next: { fps: number | null; trackIds: string[] }) => {
    setAnnotationContext((current) =>
      current.fps === next.fps && current.trackIds.join() === next.trackIds.join() ? current : next,
    );
  }, []);
  const seekVideo = useCallback((time: number) => {
    const video = videoRef.current;
    if (video?.src) {
      video.currentTime = Math.max(0, time);
      setVideoTime(Math.max(0, time));
      return;
    }
    timeline.seek(time);
  }, [timeline]);
  const stepVideo = useCallback((direction: -1 | 1) => {
    const video = videoRef.current;
    const fps = annotationContext.fps ?? 0;
    if (!video?.src || !(fps > 0) || !Number.isFinite(video.duration)) return;
    video.pause();
    const time = Number.isFinite(video.currentTime) ? video.currentTime : videoTime;
    seekVideo(stepFrame(time, fps, direction, video.duration));
  }, [annotationContext.fps, seekVideo, videoTime]);

  const timelineBar = (
    <TimelineBar
      time={timeline.time}
      duration={scenario.durationSec}
      playing={timeline.playing}
      rate={timeline.rate}
      videoDuration={timeline.videoDuration}
      videoTime={media.uploadId ? videoTime : null}
      decoupled={!coupled && Boolean(media.uploadId)}
      onPlay={() => void timeline.play()}
      onPause={timeline.pause}
      onSeek={timeline.seek}
      onRate={timeline.setRate}
      onStep={stepVideo}
    />
  );
  const activityPanel = (
    <ActivityPanel
      time={analysisTime}
      activities={activity.activities}
      events={activity.events}
      abstentionRate={activity.abstentionRate}
      limitation={activity.limitation}
      classifierVersion={activity.classifierVersion}
      trajectoryEstimator={activity.trajectoryEstimator}
      cameraSamplingNote={activity.cameraSamplingNote}
      loadError={activity.loadError}
      jobStatus={media.jobStatus}
      onSeek={seekVideo}
      predictionsHidden={workspace === "evaluations"}
    />
  );

  return (
    <WorkspaceShell
      workspace={workspace}
      onWorkspace={openWorkspace}
      fileName={workspace === "video" ? session.fileName : null}
      status={workspace === "video" ? session.status : null}
      apiStatus={apiStatus}
    >
      <div className={workspace === "video" || workspace === "settings" ? "flex h-full min-h-0 flex-col" : "hidden"}>
        {workspace === "video" ? (
          <div className="flex shrink-0 flex-wrap gap-1 px-3 pt-2" role="group" aria-label="Real analysis workflow">
            <WorkflowButton label="Upload" testId="step-upload" onClick={() => setMode("simulation")} />
            <WorkflowButton label="Detect" testId="step-detect" onClick={() => setMode("detector")} />
            <WorkflowButton label="Zones" testId="step-zones" onClick={() => setMode("zones")} />
            <WorkflowButton label="Activity" testId="step-activity" onClick={() => setMode("tracks")} />
            <WorkflowButton label="Evidence" testId="step-evidence" onClick={() => setMode("tracks")} />
          </div>
        ) : null}
        <div className="min-h-0 flex-1">
        <VideoPanel
          videoRef={videoRef}
          bindings={timeline.videoBindings}
          scenarioTime={timeline.time}
          videoTime={analysisTime}
          mode={mode}
          onMode={setMode}
          onVideoTime={setVideoTime}
          maxUploadBytes={maxUploadBytes}
          onMedia={onMedia}
          onAnnotationContext={onAnnotationContext}
          onSession={onSession}
          calibration={surface === "calibrate" ? calibration : null}
          variant={workspace === "settings" ? "settings" : "video"}
          footer={workspace === "video" ? timelineBar : null}
          eventsSlot={activityPanel}
          canvasSlot={
            workspace === "settings" ? (
              <div className="min-h-0 flex-1 overflow-auto p-4">
                <CalibrationWorkspace calibration={calibration} realMap={false} />
                <p className="mt-3 text-xs text-muted">
                  Upload analysis uses the server configuration. The controls in Properties override one job only.
                </p>
              </div>
            ) : null
          }
        />
        </div>
      </div>
      {workspace === "dataset" ? <DatasetStudio /> : null}
      {workspace === "evaluations" ? (
        <EvaluationPanel
          jobId={media.jobId}
          uploadId={media.uploadId}
          videoTime={videoTime}
          videoDuration={timeline.videoDuration}
          fps={annotationContext.fps}
          trackIds={annotationContext.trackIds}
          onSeek={seekVideo}
          onStep={stepVideo}
          onVideoRate={timeline.setRate}
        />
      ) : null}
      {workspace === "overview" ? (
        <div className="grid h-full min-h-0 grid-cols-1 gap-3 overflow-auto p-4 min-[1100px]:grid-cols-[minmax(0,1fr)_320px]">
          <div className="flex min-w-0 flex-col gap-3">
            <p className="text-xs text-muted">
              Simulated scenario. Positions, runway status, and these events are scripted. Detector boxes stay on the video and are not this scenario.
              {simulationWarning ? ` ${simulationWarning}` : ""}
            </p>
            <PipelineCard />
            <ResearchInspection />
            <RunwayBoard runways={frame.runways} />
          </div>
          <aside className="flex min-h-0 flex-col gap-3 overflow-auto border border-line bg-panel p-3">
            <AircraftList aircraft={frame.aircraft} selectedId={selectedId} onSelect={setSelectedId} />
            <EventHistory events={frame.events} total={scenario.events.length} onSeek={timeline.seek} />
          </aside>
        </div>
      ) : null}
      {workspace === "map" ? (
        <div className="relative grid h-full min-h-0 grid-cols-1 min-[1100px]:grid-cols-[minmax(0,1fr)_320px]">
          <div className="flex min-h-0 min-w-0 flex-col">
            <div className="min-h-0 flex-1">
              {surface === "harborfield" ? (
                <AirportMap scenario={scenario} frame={frame} selectedId={selectedId} onSelect={setSelectedId} />
              ) : (
                <div className="h-full overflow-auto p-4">
                  <CalibrationWorkspace calibration={calibration} realMap={surface === "real-map"} />
                </div>
              )}
            </div>
            {timelineBar}
          </div>
          <button type="button" className="absolute bottom-3 right-3 z-30 rounded-md border border-line bg-panel px-2 py-1 text-xs min-[1100px]:hidden" onClick={() => setMapDrawer((open) => !open)}>
            {mapDrawer ? "Hide inspector" : "Inspector"}
          </button>
          <aside className={`flex min-h-0 flex-col gap-3 overflow-auto border-line bg-panel p-3 max-[1099px]:absolute max-[1099px]:inset-x-0 max-[1099px]:bottom-0 max-[1099px]:z-20 max-[1099px]:max-h-[70vh] max-[1099px]:border-t min-[1100px]:border-l ${mapDrawer ? "" : "max-[1099px]:hidden"}`}>
            <p className="text-xs text-muted">
              Markers on Harborfield are simulated tracks. Camera projections stay unverified until a homography is accepted. They are not real coordinates.
              {simulationWarning ? ` ${simulationWarning}` : ""}
            </p>
            <div className="flex flex-wrap gap-1" role="group" aria-label="Map surface">
              <SurfaceButton id="calibrate" current={surface} onSelect={selectSurface} label="Calibrate" testId="surface-calibrate" />
              <SurfaceButton id="real-map" current={surface} onSelect={selectSurface} label="Real map" testId="surface-real-map" />
              <SurfaceButton id="evaluate" current={surface} onSelect={selectSurface} label="Evaluate" testId="surface-evaluate" />
              <SurfaceButton id="dataset" current={surface} onSelect={selectSurface} label="Dataset" testId="surface-dataset" />
            </div>
            <AircraftList aircraft={frame.aircraft} selectedId={selectedId} onSelect={setSelectedId} />
            <EventHistory events={frame.events} total={scenario.events.length} onSeek={timeline.seek} />
            {activityPanel}
          </aside>
        </div>
      ) : null}
    </WorkspaceShell>
  );
}

function WorkflowButton({ label, testId, onClick }: { label: string; testId: string; onClick: () => void }) {
  return (
    <button type="button" data-testid={testId} onClick={onClick} className="rounded-md border border-line bg-panel px-2 py-1 text-xs text-muted">
      {label}
    </button>
  );
}

function SurfaceButton({
  id,
  current,
  onSelect,
  label,
  testId,
}: {
  id: Surface;
  current: Surface;
  onSelect: (surface: Surface) => void;
  label: string;
  testId: string;
}) {
  const selected = current === id;
  return (
    <button
      type="button"
      data-testid={testId}
      aria-pressed={selected}
      onClick={() => onSelect(id)}
      className={`rounded-md border px-2 py-1 text-xs ${selected ? "border-cyan bg-[#eff6ff] text-cyan" : "border-line bg-panel text-muted"}`}
    >
      {label}
    </button>
  );
}
