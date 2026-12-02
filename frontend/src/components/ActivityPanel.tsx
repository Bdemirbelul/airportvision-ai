import { activityPresentation, currentActivity, type ActivityInterval, type ActivityName, type ActivityStatus } from "../lib/activity.ts";
import { formatClock } from "../lib/format.ts";

const LABELS: Record<ActivityName, string> = {
  parked: "Parked",
  taxiing: "Taxiing",
  takeoff: "Takeoff candidate",
  landing: "Landing candidate",
  unknown: "Unknown",
};

const STATUS: Record<ActivityStatus, string> = {
  provisional: "Provisional",
  confirmed: "Confirmed estimate",
  unknown: "Unknown",
};

interface ActivityPanelProps {
  time: number;
  activities: ActivityInterval[];
  events: { trackId: string; eventType: string; timestampSec: number; status: ActivityStatus; source: "activity-classifier" }[];
  abstentionRate: number | null;
  limitation: string;
  classifierVersion?: string | null;
  trajectoryEstimator?: string | null;
  cameraSamplingNote?: string | null;
  loadError?: string | null;
  jobStatus: string | null;
  onSeek: (time: number) => void;
  predictionsHidden?: boolean;
}

export function ActivityPanel({
  time,
  activities,
  events,
  abstentionRate,
  limitation,
  classifierVersion = null,
  trajectoryEstimator = null,
  cameraSamplingNote = null,
  loadError = null,
  jobStatus,
  onSeek,
  predictionsHidden = false,
}: ActivityPanelProps) {
  if (predictionsHidden) {
    return (
      <section className="panel p-4" data-testid="real-activity">
        <p className="text-[11px] font-semibold uppercase tracking-[0.18em] text-muted">Real video activity</p>
        <h2 className="text-base font-semibold">Predictions hidden</h2>
        <p className="mt-2 text-xs text-muted" data-testid="predictions-hidden">
          Classifier intervals stay hidden while you label. A saved label is only what you type. Error review, after you run evaluation, shows the prediction beside the human label and does not replace it.
        </p>
      </section>
    );
  }
  const current = currentActivity(activities, time);
  const presentation = activityPresentation({ jobStatus, loadError, activities, classifierVersion });
  const historical = classifierVersion !== null && classifierVersion !== "scene-intelligence-1.1";
  return (
    <section className="panel p-4" data-testid="real-activity">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-[0.18em] text-muted">Real video activity</p>
          <h2 className="text-base font-semibold">Evidence-supported activity</h2>
        </div>
        <span className="text-[11px] font-semibold text-cyan">VIDEO-DERIVED</span>
      </div>
      <p className="text-xs text-muted">
        These labels come from the analyzed video. They are separate from the scripted Harborfield events. A candidate is not a verified aircraft operation.
      </p>
      {classifierVersion ? (
        <p className="mt-3 text-xs text-muted" data-testid="activity-engine">
          {classifierVersion}
          {trajectoryEstimator ? ` · ${trajectoryEstimator}` : ""}
          {historical ? " · historical baseline, not Scene Intelligence" : ""}
        </p>
      ) : null}
      {cameraSamplingNote ? (
        <p className="mt-1 text-xs text-muted" data-testid="camera-sampling-note">
          {cameraSamplingNote}
        </p>
      ) : null}
      <p className="mt-3 text-sm" data-testid={`activity-state-${presentation.state}`}>
        {presentation.headline}
        {presentation.state === "failed" && loadError ? `: ${loadError}` : ""}
      </p>
      {(presentation.state === "recognized" || (presentation.state === "unknown" && activities.length > 0)) ? (
        <div className="mt-3 grid gap-3 lg:grid-cols-[220px_1fr]">
          <div data-testid="activity-status" className="rounded-xl border border-line bg-panel-2 p-3">
            <p className="font-mono text-xs text-cyan">Track {current?.trackId ?? activities[0]?.trackId}</p>
            <p className="mt-1 text-lg font-semibold">{LABELS[current?.activity ?? "unknown"]}</p>
            <p className="text-xs text-muted">{STATUS[current?.status ?? "unknown"]}</p>
            <p className="mt-2 text-xs text-muted" data-testid="activity-clock">
              Video {formatClock(time)} · evidence score {current ? current.evidenceScore.toFixed(2) : "—"} · reliability{" "}
              {current?.reliability != null ? current.reliability.toFixed(2) : "—"}
            </p>
            <p className="text-xs text-muted" data-testid="activity-camera">
              Camera motion {current?.cameraMotionStatus ?? "not estimated"}. Metric speed is not reported.
            </p>
            {current?.activity === "unknown" && current.unknownReason ? (
              <p className="mt-2 text-xs text-alert" data-testid="unknown-reason">
                {current.unknownReason}
              </p>
            ) : null}
            {abstentionRate !== null ? <p className="text-xs text-muted">Abstention {Math.round(abstentionRate * 100)}%</p> : null}
          </div>
          <div>
            <ol data-testid="activity-timeline" className="flex flex-wrap gap-2">
              {activities.map((item) => (
                <li key={`${item.trackId}-${item.startTimestampSec}`}>
                  <button
                    type="button"
                    onClick={() => onSeek(item.startTimestampSec)}
                    className="rounded-lg border border-line px-2 py-1 text-left text-xs"
                  >
                    <span className="font-mono text-cyan">{formatClock(item.startTimestampSec)}</span>
                    <span className="ml-2">{LABELS[item.activity]}</span>
                    <span className="ml-2 text-muted">{STATUS[item.status]}</span>
                  </button>
                </li>
              ))}
            </ol>
            {current && current.trail.length > 1 ? (
              <p className="mt-2 text-xs text-muted">
                Image-plane trail from ({current.trail[0]?.x.toFixed(2)}, {current.trail[0]?.y.toFixed(2)}) to (
                {current.trail[current.trail.length - 1]?.x.toFixed(2)}, {current.trail[current.trail.length - 1]?.y.toFixed(2)}). This is not ground speed.
              </p>
            ) : null}
            {current ? (
              <div className="mt-2 text-xs text-muted">
                {current.motionFeatures?.length ? (
                  <div data-testid="motion-features">
                    {current.motionFeatures.map((line) => (
                      <p key={line}>{line}</p>
                    ))}
                  </div>
                ) : null}
                {current.evidence.map((line) => (
                  <p key={line}>{line}</p>
                ))}
                {current.warnings.map((line) => (
                  <p key={line}>{line}</p>
                ))}
              </div>
            ) : null}
          </div>
        </div>
      ) : null}
      <div className="mt-3">
        <p className="text-[11px] font-semibold uppercase tracking-[0.16em] text-muted">Classifier events</p>
        {events.length === 0 ? (
          <p className="mt-1 text-xs text-muted">No confirmed classifier event yet.</p>
        ) : (
          <ol data-testid="activity-events" className="mt-1 space-y-1">
            {events.map((event) => (
              <li key={`${event.trackId}-${event.eventType}-${event.timestampSec}`}>
                <button type="button" onClick={() => onSeek(event.timestampSec)} className="text-left text-xs">
                  <span className="font-mono text-cyan">{formatClock(event.timestampSec)}</span>
                  <span className="ml-2">{event.eventType}</span>
                  <span className="ml-2 text-muted">track {event.trackId}</span>
                  <span className="ml-2 text-muted">{STATUS[event.status]}</span>
                </button>
              </li>
            ))}
          </ol>
        )}
      </div>
      {limitation ? <p className="mt-3 text-xs text-muted">{limitation}</p> : null}
    </section>
  );
}
