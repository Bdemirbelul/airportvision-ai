import { formatClock } from "../lib/format.ts";

interface TimelineBarProps {
  time: number;
  duration: number;
  playing: boolean;
  rate: 1 | 2 | 4;
  videoDuration: number | null;
  videoTime?: number | null;
  decoupled?: boolean;
  onPlay: () => void;
  onPause: () => void;
  onSeek: (time: number) => void;
  onRate: (rate: 1 | 2 | 4) => void;
  onStep?: (direction: -1 | 1) => void;
}

export function TimelineBar({
  time,
  duration,
  playing,
  rate,
  videoDuration,
  videoTime = null,
  decoupled = false,
  onPlay,
  onPause,
  onSeek,
  onRate,
  onStep,
}: TimelineBarProps) {
  return (
    <section className="shrink-0 border-t border-line bg-panel px-3 py-2">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div>
          <p className="text-xs text-muted">
            {videoTime == null ? "Scenario timeline" : "Scenario clock"}
          </p>
          <p className="font-mono text-sm text-ink" data-testid="sim-clock">
            {formatClock(time)} <span className="text-sm text-muted">/ {formatClock(duration)}</span>
          </p>
        </div>
        <p className="text-right font-mono text-xs text-muted" data-testid="video-clock">
          {videoTime == null ? (videoDuration == null ? "No video clock" : `Video ${formatClock(videoDuration)}`) : `Video ${formatClock(videoTime)}`}
        </p>
      </div>
      <input
        data-testid="scenario-slider"
        className="ops-range"
        type="range"
        min={0}
        max={duration}
        step={0.1}
        value={time}
        aria-label="Scenario time"
        onChange={(event) => onSeek(Number(event.target.value))}
      />
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <button
          type="button"
          data-testid="transport-play"
          className="rounded-lg bg-cyan px-3 py-1.5 text-sm font-semibold text-bg"
          onClick={() => (decoupled ? onPlay() : playing ? onPause() : onPlay())}
        >
          {decoupled ? "Play video" : playing ? "Pause" : "Play"}
        </button>
        {decoupled && onStep ? (
          <>
            <button type="button" data-testid="frame-back" className="rounded-lg border border-line px-2 py-1.5 text-sm" onClick={() => onStep(-1)}>
              Frame back
            </button>
            <button type="button" data-testid="frame-forward" className="rounded-lg border border-line px-2 py-1.5 text-sm" onClick={() => onStep(1)}>
              Frame forward
            </button>
          </>
        ) : null}
        <button type="button" className="rounded-lg border border-line px-3 py-1.5 text-sm" onClick={() => onSeek(0)}>
          Reset
        </button>
        {([1, 2, 4] as const).map((value) => (
          <button
            key={value}
            type="button"
            aria-pressed={rate === value}
            className={`rounded-lg px-2.5 py-1.5 text-sm ${rate === value ? "bg-panel-2 text-cyan" : "border border-line text-muted"}`}
            onClick={() => onRate(value)}
          >
            {value}×
          </button>
        ))}
        <span className="ml-auto text-xs text-muted">Space plays or pauses</span>
      </div>
    </section>
  );
}
