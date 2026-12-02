import { formatClock } from "../lib/format.ts";
import type { SimEvent } from "../types/scenario.ts";

interface EventHistoryProps {
  events: SimEvent[];
  total: number;
  onSeek: (time: number) => void;
}

export function EventHistory({ events, total, onSeek }: EventHistoryProps) {
  const newestFirst = [...events].reverse();
  return (
    <section className="panel flex max-h-[420px] flex-col p-4">
      <div className="mb-3 flex items-center justify-between">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-[0.18em] text-muted">Event history</p>
          <h2 className="text-base font-semibold">
            {events.length} of {total} scripted
          </h2>
        </div>
        <span className="text-[11px] font-semibold text-amber">SIMULATED</span>
      </div>
      {newestFirst.length === 0 ? (
        <p className="text-sm text-muted">No scripted events have occurred at this scenario time.</p>
      ) : (
        <ol data-testid="event-list" className="event-list space-y-2 overflow-auto pr-1">
          {newestFirst.map((event) => (
            <li key={event.id}>
              <button
                type="button"
                data-testid={`event-${event.id}`}
                onClick={() => onSeek(event.t)}
                className="w-full rounded-xl border border-line bg-panel-2 px-3 py-2 text-left"
              >
                <div className="flex items-center gap-2 text-[11px]">
                  <span className="font-mono text-cyan">{formatClock(event.t)}</span>
                  <span className="rounded bg-amber/15 px-1.5 py-0.5 font-semibold text-amber">SIM</span>
                  <span className={event.severity === "caution" ? "text-alert" : "text-muted"}>
                    {event.severity}
                  </span>
                </div>
                <p className="mt-1 text-sm font-medium">{event.title}</p>
                <p className="mt-1 text-xs text-muted">{event.message}</p>
              </button>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
