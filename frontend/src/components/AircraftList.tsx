import { ACTIVITY_COLOR, ACTIVITY_LABEL, formatSpeed } from "../lib/format.ts";
import type { AircraftState } from "../types/scenario.ts";

interface AircraftListProps {
  aircraft: AircraftState[];
  selectedId: string;
  onSelect: (id: string) => void;
}

export function AircraftList({ aircraft, selectedId, onSelect }: AircraftListProps) {
  return (
    <section className="panel p-4">
      <div className="mb-3 flex items-center justify-between">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-[0.18em] text-muted">Aircraft</p>
          <h2 className="text-base font-semibold">Simulated tracks</h2>
        </div>
        <span className="rounded-full border border-amber/40 px-2 py-0.5 text-[11px] font-semibold text-amber">
          SIMULATED
        </span>
      </div>
      {aircraft.length === 0 ? (
        <p className="text-sm text-muted">No aircraft are defined in this scenario.</p>
      ) : (
        <div className="grid gap-2 sm:grid-cols-2">
          {aircraft.map((item) => {
            const selected = item.id === selectedId;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelect(item.id)}
                className={`rounded-xl border p-3 text-left ${selected ? "border-cyan bg-cyan/10" : "border-line bg-panel-2"}`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-sm font-semibold">{item.callsign}</span>
                  <span
                    className="rounded-full px-2 py-0.5 text-[11px] font-semibold text-bg"
                    style={{ background: ACTIVITY_COLOR[item.activity] }}
                  >
                    {ACTIVITY_LABEL[item.activity]}
                  </span>
                </div>
                <p className="mt-1 text-xs text-muted">
                  {item.aircraftType} · {item.registration}
                </p>
                <p className="mt-2 text-sm">{item.locationLabel}</p>
                <p className="mt-1 font-mono text-xs text-muted">
                  {item.visible
                    ? `${formatSpeed(item.speedKts)} · hdg ${Math.round(item.heading).toString().padStart(3, "0")}`
                    : "Not on the schematic"}
                </p>
              </button>
            );
          })}
        </div>
      )}
    </section>
  );
}
