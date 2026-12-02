import type { RunwayOccupancy } from "../types/scenario.ts";

export function RunwayBoard({ runways }: { runways: RunwayOccupancy[] }) {
  return (
    <section className="panel p-4">
      <div className="mb-3 flex items-center justify-between">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-[0.18em] text-muted">Runway occupancy</p>
          <h2 className="text-base font-semibold">Derived from the scenario clock</h2>
        </div>
        <span className="text-[11px] font-semibold text-amber">SIMULATED</span>
      </div>
      {runways.length === 0 ? (
        <p className="text-sm text-muted">No runways are defined.</p>
      ) : (
        <ul className="space-y-2">
          {runways.map((runway) => (
            <li
              key={runway.runwayId}
              data-testid={`runway-${runway.runwayId}`}
              className="flex items-center justify-between gap-3 rounded-xl border border-line bg-panel-2 px-3 py-2"
            >
              <div>
                <p className="font-mono text-sm">RWY {runway.name}</p>
                <p className="text-xs text-muted">
                  {runway.occupied ? runway.callsigns.join(", ") : "No simulated aircraft"}
                </p>
              </div>
              <span className={`text-xs font-semibold ${runway.occupied ? "text-alert" : "text-ok"}`}>
                <span className={`mr-1 inline-block h-2 w-2 rounded-full ${runway.occupied ? "pulse-dot bg-alert" : "bg-ok"}`} />
                {runway.occupied ? "Occupied" : "Clear"}
              </span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
