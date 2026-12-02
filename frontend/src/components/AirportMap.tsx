import { ACTIVITY_COLOR, ACTIVITY_LABEL } from "../lib/format.ts";
import { trailPoints } from "../lib/simulation.ts";
import type { Activity, Scenario, SimulationFrame } from "../types/scenario.ts";

const PLANE =
  "M0-15 L2.4-4.2 L13-1.4 L2.6 0.2 L1.7 7.2 L6.4 11.2 L0 8.6 L-6.4 11.2 L-1.7 7.2 L-2.6 0.2 L-13-1.4 L-2.4-4.2 Z";

interface AirportMapProps {
  scenario: Scenario;
  frame: SimulationFrame;
  selectedId: string;
  onSelect: (id: string) => void;
}

export function AirportMap({ scenario, frame, selectedId, onSelect }: AirportMapProps) {
  const { airport } = scenario;
  const [minX, minY, width, height] = airport.viewBox;
  const visibleCount = frame.aircraft.filter((item) => item.visible).length;

  return (
    <section className="flex h-full min-h-0 flex-col overflow-hidden border border-line bg-panel" data-testid="airport-map">
      <div className="flex items-start justify-between gap-3 border-b border-line px-4 py-3">
        <div>
          <p className="text-[13px] font-semibold">{scenario.name}</p>
          <p className="text-xs text-muted">Harborfield reference · scripted positions</p>
        </div>
        <div className="text-right">
          <p className="font-mono text-sm text-cyan" data-testid="visible-count">
            {visibleCount} on scope
          </p>
          <p className="text-xs text-muted">Simulated tracks</p>
        </div>
      </div>
      <div className="relative min-h-[420px] flex-1 bg-[#07140f]">
        <svg
          viewBox={`${minX} ${minY} ${width} ${height}`}
          className="h-full min-h-[420px] w-full"
          role="img"
          aria-label="Simulated airport schematic with scripted aircraft"
        >
          <defs>
            <pattern id="grass-grid" width="28" height="28" patternUnits="userSpaceOnUse">
              <path d="M28 0 H0 V28" fill="none" stroke="#143026" strokeWidth="0.6" />
            </pattern>
            <linearGradient id="pavement" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0" stopColor="#3a4456" />
              <stop offset="1" stopColor="#242c3a" />
            </linearGradient>
          </defs>
          <rect x={minX} y={minY} width={width} height={height} fill="#0b1a14" />
          <rect x={minX} y={minY} width={width} height={height} fill="url(#grass-grid)" />
          <rect
            x={airport.apron.x}
            y={airport.apron.y}
            width={airport.apron.width}
            height={airport.apron.height}
            rx="10"
            fill="#1a2332"
          />
          {airport.taxiways.map((taxiway) => (
            <polyline
              key={taxiway.id}
              points={taxiway.points.map((point) => point.join(",")).join(" ")}
              fill="none"
              stroke="#4a4030"
              strokeWidth={taxiway.width}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          ))}
          {airport.taxiways.map((taxiway) => (
            <polyline
              key={`${taxiway.id}-center`}
              points={taxiway.points.map((point) => point.join(",")).join(" ")}
              fill="none"
              stroke="#e6b15c"
              strokeWidth="1.4"
              strokeDasharray="7 8"
              strokeLinecap="round"
            />
          ))}
          {airport.taxiways.map((taxiway) => {
            const start = taxiway.points[0];
            const end = taxiway.points[1];
            if (!start || !end || Math.abs(start[0] - end[0]) > 1) return null;
            const y = Math.max(start[1], end[1]) - 12;
            return (
              <line
                key={`${taxiway.id}-hold`}
                x1={start[0] - 16}
                y1={y}
                x2={start[0] + 16}
                y2={y}
                stroke="#f5b942"
                strokeWidth="3"
              />
            );
          })}
          {airport.runways.map((runway) => (
            <g key={runway.id}>
              <rect x={runway.x} y={runway.y} width={runway.width} height={runway.height} rx="2" fill="url(#pavement)" />
              <RunwayMarkings runway={runway} />
            </g>
          ))}
          {airport.stands.map((stand) => (
            <g key={stand.id}>
              <rect
                x={stand.cx - stand.width / 2}
                y={stand.cy - stand.height / 2}
                width={stand.width}
                height={stand.height}
                rx="4"
                fill="#121a28"
                stroke="#3d5270"
              />
              <text
                x={stand.cx}
                y={stand.cy + 4}
                textAnchor="middle"
                fill="#93a4c0"
                fontSize="11"
                fontFamily="ui-monospace, monospace"
              >
                {stand.name}
              </text>
            </g>
          ))}
          <g>
            <rect
              x={airport.terminal.x}
              y={airport.terminal.y}
              width={airport.terminal.width}
              height={airport.terminal.height}
              rx="8"
              fill="#162033"
              stroke="#5ce1ff"
              strokeOpacity="0.45"
            />
            {Array.from({ length: 16 }, (_, index) => (
              <rect
                key={index}
                x={airport.terminal.x + 28 + index * 54}
                y={airport.terminal.y + 28}
                width="30"
                height="16"
                rx="2"
                fill="#1d4e68"
              />
            ))}
            <text
              x={airport.terminal.x + 24}
              y={airport.terminal.y + 20}
              fill="#e8eef8"
              fontSize="14"
              fontFamily="Segoe UI, sans-serif"
            >
              {airport.terminal.name}
            </text>
          </g>
          {scenario.aircraft.map((definition) => {
            const state = frame.aircraft.find((item) => item.id === definition.id);
            if (!state?.visible) return null;
            const trail = trailPoints(definition, frame.timeSec);
            const color = ACTIVITY_COLOR[state.activity];
            const selected = state.id === selectedId;
            return (
              <g key={state.id}>
                {trail.length > 1 ? (
                  <polyline
                    points={trail.map((point) => `${point.x},${point.y}`).join(" ")}
                    fill="none"
                    stroke={color}
                    strokeOpacity="0.55"
                    strokeWidth="2"
                  />
                ) : null}
                <g
                  className="aircraft-marker"
                  data-testid={`aircraft-${state.callsign}`}
                  transform={`translate(${state.x} ${state.y})`}
                  onClick={() => onSelect(state.id)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === " ") {
                      event.preventDefault();
                      onSelect(state.id);
                    }
                  }}
                  role="button"
                  tabIndex={0}
                  aria-label={`${state.callsign}, simulated ${ACTIVITY_LABEL[state.activity]}`}
                >
                  {selected ? <circle r="20" fill="none" stroke="#5ce1ff" strokeWidth="1.6" /> : null}
                  <g transform={`rotate(${state.heading})`}>
                    <path className="aircraft-body" d={PLANE} fill={color} stroke="#071018" strokeWidth="0.7" />
                  </g>
                  <text
                    y="28"
                    textAnchor="middle"
                    fill="#e8eef8"
                    fontSize="12"
                    fontFamily="ui-monospace, monospace"
                  >
                    {state.callsign}
                  </text>
                </g>
              </g>
            );
          })}
          <text x="36" y="700" fill="#93a4c0" fontSize="12" fontFamily="Segoe UI, sans-serif">
            Schematic — not to scale
          </text>
        </svg>
        <div className="pointer-events-none absolute left-3 top-3 rounded-full border border-amber/50 bg-[#10182a]/90 px-2.5 py-1 text-[11px] font-semibold tracking-wide text-amber">
          SIMULATED
        </div>
        <div className="pointer-events-none absolute bottom-3 right-3 flex flex-wrap justify-end gap-2">
          {(["parked", "taxiing", "taking_off", "landing"] as Activity[]).map((activity) => (
            <span
              key={activity}
              className="rounded-full border border-white/15 bg-[#10182a]/90 px-2 py-1 text-[11px] text-[#e2e8f0]"
            >
              <span className="mr-1 inline-block h-2 w-2 rounded-full" style={{ background: ACTIVITY_COLOR[activity] }} />
              {ACTIVITY_LABEL[activity]}
            </span>
          ))}
        </div>
      </div>
    </section>
  );
}

function RunwayMarkings({ runway }: { runway: Scenario["airport"]["runways"][number] }) {
  const horizontal = runway.width >= runway.height;
  const centerX = runway.x + runway.width / 2;
  const centerY = runway.y + runway.height / 2;
  if (horizontal) {
    return (
      <g>
        <line
          x1={runway.x + 46}
          y1={centerY}
          x2={runway.x + runway.width - 46}
          y2={centerY}
          stroke="#f4f7fb"
          strokeWidth="2"
          strokeDasharray="16 14"
        />
        <Threshold x={runway.x + 8} y={runway.y + 8} horizontal />
        <Threshold x={runway.x + runway.width - 28} y={runway.y + 8} horizontal />
        <text x={runway.x + 36} y={centerY + 4} fill="#f4f7fb" fontSize="14" fontFamily="ui-monospace, monospace">
          {runway.ends[0]}
        </text>
        <text
          x={runway.x + runway.width - 36}
          y={centerY + 4}
          fill="#f4f7fb"
          fontSize="14"
          textAnchor="end"
          fontFamily="ui-monospace, monospace"
        >
          {runway.ends[1]}
        </text>
      </g>
    );
  }
  return (
    <g>
      <line
        x1={centerX}
        y1={runway.y + 36}
        x2={centerX}
        y2={runway.y + runway.height - 36}
        stroke="#f4f7fb"
        strokeWidth="2"
        strokeDasharray="16 14"
      />
      <text x={centerX} y={runway.y + 22} fill="#f4f7fb" fontSize="13" textAnchor="middle" fontFamily="ui-monospace, monospace">
        {runway.ends[0]}
      </text>
      <text
        x={centerX}
        y={runway.y + runway.height - 10}
        fill="#f4f7fb"
        fontSize="13"
        textAnchor="middle"
        fontFamily="ui-monospace, monospace"
      >
        {runway.ends[1]}
      </text>
    </g>
  );
}

function Threshold({ x, y, horizontal }: { x: number; y: number; horizontal: boolean }) {
  return (
    <g>
      {Array.from({ length: 6 }, (_, index) =>
        horizontal ? (
          <rect key={index} x={x} y={y + index * 7} width="14" height="4" fill="#f4f7fb" />
        ) : (
          <rect key={index} x={x + index * 7} y={y} width="4" height="14" fill="#f4f7fb" />
        ),
      )}
    </g>
  );
}
