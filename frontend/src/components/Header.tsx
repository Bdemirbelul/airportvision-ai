import { useEffect, useState } from "react";

function useUtcClock(): string {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const timer = window.setInterval(() => setNow(new Date()), 1000);
    return () => window.clearInterval(timer);
  }, []);
  return now.toISOString().slice(11, 19);
}

interface HeaderProps {
  apiStatus: "checking" | "online" | "offline";
  scenarioName: string;
  airportCode: string;
}

export function Header({ apiStatus, scenarioName, airportCode }: HeaderProps) {
  const clock = useUtcClock();
  const apiLabel = apiStatus === "online" ? "API online" : apiStatus === "offline" ? "API offline" : "API checking";
  const apiColor = apiStatus === "online" ? "bg-ok" : apiStatus === "offline" ? "bg-alert" : "bg-amber";

  return (
    <header className="border-b border-line bg-panel/90 backdrop-blur">
      <div className="mx-auto flex max-w-[1680px] flex-wrap items-center justify-between gap-4 px-4 py-3">
        <div className="flex items-center gap-3">
          <span className="grid h-10 w-10 place-items-center rounded-xl border border-cyan/40 bg-cyan/10 text-cyan">
            <svg viewBox="0 0 32 32" className="h-6 w-6" aria-hidden="true">
              <circle cx="16" cy="16" r="10" fill="none" stroke="currentColor" strokeWidth="1.4" />
              <circle cx="16" cy="16" r="4" fill="none" stroke="currentColor" strokeWidth="1.2" />
              <path d="M16 5 L18 16 L16 14 L14 16 Z" fill="#f5b942" />
            </svg>
          </span>
          <div>
            <p className="text-[11px] font-semibold uppercase tracking-[0.22em] text-cyan">AirportVision AI</p>
            <h1 className="text-lg font-semibold leading-tight">Surface operations</h1>
          </div>
        </div>
        <div className="text-center">
          <p className="text-sm font-medium">{scenarioName}</p>
          <p className="font-mono text-xs text-muted">{airportCode} · fictional demo aerodrome</p>
        </div>
        <div className="flex items-center gap-3">
          <span className="rounded-full border border-amber/50 bg-amber/15 px-3 py-1 text-xs font-semibold tracking-wide text-amber">
            SIMULATION
          </span>
          <span className="flex items-center gap-2 rounded-full border border-line px-3 py-1 text-xs text-muted">
            <span className={`h-2 w-2 rounded-full ${apiColor}`} />
            {apiLabel}
          </span>
          <time className="font-mono text-sm text-ink" dateTime={clock}>
            {clock} UTC
          </time>
        </div>
      </div>
    </header>
  );
}
