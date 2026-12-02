import type { ReactNode } from "react";
import {
  Clapperboard,
  FlaskConical,
  LayoutDashboard,
  Map,
  Settings,
  SquarePen,
} from "lucide-react";

export type WorkspaceId = "overview" | "video" | "dataset" | "map" | "evaluations" | "settings";

const NAV: { id: WorkspaceId; label: string; testId: string; icon: typeof LayoutDashboard }[] = [
  { id: "overview", label: "Overview", testId: "nav-overview", icon: LayoutDashboard },
  { id: "video", label: "Video Analysis", testId: "nav-video", icon: Clapperboard },
  { id: "dataset", label: "Dataset Studio", testId: "step-dataset", icon: SquarePen },
  { id: "map", label: "Airport Map", testId: "surface-harborfield", icon: Map },
  { id: "evaluations", label: "Evaluations", testId: "step-evaluate", icon: FlaskConical },
  { id: "settings", label: "Settings", testId: "nav-settings", icon: Settings },
];

const TITLES: Record<WorkspaceId, string> = {
  overview: "Overview",
  video: "Video Analysis",
  dataset: "Dataset Studio",
  map: "Airport Map",
  evaluations: "Evaluations",
  settings: "Settings",
};

export function WorkspaceShell({
  workspace,
  onWorkspace,
  fileName,
  status,
  apiStatus,
  children,
}: {
  workspace: WorkspaceId;
  onWorkspace: (id: WorkspaceId) => void;
  fileName: string | null;
  status: string | null;
  apiStatus: "checking" | "online" | "offline";
  children: ReactNode;
}) {
  const apiLabel = apiStatus === "online" ? "API online" : apiStatus === "offline" ? "API offline" : "Checking API";

  return (
    <div className="flex h-screen overflow-hidden bg-bg text-ink">
      <nav className="flex w-[68px] shrink-0 flex-col items-center gap-1 border-r border-line bg-panel py-3" aria-label="Workspace">
        <span className="mb-2 grid h-9 w-9 place-items-center rounded-md bg-[#eff6ff] text-cyan" title="AirportVision">
          <svg viewBox="0 0 32 32" className="h-5 w-5" aria-hidden="true">
            <circle cx="16" cy="16" r="10" fill="none" stroke="currentColor" strokeWidth="1.6" />
            <path d="M16 6v8l6 2" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
          </svg>
        </span>
        {NAV.map((item) => {
          const Icon = item.icon;
          const active = workspace === item.id;
          return (
            <button
              key={item.id}
              type="button"
              data-testid={item.testId}
              aria-current={active ? "page" : undefined}
              aria-label={item.label}
              onClick={() => onWorkspace(item.id)}
              className={`group relative grid h-10 w-10 place-items-center rounded-md ${active ? "bg-[#eff6ff] text-cyan" : "text-muted hover:bg-panel-2 hover:text-ink"}`}
            >
              <Icon size={18} strokeWidth={1.75} />
              <span className="nav-tip hidden group-hover:block group-focus-visible:block">{item.label}</span>
            </button>
          );
        })}
      </nav>
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 shrink-0 items-center gap-4 border-b border-line bg-panel px-4">
          <div className="min-w-0">
            <p className="text-[13px] font-semibold leading-4">AirportVision</p>
            <p className="truncate text-xs text-muted">{TITLES[workspace]}{fileName ? ` / ${fileName}` : ""}</p>
          </div>
          <div className="ml-auto flex items-center gap-3 text-xs text-muted">
            {status ? <span className="max-w-[280px] truncate text-ink">{status}</span> : null}
            <span className="inline-flex items-center gap-1.5">
              <span className={`h-1.5 w-1.5 rounded-full ${apiStatus === "online" ? "bg-ok" : apiStatus === "offline" ? "bg-alert" : "bg-amber"}`} />
              {apiLabel}
            </span>
          </div>
        </header>
        <div className="min-h-0 flex-1 overflow-hidden">{children}</div>
      </div>
    </div>
  );
}
