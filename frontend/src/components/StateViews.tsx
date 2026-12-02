interface ErrorStateProps {
  message: string;
  onRetry: () => void;
}

export function LoadingState() {
  return (
    <div className="grid gap-3" role="status" aria-live="polite">
      <div className="panel h-16 animate-pulse bg-panel-2" />
      <div className="grid gap-3 xl:grid-cols-12">
        <div className="panel h-[520px] animate-pulse bg-panel-2 xl:col-span-8" />
        <div className="panel h-[520px] animate-pulse bg-panel-2 xl:col-span-4" />
      </div>
      <p className="text-sm text-muted">Loading the simulated Harborfield scenario…</p>
    </div>
  );
}

export function ErrorState({ message, onRetry }: ErrorStateProps) {
  return (
    <div className="panel mx-auto max-w-xl p-6 text-center" role="alert">
      <p className="text-xs font-semibold uppercase tracking-[0.18em] text-alert">Scenario unavailable</p>
      <h2 className="mt-2 text-xl font-semibold">The dashboard could not load the simulation</h2>
      <p className="mt-2 text-sm text-muted">{message}</p>
      <button
        type="button"
        onClick={onRetry}
        className="mt-4 rounded-lg bg-cyan px-4 py-2 text-sm font-semibold text-bg"
      >
        Retry
      </button>
    </div>
  );
}
