import { Dashboard } from "./components/Dashboard.tsx";
import { ErrorState, LoadingState } from "./components/StateViews.tsx";
import { useApiHealth } from "./hooks/useApiHealth.ts";
import { useScenario } from "./hooks/useScenario.ts";
import { DEFAULT_MAX_UPLOAD_BYTES } from "./lib/upload.ts";

export default function App() {
  const health = useApiHealth();
  const scenarioState = useScenario();
  const maxUploadBytes = health.status === "online" ? health.health.maxUploadBytes : DEFAULT_MAX_UPLOAD_BYTES;
  const scenarioName = scenarioState.status === "ready" ? scenarioState.scenario.name : "Harborfield Demo Aerodrome";
  const airportCode = scenarioState.status === "ready" ? scenarioState.scenario.airportCode : "XHF1";

  return (
    <div className="h-screen overflow-hidden bg-bg text-ink">
      {scenarioState.status === "loading" ? <LoadingState /> : null}
      {scenarioState.status === "error" ? (
        <ErrorState message={scenarioState.message} onRetry={scenarioState.reload} />
      ) : null}
      {scenarioState.status === "ready" ? (
        <Dashboard
          scenario={scenarioState.scenario}
          maxUploadBytes={maxUploadBytes}
          apiStatus={health.status}
          simulationWarning={scenarioState.warning}
        />
      ) : null}
      <span className="sr-only">{scenarioName} {airportCode}</span>
    </div>
  );
}
