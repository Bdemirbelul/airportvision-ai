import { useCallback, useEffect, useState } from "react";
import { apiUrl } from "../lib/api.ts";
import { parseScenario } from "../lib/simulation.ts";
import type { Scenario } from "../types/scenario.ts";

export type ScenarioLoad =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; scenario: Scenario; warning: string | null };

export function useScenario(): ScenarioLoad & { reload: () => void } {
  const [state, setState] = useState<ScenarioLoad>({ status: "loading" });

  const reload = useCallback(async () => {
    setState({ status: "loading" });
    let apiError = "The scenario API is unavailable";
    try {
      const response = await fetch(apiUrl("/api/simulation/scenario"));
      if (!response.ok) throw new Error(`Scenario request failed (${response.status})`);
      setState({ status: "ready", scenario: parseScenario(await response.json()), warning: null });
      return;
    } catch (error) {
      apiError = error instanceof Error ? error.message : apiError;
    }

    try {
      const response = await fetch("/scenario.json");
      if (!response.ok) throw new Error(`Local scenario request failed (${response.status})`);
      setState({
        status: "ready",
        scenario: parseScenario(await response.json()),
        warning: `${apiError}. Showing the local simulated scenario file instead.`,
      });
    } catch (error) {
      const localError = error instanceof Error ? error.message : "The local scenario file is missing";
      setState({ status: "error", message: `${apiError}. ${localError}` });
    }
  }, []);

  useEffect(() => {
    void reload();
  }, [reload]);

  return { ...state, reload: () => void reload() };
}
