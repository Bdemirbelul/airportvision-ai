import { useCallback, useEffect, useState } from "react";
import { apiUrl } from "../lib/api.ts";
import type { HealthResponse } from "../types/api.ts";

export type HealthState =
  | { status: "checking" }
  | { status: "online"; health: HealthResponse }
  | { status: "offline" };

export function useApiHealth(): HealthState {
  const [state, setState] = useState<HealthState>({ status: "checking" });

  const refresh = useCallback(async () => {
    try {
      const response = await fetch(apiUrl("/api/health"));
      if (!response.ok) throw new Error(`Health check failed (${response.status})`);
      const health = (await response.json()) as HealthResponse;
      setState({ status: "online", health });
    } catch {
      setState({ status: "offline" });
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), 10000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  return state;
}
