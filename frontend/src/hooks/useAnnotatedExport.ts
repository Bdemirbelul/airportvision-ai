import { useCallback, useEffect, useState } from "react";
import { apiUrl } from "../lib/api.ts";
import { errorDetail } from "../lib/upload.ts";

export type ExportMode = "detections" | "tracks" | "segmentation" | "combined";

export interface ExportJob {
  id: string;
  analysisId: string;
  uploadId: string;
  mode: ExportMode;
  status: "queued" | "running" | "completed" | "failed";
  progress: number;
  framesWritten: number;
  frameCount: number | null;
  width: number | null;
  height: number | null;
  fps: number | null;
  weights: string;
  filename: string | null;
  error: string | null;
  source: "stored-analysis";
}

const TERMINAL = new Set<ExportJob["status"]>(["completed", "failed"]);

export function useAnnotatedExport(analysisId: string | null) {
  const [job, setJob] = useState<ExportJob | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setJob(null);
    setError(null);
  }, [analysisId]);

  const watch = useCallback((exportIdToWatch: string) => {
    setError(null);
    setJob((current) => (current?.id === exportIdToWatch ? current : {
      id: exportIdToWatch,
      analysisId: analysisId ?? "",
      uploadId: "",
      mode: "combined",
      status: "queued",
      progress: 0,
      framesWritten: 0,
      frameCount: null,
      width: null,
      height: null,
      fps: null,
      weights: "",
      filename: null,
      error: null,
      source: "stored-analysis",
    }));
  }, [analysisId]);

  const start = useCallback(
    async (mode: ExportMode, includeZones = false, opacity = 0.45) => {
      if (!analysisId) return;
      setError(null);
      const response = await fetch(apiUrl(`/api/analysis/${analysisId}/export`), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode, includeZones, opacity }),
      });
      const payload: unknown = await response.json().catch(() => null);
      if (!response.ok) {
        const message = errorDetail(payload, "Export could not be started");
        setError(message);
        throw new Error(message);
      }
      setJob(payload as ExportJob);
    },
    [analysisId],
  );

  const exportId = job?.id ?? null;
  const exportStatus = job?.status ?? null;

  useEffect(() => {
    if (!exportId || !exportStatus || TERMINAL.has(exportStatus)) return;
    let stopped = false;
    const timer = window.setInterval(() => {
      void fetch(apiUrl(`/api/exports/${exportId}`))
        .then(async (response) => {
          const payload: unknown = await response.json().catch(() => null);
          if (stopped || !response.ok || !payload || typeof payload !== "object") return;
          const next = payload as ExportJob;
          setJob(next);
          if (next.status === "failed") setError(next.error || "Export failed");
        })
        .catch(() => undefined);
    }, 400);
    return () => {
      stopped = true;
      window.clearInterval(timer);
    };
  }, [exportId, exportStatus]);

  return { job, error, start, watch };
}
