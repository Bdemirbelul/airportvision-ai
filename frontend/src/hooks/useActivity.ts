import { useEffect, useState } from "react";
import { apiUrl } from "../lib/api.ts";
import { errorDetail } from "../lib/upload.ts";
import type { ActivityEvent, ActivityInterval } from "../lib/activity.ts";

interface ActivityPayload {
  activities: ActivityInterval[];
  events: ActivityEvent[];
  abstentionRate: number | null;
  limitation: string;
  classifierVersion: string | null;
  trajectoryEstimator: string | null;
  cameraSamplingNote: string | null;
  loadError: string | null;
}

const empty: ActivityPayload = {
  activities: [],
  events: [],
  abstentionRate: null,
  limitation: "",
  classifierVersion: null,
  trajectoryEstimator: null,
  cameraSamplingNote: null,
  loadError: null,
};

export function useActivity(jobId: string | null, jobStatus: string | null) {
  const [payload, setPayload] = useState<ActivityPayload>(empty);

  useEffect(() => {
    if (!jobId || (jobStatus !== "running" && jobStatus !== "completed")) {
      setPayload(empty);
      return;
    }
    let cancelled = false;
    const load = () => {
      void Promise.all([
        fetch(apiUrl(`/api/analysis/${jobId}/activities`)),
        fetch(apiUrl(`/api/analysis/${jobId}/activity-events`)),
        fetch(apiUrl(`/api/analysis/${jobId}/activities/statistics`)),
      ])
        .then(async ([activities, events, statistics]) => {
          if (!activities.ok || !events.ok || !statistics.ok) {
            const failed = !activities.ok ? activities : !events.ok ? events : statistics;
            const body = await failed.json().catch(() => null);
            throw new Error(errorDetail(body, `Activity request failed (${failed.status})`));
          }
          const activityBody = (await activities.json()) as {
            activities: ActivityInterval[];
            limitation: string;
            classifierVersion?: string;
            trajectoryEstimator?: string | null;
            cameraSamplingNote?: string | null;
          };
          const eventBody = (await events.json()) as { events: ActivityEvent[] };
          const statsBody = (await statistics.json()) as {
            abstentionRate: number | null;
            classifierVersion?: string;
            trajectoryEstimator?: string | null;
            cameraSamplingNote?: string | null;
          };
          if (!cancelled) {
            setPayload({
              activities: activityBody.activities,
              events: eventBody.events,
              abstentionRate: statsBody.abstentionRate,
              limitation: activityBody.limitation,
              classifierVersion: statsBody.classifierVersion ?? activityBody.classifierVersion ?? null,
              trajectoryEstimator: statsBody.trajectoryEstimator ?? activityBody.trajectoryEstimator ?? null,
              cameraSamplingNote: statsBody.cameraSamplingNote ?? activityBody.cameraSamplingNote ?? null,
              loadError: null,
            });
          }
        })
        .catch((error: unknown) => {
          if (!cancelled) {
            setPayload({
              ...empty,
              loadError: error instanceof Error ? error.message : "Activity processing failed",
            });
          }
        });
    };
    load();
    if (jobStatus !== "running") return () => {
      cancelled = true;
    };
    const timer = window.setInterval(load, 2000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [jobId, jobStatus]);

  return payload;
}
