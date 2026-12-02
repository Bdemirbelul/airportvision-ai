import { useEffect, useState } from "react";
import { apiUrl } from "../lib/api.ts";
import type { PipelineContract } from "../types/pipeline.ts";

const STAGE_LABELS: Record<string, string> = {
  detect: "Detect",
  track: "Track",
  segment: "Segment",
  classify_activity: "Classify activity",
};

export function PipelineCard() {
  const [contract, setContract] = useState<PipelineContract | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    let cancelled = false;
    fetch(apiUrl("/api/pipeline/contract"))
      .then(async (response) => {
        if (!response.ok) throw new Error("Pipeline contract request failed");
        return (await response.json()) as PipelineContract;
      })
      .then((body) => {
        if (!cancelled) setContract(body);
      })
      .catch(() => {
        if (!cancelled) setOffline(true);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const stages = contract?.stages ?? ["detect", "track", "segment", "classify_activity"];

  return (
    <section className="panel p-4">
      <div className="mb-2 flex items-center justify-between">
        <h2 className="text-sm font-semibold">AI pipeline</h2>
        <span className="text-[11px] font-semibold text-cyan">
          {contract?.activityImplemented ? "DETECT + TRACK + ACTIVITY" : contract?.trackerImplemented ? "DETECT + TRACK" : "DETECT ONLY"}
        </span>
      </div>
      <ol className="space-y-1 text-xs text-muted">
        {stages.map((stage) => (
          <li key={stage}>
            {STAGE_LABELS[stage] ?? stage}
            <span className="text-ink">
              {contract?.implemented ? " — running" : " — not running"}
            </span>
          </li>
        ))}
      </ol>
      {contract?.zonesImplemented ? (
        <p className="mt-2 text-xs text-muted">
          Camera zones stay on the video. Real Map projection runs only after a verified homography and a manual ground-contact approval.
        </p>
      ) : null}
      <p className="mt-3 text-xs text-muted">
        {contract
          ? `${contract.detector.modelName} · ${contract.detector.imageSize}px · ${contract.tracker.algorithm} buffer ${contract.tracker.trackBuffer} · ${contract.segmentationModel} · ${contract.activity.engine} · ${contract.activity.trajectoryEstimator}. ${contract.note}`
          : offline
            ? "The contract endpoint is offline."
            : "Loading the pipeline contract…"}
      </p>
    </section>
  );
}
