import { useEffect, useState } from "react";
import { apiUrl } from "../lib/api.ts";
import { SYNTHETIC_FIXTURE } from "../lib/researchV1.ts";
import type { ResearchFixture } from "../types/researchV1.ts";

export function ResearchInspection() {
  const [fixture, setFixture] = useState<ResearchFixture>(SYNTHETIC_FIXTURE);
  const [origin, setOrigin] = useState("local synthetic fixture");

  useEffect(() => {
    let cancelled = false;
    fetch(apiUrl("/api/research/v1/fixture"))
      .then(async (response) => {
        if (!response.ok) throw new Error("Research fixture request failed");
        return (await response.json()) as ResearchFixture;
      })
      .then((body) => {
        if (!cancelled && body.kind === "synthetic-fixture") {
          setFixture(body);
          setOrigin("research API synthetic fixture");
        }
      })
      .catch(() => {
        if (!cancelled) setOrigin("local synthetic fixture");
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <section className="panel p-4" aria-label="Research inspection">
      <div className="mb-2 flex items-center justify-between gap-3">
        <h2 className="text-sm font-semibold">Research inspection</h2>
        <span className="text-[11px] font-semibold text-amber-300">{origin}</span>
      </div>
      <p className="text-xs text-amber-200">{fixture.disclaimer}</p>
      <dl className="mt-3 grid grid-cols-2 gap-2 text-xs text-muted">
        <div>
          <dt>Schema</dt>
          <dd className="text-ink">{fixture.schema_version}</dd>
        </div>
        <div>
          <dt>Validated inference</dt>
          <dd className="text-ink">{fixture.readiness.validated_inference ? "yes" : "no"}</dd>
        </div>
        <div>
          <dt>Fixture box</dt>
          <dd className="text-ink">{fixture.boxes[0]?.class_name ?? "none"}</dd>
        </div>
        <div>
          <dt>Stand occupancy</dt>
          <dd className="text-ink">{fixture.occupancy["fixture-stand"] ?? "unknown"}</dd>
        </div>
        <div>
          <dt>Activity</dt>
          <dd className="text-ink">{fixture.tracks[0]?.activity ?? "unknown"}</dd>
        </div>
        <div>
          <dt>Certified alert</dt>
          <dd className="text-ink">{fixture.events[0]?.certified_alert ? "yes" : "no"}</dd>
        </div>
      </dl>
    </section>
  );
}
