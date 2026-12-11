import { useEffect, useState } from "react";
import { apiUrl } from "../lib/api.ts";
import { ARCHITECTURE, SYNTHETIC_FIXTURE } from "../lib/researchV1.ts";
import type { ResearchArchitecture, ResearchFixture } from "../types/researchV1.ts";

const PROFILES = ["base", "large", "xl"] as const;

export function ResearchInspection() {
  const [fixture, setFixture] = useState<ResearchFixture>(SYNTHETIC_FIXTURE);
  const [architecture, setArchitecture] = useState<ResearchArchitecture>(ARCHITECTURE);
  const [origin, setOrigin] = useState("local synthetic fixture");
  const [profile, setProfile] = useState<(typeof PROFILES)[number]>("base");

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
    fetch(apiUrl("/api/research/v1/architecture"))
      .then(async (response) => {
        if (!response.ok) throw new Error("Architecture request failed");
        return (await response.json()) as ResearchArchitecture;
      })
      .then((body) => {
        if (!cancelled && body.readiness === "architecture-only" && body.training_authorized === false) {
          setArchitecture(body);
        }
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  const box = fixture.boxes[0];
  const track = fixture.tracks[0];

  return (
    <section className="panel p-4" aria-label="Research inspection">
      <div className="mb-2 flex items-center justify-between gap-3">
        <h2 className="text-sm font-semibold">Research inspection</h2>
        <span className="text-[11px] font-semibold text-amber-300">{origin}</span>
      </div>
      <p className="text-xs text-amber-200">{fixture.disclaimer}</p>
      <p className="mt-1 text-xs text-amber-200">{architecture.disclaimer}</p>

      <div className="mt-3 flex items-center gap-2 text-xs">
        <label htmlFor="research-profile">Profile</label>
        <select
          id="research-profile"
          className="border border-line bg-panel px-2 py-1 text-ink"
          value={profile}
          onChange={(event) => setProfile(event.target.value as (typeof PROFILES)[number])}
        >
          {PROFILES.map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
        </select>
        <span className="text-muted">Architecture only. This selector does not load weights.</span>
      </div>

      <dl className="mt-3 grid grid-cols-2 gap-2 text-xs text-muted">
        <div>
          <dt>Readiness</dt>
          <dd className="text-ink">{architecture.readiness}</dd>
        </div>
        <div>
          <dt>RGB parameters</dt>
          <dd className="text-ink">{architecture.rgb_parameters[profile].toLocaleString()}</dd>
        </div>
        <div>
          <dt>Complete configuration</dt>
          <dd className="text-ink">{architecture.complete_parameters[profile].toLocaleString()}</dd>
        </div>
        <div>
          <dt>Training</dt>
          <dd className="text-ink">{architecture.training_control}</dd>
        </div>
        <div>
          <dt>Validated inference</dt>
          <dd className="text-ink">{fixture.readiness.validated_inference ? "yes" : "no"}</dd>
        </div>
        <div>
          <dt>Certified alert</dt>
          <dd className="text-ink">{fixture.events[0]?.certified_alert ? "yes" : "no"}</dd>
        </div>
      </dl>

      <p className="mt-3 text-xs text-muted">Enabled branches, all optional and untrained: {architecture.branches.join(", ")}.</p>

      <div className="mt-3 grid gap-2 text-xs text-muted">
        <p>Synthetic edge map, motion mask, and optical-flow glyph. These drawings are fixtures, not camera measurements.</p>
        <svg viewBox="0 0 40 28" className="h-16 w-full border border-line" role="img" aria-label="Synthetic fixture overlay">
          {box ? (
            <rect x={box.x1} y={box.y1} width={box.x2 - box.x1} height={box.y2 - box.y1} fill="none" stroke="currentColor" />
          ) : null}
          <path d="M22 14 H32" stroke="currentColor" />
          <path d="M32 14 l-3 -2 M32 14 l-3 2" stroke="currentColor" />
          <text x="1" y="6" fill="currentColor" fontSize="3">
            synthetic-fixture
          </text>
        </svg>
      </div>

      <dl className="mt-3 grid grid-cols-2 gap-2 text-xs text-muted">
        <div>
          <dt>Fixture box</dt>
          <dd className="text-ink">{box ? `${box.class_name} ${box.source}` : "none"}</dd>
        </div>
        <div>
          <dt>Trajectory</dt>
          <dd className="text-ink">{track ? track.points.map((point) => point.join(",")).join(" → ") : "none"}</dd>
        </div>
        <div>
          <dt>Activity</dt>
          <dd className="text-ink">{track?.activity ?? "unknown"}</dd>
        </div>
        <div>
          <dt>Zone</dt>
          <dd className="text-ink">{fixture.zones[0] ?? "none"}</dd>
        </div>
        <div>
          <dt>Stand occupancy</dt>
          <dd className="text-ink">{fixture.occupancy["fixture-stand"] ?? "unknown"}</dd>
        </div>
        <div>
          <dt>Scene relation</dt>
          <dd className="text-ink">fixture box inside fixture-stand</dd>
        </div>
        <div>
          <dt>Event</dt>
          <dd className="text-ink">{fixture.events[0]?.event_type ?? "none"}</dd>
        </div>
        <div>
          <dt>Segmentation overlay</dt>
          <dd className="text-ink">not predicted; fixture has no mask</dd>
        </div>
      </dl>
      <p className="mt-3 text-xs text-muted">
        Future training stages A through F stay behind the server authorization guard. This page has no control that enables training.
      </p>
    </section>
  );
}
