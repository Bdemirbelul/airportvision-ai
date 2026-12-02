import { useEffect, useState } from "react";
import { apiUrl } from "../lib/api.ts";

interface ReviewRow {
  raw: string;
  frequency: number;
  proposedCanonical: string | null;
  ambiguity: string;
  detectionEligible: boolean;
  segmentationEligible: boolean;
  humanApproval: string;
  rationale: string;
  cropAvailable: boolean;
}

interface ReviewBody {
  navigation: string;
  pendingCount: number;
  rows: ReviewRow[];
}

export function AvssReview() {
  const [body, setBody] = useState<ReviewBody | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    void fetch(apiUrl("/api/research/avss-review"))
      .then(async (response) => {
        if (!response.ok) throw new Error("The AVSS review list could not be loaded.");
        return response.json() as Promise<ReviewBody>;
      })
      .then((payload) => {
        if (!cancelled) setBody(payload);
      })
      .catch((caught: unknown) => {
        if (!cancelled) setError(caught instanceof Error ? caught.message : "The AVSS review list could not be loaded.");
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <section className="mt-3 border border-line p-3 text-xs" data-testid="avss-class-review">
      <p className="font-semibold">AVSS class review</p>
      <p className="mt-1 text-muted">{body?.navigation ?? "Open Dataset Studio. The AVSS class review list is at the top of that page."}</p>
      {error ? <p className="mt-2 text-alert">{error}</p> : null}
      <p className="mt-2" data-testid="avss-pending-count">{body ? `${body.pendingCount} semantic decisions remain pending.` : "Review status is loading."}</p>
      <div className="mt-2 grid gap-2">
        {(body?.rows ?? []).map((row) => (
          <div key={row.raw} className="border border-line p-2">
            <p>
              {row.raw} · {row.frequency} polygons · proposed {row.proposedCanonical ?? "no canonical class"} · {row.humanApproval}
            </p>
            <p className="text-muted">Detection eligible: {row.detectionEligible ? "yes" : "no"}. Segmentation eligible: {row.segmentationEligible ? "yes" : "no"}. {row.rationale}</p>
            {row.cropAvailable ? (
              <button type="button" className="mt-1 text-cyan" onClick={() => setOpen(open === row.raw ? null : row.raw)}>
                {open === row.raw ? "Hide example" : "Show example crop"}
              </button>
            ) : null}
            {open === row.raw ? (
              <img
                className="mt-2 max-h-40"
                alt={`${row.raw} polygon crop`}
                src={apiUrl(`/api/research/avss-review/crop?label=${encodeURIComponent(row.raw)}`)}
              />
            ) : null}
          </div>
        ))}
      </div>
    </section>
  );
}
