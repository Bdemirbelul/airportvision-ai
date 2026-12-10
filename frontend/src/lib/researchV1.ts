import type { ResearchFixture } from "../types/researchV1.ts";

export const SYNTHETIC_FIXTURE: ResearchFixture = {
  schema_version: "airportvisionnet-research-v1",
  kind: "synthetic-fixture",
  disclaimer: "Synthetic research fixture. Not an airport analysis and not a model prediction.",
  coordinate_system: "fixture-image",
  boxes: [{ x1: 8, y1: 8, x2: 20, y2: 16, class_name: "aircraft", confidence: 0, source: "synthetic-fixture" }],
  tracks: [{ track_id: 1, class_name: "aircraft", points: [[8, 8], [10, 8]], activity: "unknown", uncertainty: 1 }],
  zones: ["fixture-stand"],
  occupancy: { "fixture-stand": "unknown" },
  events: [
    {
      event_type: "track_disappearance",
      object_ids: [1],
      start_timestamp: 0,
      end_timestamp: 0,
      uncertainty: 1,
      rule: "fixture",
      coordinate_system: "fixture-image",
      certified_alert: false,
    },
  ],
  readiness: {
    schema_version: "airportvisionnet-research-v1",
    detector_trained: false,
    segmentation_trained: false,
    validated_inference: false,
    production_connected: false,
    training_authorized: false,
  },
};
