export interface ResearchBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  class_name: string;
  confidence: number;
  source: string;
}

export interface ResearchTrack {
  track_id: number;
  class_name: string;
  points: number[][];
  activity: string;
  uncertainty: number;
}

export interface ResearchEventRecord {
  event_type: string;
  object_ids: number[];
  start_timestamp: number;
  end_timestamp: number;
  uncertainty: number;
  rule: string;
  coordinate_system: string;
  certified_alert: boolean;
}

export interface ResearchReadiness {
  schema_version: string;
  detector_trained: boolean;
  segmentation_trained: boolean;
  validated_inference: boolean;
  production_connected: boolean;
  training_authorized: boolean;
}

export interface ResearchArchitecture {
  schema_version: string;
  readiness: "architecture-only";
  training_authorized: false;
  training_control: "disabled";
  disclaimer: string;
  rgb_parameters: Record<string, number>;
  complete_parameters: Record<string, number>;
  branches: string[];
}

export interface ResearchFixture {
  schema_version: string;
  kind: "synthetic-fixture";
  disclaimer: string;
  coordinate_system: string;
  boxes: ResearchBox[];
  tracks: ResearchTrack[];
  zones: string[];
  occupancy: Record<string, string>;
  events: ResearchEventRecord[];
  readiness: ResearchReadiness;
}
