export type Activity = "parked" | "taxiing" | "taking_off" | "landing" | "unknown";

export interface RectFeature {
  name: string;
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface RunwayGeometry {
  id: string;
  name: string;
  x: number;
  y: number;
  width: number;
  height: number;
  ends: [string, string];
  heading: number;
}

export interface TaxiwayGeometry {
  id: string;
  name: string;
  width: number;
  points: [number, number][];
}

export interface StandGeometry {
  id: string;
  name: string;
  cx: number;
  cy: number;
  width: number;
  height: number;
  heading: number;
}

export interface Zone {
  id: string;
  name: string;
  kind: "runway" | "taxiway" | "stand" | "apron" | "hold_short" | "threshold";
  coordinateSpace: "schematic" | "image" | "world_meters";
  polygon: [number, number][];
}

export interface AirportLayout {
  viewBox: [number, number, number, number];
  terminal: RectFeature;
  apron: RectFeature;
  runways: RunwayGeometry[];
  taxiways: TaxiwayGeometry[];
  stands: StandGeometry[];
  zones: Zone[];
}

export interface Keyframe {
  t: number;
  x: number;
  y: number;
  heading: number;
  speedKts: number;
  activity: Activity;
  visible: boolean;
  standId: string | null;
  locationLabel: string;
}

export interface AircraftDefinition {
  id: string;
  callsign: string;
  registration: string;
  aircraftType: string;
  keyframes: Keyframe[];
}

export interface SimEvent {
  id: string;
  t: number;
  severity: "info" | "caution";
  aircraftId: string | null;
  runwayId: string | null;
  activity: Activity | null;
  title: string;
  message: string;
  isSimulated: true;
  source: "simulation";
}

export interface Scenario {
  id: string;
  name: string;
  airportCode: string;
  disclaimer: string;
  isSimulated: true;
  source: "simulation";
  durationSec: number;
  airport: AirportLayout;
  aircraft: AircraftDefinition[];
  events: SimEvent[];
}

export interface AircraftState {
  id: string;
  callsign: string;
  registration: string;
  aircraftType: string;
  t: number;
  x: number;
  y: number;
  heading: number;
  speedKts: number;
  activity: Activity;
  visible: boolean;
  standId: string | null;
  locationLabel: string;
  isSimulated: true;
  source: "simulation";
}

export interface RunwayOccupancy {
  runwayId: string;
  name: string;
  occupied: boolean;
  aircraftIds: string[];
  callsigns: string[];
  isSimulated: true;
}

export interface SimulationFrame {
  timeSec: number;
  aircraft: AircraftState[];
  runways: RunwayOccupancy[];
  events: SimEvent[];
}
