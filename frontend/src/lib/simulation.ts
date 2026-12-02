import type {
  AircraftDefinition,
  AircraftState,
  Keyframe,
  RunwayOccupancy,
  Scenario,
  SimEvent,
  SimulationFrame,
} from "../types/scenario.ts";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function parseScenario(value: unknown): Scenario {
  if (!isRecord(value)) throw new Error("Scenario payload is invalid");
  if (value.isSimulated !== true || value.source !== "simulation") {
    throw new Error("Scenario is not marked as simulated");
  }
  if (typeof value.disclaimer !== "string" || !value.disclaimer.toLowerCase().includes("not")) {
    throw new Error("Scenario disclaimer is missing");
  }
  if (typeof value.durationSec !== "number" || value.durationSec <= 0) {
    throw new Error("Scenario duration is invalid");
  }
  if (!Array.isArray(value.aircraft) || value.aircraft.length === 0) {
    throw new Error("Scenario has no aircraft");
  }
  if (!Array.isArray(value.events)) throw new Error("Scenario has no events");
  if (!isRecord(value.airport) || !Array.isArray(value.airport.runways)) {
    throw new Error("Scenario airport layout is invalid");
  }
  for (const event of value.events) {
    if (!isRecord(event) || event.isSimulated !== true || event.source !== "simulation") {
      throw new Error("An event is not explicitly simulated");
    }
    if (typeof event.message !== "string" || !event.message.toLowerCase().startsWith("simulated")) {
      throw new Error("An event is missing its simulated label");
    }
  }
  return value as unknown as Scenario;
}

export function lerp(start: number, end: number, amount: number): number {
  return start + (end - start) * amount;
}

export function lerpHeading(start: number, end: number, amount: number): number {
  const delta = ((end - start + 180) % 360 + 360) % 360 - 180;
  return ((start + delta * amount) % 360 + 360) % 360;
}

function segment(frames: Keyframe[], time: number): { left: Keyframe; right: Keyframe; amount: number } {
  const first = frames[0];
  const last = frames[frames.length - 1];
  if (!first || !last) {
    throw new Error("Aircraft is missing keyframes");
  }
  if (time <= first.t) return { left: first, right: first, amount: 0 };
  if (time >= last.t) return { left: last, right: last, amount: 0 };
  const exact = frames.find((frame) => frame.t === time);
  if (exact) return { left: exact, right: exact, amount: 0 };
  for (let index = 0; index < frames.length - 1; index += 1) {
    const left = frames[index];
    const right = frames[index + 1];
    if (left && right && time > left.t && time < right.t) {
      const span = right.t - left.t;
      return { left, right, amount: span === 0 ? 0 : (time - left.t) / span };
    }
  }
  return { left: last, right: last, amount: 0 };
}

export function sampleAircraft(aircraft: AircraftDefinition, time: number): AircraftState {
  const { left, right, amount } = segment(aircraft.keyframes, time);
  const same = left === right || left.t === right.t;
  return {
    id: aircraft.id,
    callsign: aircraft.callsign,
    registration: aircraft.registration,
    aircraftType: aircraft.aircraftType,
    t: time,
    x: same ? left.x : lerp(left.x, right.x, amount),
    y: same ? left.y : lerp(left.y, right.y, amount),
    heading: same ? left.heading : lerpHeading(left.heading, right.heading, amount),
    speedKts: same ? left.speedKts : lerp(left.speedKts, right.speedKts, amount),
    activity: left.activity,
    visible: left.visible,
    standId: left.standId,
    locationLabel: left.locationLabel,
    isSimulated: true,
    source: "simulation",
  };
}

function contains(x: number, y: number, runwayX: number, runwayY: number, width: number, height: number): boolean {
  return runwayX <= x && x <= runwayX + width && runwayY <= y && y <= runwayY + height;
}

export function runwayOccupancy(scenario: Scenario, aircraft: AircraftState[]): RunwayOccupancy[] {
  return scenario.airport.runways.map((runway) => {
    const occupants = aircraft
      .filter(
        (item) => item.visible && contains(item.x, item.y, runway.x, runway.y, runway.width, runway.height),
      )
      .sort((a, b) => a.callsign.localeCompare(b.callsign));
    return {
      runwayId: runway.id,
      name: runway.name,
      occupied: occupants.length > 0,
      aircraftIds: occupants.map((item) => item.id),
      callsigns: occupants.map((item) => item.callsign),
      isSimulated: true,
    };
  });
}

export function eventsUntil(events: SimEvent[], time: number): SimEvent[] {
  return events.filter((event) => event.t <= time).sort((a, b) => a.t - b.t || a.id.localeCompare(b.id));
}

export function clampTime(time: number, duration: number): number {
  if (!Number.isFinite(time)) return 0;
  return Math.min(duration, Math.max(0, time));
}

export function sampleScenario(scenario: Scenario, time: number): SimulationFrame {
  const timeSec = clampTime(time, scenario.durationSec);
  const aircraft = scenario.aircraft.map((item) => sampleAircraft(item, timeSec));
  return {
    timeSec,
    aircraft,
    runways: runwayOccupancy(scenario, aircraft),
    events: eventsUntil(scenario.events, timeSec),
  };
}

export function trailPoints(
  aircraft: AircraftDefinition,
  time: number,
  steps = 8,
  stepSec = 0.75,
): Array<{ x: number; y: number }> {
  const points: Array<{ x: number; y: number }> = [];
  for (let index = steps; index >= 0; index -= 1) {
    const sample = sampleAircraft(aircraft, Math.max(0, time - index * stepSec));
    if (sample.visible) points.push({ x: sample.x, y: sample.y });
  }
  return points;
}
