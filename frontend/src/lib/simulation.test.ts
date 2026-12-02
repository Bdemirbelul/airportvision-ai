import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { lerpHeading, parseScenario, sampleScenario } from "./simulation.ts";

const scenarioPath = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../shared/scenario.json");
const scenario = parseScenario(JSON.parse(readFileSync(scenarioPath, "utf8")));

function callsign(frame: ReturnType<typeof sampleScenario>, name: string) {
  const aircraft = frame.aircraft.find((item) => item.callsign === name);
  if (!aircraft) throw new Error(`Missing ${name}`);
  return aircraft;
}

describe("simulation", () => {
  it("wraps headings across north", () => {
    expect(lerpHeading(350, 10, 0.5)).toBeCloseTo(0);
    expect(lerpHeading(90, 180, 0.5)).toBeCloseTo(135);
  });

  it("keeps parked aircraft fixed and labels every event as simulated", () => {
    const frame = sampleScenario(scenario, 12.5);
    const parked = callsign(frame, "AVN101");
    expect(parked.activity).toBe("parked");
    expect(parked.x).toBeCloseTo(320);
    expect(parked.y).toBeCloseTo(182);
    expect(parked.isSimulated).toBe(true);
    expect(scenario.events.every((event) => event.message.toLowerCase().startsWith("simulated"))).toBe(true);
  });

  it("interpolates the takeoff and marks both runways occupied at the crossing", () => {
    expect(callsign(sampleScenario(scenario, 5), "AVN318").activity).toBe("taxiing");
    expect(callsign(sampleScenario(scenario, 6), "AVN318").activity).toBe("taking_off");
    const rolling = callsign(sampleScenario(scenario, 10), "AVN318");
    expect(rolling.x).toBeCloseTo(376.6666667);
    expect(rolling.speedKts).toBeCloseTo(83.3333333);
    const crossing = sampleScenario(scenario, 15);
    expect(callsign(crossing, "AVN318").x).toBeCloseTo(640);
    const runways = Object.fromEntries(crossing.runways.map((runway) => [runway.runwayId, runway]));
    expect(runways["rwy-09-27"]?.callsigns).toEqual(["AVN318"]);
    expect(runways["rwy-18-36"]?.callsigns).toEqual(["AVN318"]);
    expect(crossing.events.map((event) => event.id)).toContain("evt-318-cross");
  });

  it("filters events and clears the runway after departure", () => {
    expect(sampleScenario(scenario, 0).events).toHaveLength(4);
    expect(sampleScenario(scenario, 10).events).toHaveLength(6);
    const clear = sampleScenario(scenario, 40);
    expect(clear.runways.every((runway) => !runway.occupied)).toBe(true);
    expect(callsign(clear, "AVN318").visible).toBe(false);
    const arrival = sampleScenario(scenario, 50);
    expect(callsign(arrival, "AVN512").activity).toBe("landing");
    expect(callsign(arrival, "AVN512").x).toBeCloseTo(896.363636, 2);
  });

  it("rejects a payload that is not marked as simulated", () => {
    expect(() => parseScenario({ isSimulated: false })).toThrow(/simulated/i);
  });
});
