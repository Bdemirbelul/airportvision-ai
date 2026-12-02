export interface Clocks {
  scenarioTime: number;
  videoTime: number;
}

export function clocksAfterSeek(
  clocks: Clocks,
  target: number,
  which: "scenario" | "video",
  coupled: boolean,
): Clocks {
  const next = Math.max(0, target);
  if (which === "video") {
    return coupled
      ? { scenarioTime: next, videoTime: next }
      : { scenarioTime: clocks.scenarioTime, videoTime: next };
  }
  return coupled
    ? { scenarioTime: next, videoTime: next }
    : { scenarioTime: next, videoTime: clocks.videoTime };
}

export function switchAnalysis(currentId: string | null, nextId: string) {
  return { activeId: nextId, previousId: currentId, mergedTracks: false as const };
}
