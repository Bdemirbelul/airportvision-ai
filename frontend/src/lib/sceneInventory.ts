export interface ObservedTrack {
  trackId: string;
  className: string;
  confidence: number;
  timestampSec: number;
}

export interface InventoryRow {
  trackId: string;
  className: string;
  category: string;
  confidence: number;
  firstTimestampSec: number;
  latestTimestampSec: number;
  regionName: string;
  regionSource: "camera-zone" | "unassigned";
  detectionSource: "detector";
  physicalCountVerified: false;
}

export interface ZoneLink {
  trackId: string;
  zoneName: string | null;
  source: string;
  timestampSec: number;
}

export function categoryForClass(className: string): "aircraft" | "ground_vehicle" | "person" | "other" {
  const name = className.trim().toLowerCase();
  if (name === "airplane" || name === "aircraft" || name === "plane") return "aircraft";
  if (name === "car" || name === "truck" || name === "bus") return "ground_vehicle";
  if (name === "person") return "person";
  return "other";
}

export function sceneInventory(tracks: ObservedTrack[], links: ZoneLink[]): InventoryRow[] {
  const grouped = new Map<string, ObservedTrack[]>();
  for (const track of tracks) {
    const rows = grouped.get(track.trackId) ?? [];
    rows.push(track);
    grouped.set(track.trackId, rows);
  }
  const latestLink = new Map<string, ZoneLink>();
  for (const link of links) {
    if (link.source !== "camera-zone") continue;
    const current = latestLink.get(link.trackId);
    if (!current || link.timestampSec >= current.timestampSec) latestLink.set(link.trackId, link);
  }
  return [...grouped.entries()]
    .map(([trackId, rows]) => {
      const ordered = [...rows].sort((left, right) => left.timestampSec - right.timestampSec);
      const latest = ordered[ordered.length - 1];
      const link = latestLink.get(trackId);
      const assigned = Boolean(link?.zoneName);
      return {
        trackId,
        className: latest.className,
        category: categoryForClass(latest.className),
        confidence: Math.max(...ordered.map((item) => item.confidence)),
        firstTimestampSec: ordered[0].timestampSec,
        latestTimestampSec: latest.timestampSec,
        regionName: assigned ? link!.zoneName! : "region unknown",
        regionSource: assigned ? "camera-zone" as const : "unassigned" as const,
        detectionSource: "detector" as const,
        physicalCountVerified: false as const,
      };
    })
    .sort((left, right) => left.trackId.localeCompare(right.trackId, undefined, { numeric: true }));
}
