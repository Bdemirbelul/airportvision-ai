import { useEffect, useState, type PointerEvent, type RefObject } from "react";
import type { useZones } from "../hooks/useZones.ts";
import { letterbox } from "../lib/detectionOverlay.ts";
import {
  ZONE_COLORS,
  displayToNormalized,
  mapNormalized,
  polygonAttribute,
  type CalibrationDraft,
  type ZoneType,
} from "../lib/zones.ts";

type Spatial = ReturnType<typeof useZones>;

interface ZoneLayerProps {
  videoRef: RefObject<HTMLVideoElement | null>;
  spatial: Spatial;
  active: boolean;
}

const ZONE_TYPES: ZoneType[] = ["RUNWAY", "TAXIWAY", "APRON", "STAND", "OTHER"];

export function ZoneLayer({ videoRef, spatial, active }: ZoneLayerProps) {
  const [layout, setLayout] = useState({ width: 0, height: 0, videoWidth: 0, videoHeight: 0 });
  const { editor, edit } = spatial;

  useEffect(() => {
    const video = videoRef.current;
    if (!video || !active) return;
    const update = () => {
      setLayout({
        width: video.clientWidth,
        height: video.clientHeight,
        videoWidth: video.videoWidth,
        videoHeight: video.videoHeight,
      });
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(video);
    video.addEventListener("loadedmetadata", update);
    return () => {
      observer.disconnect();
      video.removeEventListener("loadedmetadata", update);
    };
  }, [videoRef, active, editor.zones, editor.draft]);

  if (!active) return null;
  const box = letterbox(layout.width, layout.height, layout.videoWidth, layout.videoHeight);

  function addAt(event: PointerEvent<SVGSVGElement>) {
    if (!editor.drawing) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const point = displayToNormalized(event.clientX - rect.left, event.clientY - rect.top, box);
    if (!point) return;
    edit({ type: "add", point });
  }

  return (
    <svg
      className={`absolute inset-0 h-full w-full ${editor.drawing ? "pointer-events-auto" : "pointer-events-none"}`}
      data-testid="zone-overlay"
      onPointerDown={addAt}
    >
      {editor.zones.filter((zone) => zone.visible).map((zone) => (
        <polygon
          key={zone.id}
          data-testid="zone-polygon"
          points={polygonAttribute(zone.vertices, box)}
          fill={ZONE_COLORS[zone.zoneType]}
          fillOpacity={zone.id === editor.selectedId ? 0.28 : 0.14}
          stroke={ZONE_COLORS[zone.zoneType]}
          strokeWidth={zone.id === editor.selectedId ? 3 : 2}
        />
      ))}
      {editor.draft.length > 0 ? (
        <polyline
          data-testid="zone-draft"
          points={polygonAttribute(editor.draft, box)}
          fill="none"
          stroke="#e8eef8"
          strokeDasharray="5 4"
          strokeWidth="2"
        />
      ) : null}
      {editor.zones
        .filter((zone) => zone.id === editor.selectedId)
        .flatMap((zone) =>
          zone.vertices.map((vertex, index) => {
            const mapped = mapNormalized(vertex, box);
            if (!mapped) return null;
            const cx = mapped.x;
            const cy = mapped.y;
            return (
              <circle
                key={`${zone.id}-${index}`}
                data-testid="zone-vertex"
                cx={cx}
                cy={cy}
                r="6"
                fill="#e8eef8"
                className="pointer-events-auto"
                onPointerDown={(event) => {
                  event.stopPropagation();
                  event.currentTarget.setPointerCapture(event.pointerId);
                }}
                onPointerMove={(event) => {
                  if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
                  const rect = (event.currentTarget.ownerSVGElement ?? event.currentTarget).getBoundingClientRect();
                  const next = displayToNormalized(event.clientX - rect.left, event.clientY - rect.top, box);
                  if (!next) return;
                  edit({ type: "move", zoneId: zone.id, index, point: next });
                }}
              />
            );
          }),
        )}
    </svg>
  );
}

export function ZonePanel({ videoRef, spatial, active }: ZoneLayerProps) {
  const { editor, edit } = spatial;
  const selected = editor.zones.find((zone) => zone.id === editor.selectedId) ?? null;

  useEffect(() => {
    const video = videoRef.current;
    if (!video || !active) return;
    let timer = 0;
    const pull = () => {
      window.clearTimeout(timer);
      timer = window.setTimeout(() => void spatial.refreshOccupancy(video.currentTime || 0), 200);
    };
    pull();
    video.addEventListener("timeupdate", pull);
    video.addEventListener("seeked", pull);
    return () => {
      window.clearTimeout(timer);
      video.removeEventListener("timeupdate", pull);
      video.removeEventListener("seeked", pull);
    };
  }, [videoRef, active, spatial.refreshOccupancy, spatial.editor.zones.length]);

  if (!active) return null;
  return (
    <div className="space-y-3 px-4 pb-4 text-xs" data-testid="zone-panel">
      <p className="text-muted">
        Camera-space polygons on this video. They are not projected onto the Harborfield schematic.
      </p>
      <div className="flex flex-wrap gap-2">
        <button type="button" data-testid="zone-draw" className="rounded-lg border border-line px-2 py-1" onClick={() => edit({ type: "begin" })}>
          Draw polygon
        </button>
        <button
          type="button"
          data-testid="zone-finish"
          className="rounded-lg border border-line px-2 py-1"
          onClick={() => edit({ type: "finish", id: crypto.randomUUID(), name: spatial.draftName, zoneType: spatial.draftType })}
        >
          Close polygon
        </button>
        <button type="button" className="rounded-lg border border-line px-2 py-1" onClick={() => edit({ type: "cancel" })}>
          Cancel points
        </button>
        <button type="button" data-testid="zone-save" className="rounded-lg border border-violet px-2 py-1 text-violet" onClick={() => void spatial.save()}>
          Save zones
        </button>
        <button type="button" data-testid="zone-reload" className="rounded-lg border border-line px-2 py-1" onClick={() => void spatial.reload()}>
          Reload saved
        </button>
      </div>
      <div className="flex flex-wrap gap-2">
        <label className="flex items-center gap-1">
          New name
          <input
            data-testid="zone-draft-name"
            value={spatial.draftName}
            onChange={(event) => spatial.setDraftName(event.target.value)}
            className="rounded border border-line bg-bg px-2 py-1 text-ink"
          />
        </label>
        <label className="flex items-center gap-1">
          Type
          <select
            data-testid="zone-draft-type"
            value={spatial.draftType}
            onChange={(event) => spatial.setDraftType(event.target.value as ZoneType)}
            className="rounded border border-line bg-bg px-2 py-1"
          >
            {ZONE_TYPES.map((zoneType) => (
              <option key={zoneType}>{zoneType}</option>
            ))}
          </select>
        </label>
        <label className="flex items-center gap-1">
          Hysteresis
          <input
            data-testid="zone-hysteresis"
            type="number"
            min={1}
            max={30}
            value={spatial.hysteresisHits}
            onChange={(event) => spatial.setHysteresisHits(Number(event.target.value) || 1)}
            className="w-16 rounded border border-line bg-bg px-2 py-1"
          />
        </label>
      </div>
      <p className="text-muted">{editor.draft.length} draft point{editor.draft.length === 1 ? "" : "s"}. A zone change waits for the hysteresis count.</p>
      <ul className="space-y-1">
        {editor.zones.map((zone) => (
          <li key={zone.id} className="flex flex-wrap items-center gap-2">
            <button type="button" className="text-left text-ink" onClick={() => edit({ type: "select", id: zone.id })}>
              <span className="mr-1 inline-block h-2 w-2 rounded-full" style={{ backgroundColor: ZONE_COLORS[zone.zoneType] }} />
              {zone.name}
            </button>
            <span className="text-muted">{zone.zoneType}</span>
            <label className="flex items-center gap-1 text-muted">
              <input type="checkbox" checked={zone.visible} onChange={() => edit({ type: "visible", id: zone.id })} />
              visible
            </label>
            <button type="button" className="text-alert" onClick={() => edit({ type: "delete", id: zone.id })}>
              Delete
            </button>
          </li>
        ))}
      </ul>
      {selected ? (
        <div className="rounded-lg border border-line p-2" data-testid="zone-selected">
          <p className="mb-1 text-muted">Selected zone</p>
          <input
            data-testid="zone-rename"
            value={selected.name}
            onChange={(event) => edit({ type: "rename", id: selected.id, name: event.target.value })}
            className="mb-2 w-full rounded border border-line bg-bg px-2 py-1 text-ink"
          />
          <select
            value={selected.zoneType}
            onChange={(event) => edit({ type: "type", id: selected.id, zoneType: event.target.value as ZoneType })}
            className="rounded border border-line bg-bg px-2 py-1"
          >
            {ZONE_TYPES.map((zoneType) => (
              <option key={zoneType}>{zoneType}</option>
            ))}
          </select>
        </div>
      ) : null}
      <OccupancyList spatial={spatial} />
      <CalibrationForm spatial={spatial} />
      {spatial.notice ? <p data-testid="zone-notice">{spatial.notice}</p> : null}
      {spatial.error ? (
        <p className="text-alert" role="alert" data-testid="zone-error">
          {spatial.error}
        </p>
      ) : null}
    </div>
  );
}

function OccupancyList({ spatial }: { spatial: Spatial }) {
  const report = spatial.occupancy;
  return (
    <div data-testid="zone-occupancy">
      <p className="font-semibold text-ink">Zone occupancy</p>
      {!report ? <p className="text-muted">Occupancy appears after an analysis job and a saved zone.</p> : null}
      {report && !report.covered ? (
        <p>Unknown. This video time was not inferred, so no zone is marked clear.</p>
      ) : null}
      {report?.zones.map((zone) => (
        <p key={zone.zoneId} data-testid="zone-occupancy-row">
          {zone.zoneName} {zone.zoneType} · {zone.status}
          {zone.occupyingTrackIds.length ? ` · tracks ${zone.occupyingTrackIds.join(", ")}` : ""}
          {zone.uncertainTrackIds.length ? ` · uncertain ${zone.uncertainTrackIds.join(", ")}` : ""}
          {zone.firstEntrySec != null ? ` · entered ${zone.firstEntrySec.toFixed(1)}s` : ""}
        </p>
      ))}
      {spatial.timeline.length > 0 ? (
        <ul className="mt-1 space-y-1 text-muted">
          {spatial.timeline.map((entry) => (
            <li key={`${entry.trackId}-${entry.zoneId}-${entry.startSec}`}>
              T{entry.trackId} {entry.zoneName} {entry.startSec.toFixed(1)}s–{entry.endSec.toFixed(1)}s
              {entry.countsAsAircraft ? "" : " · not counted as an aircraft"}
            </li>
          ))}
        </ul>
      ) : null}
      {report ? <p className="mt-1 text-muted">{report.limitation}</p> : null}
    </div>
  );
}

function CalibrationForm({ spatial }: { spatial: Spatial }) {
  const [points, setPoints] = useState<CalibrationDraft["points"]>(spatial.calibration?.points ?? []);
  useEffect(() => {
    setPoints(spatial.calibration?.points ?? []);
  }, [spatial.calibration]);
  return (
    <div data-testid="calibration-draft">
      <p className="font-semibold text-ink">Homography draft</p>
      <p className="text-muted">
        Image and schematic points in this draft are stored for the video only. They do not estimate a matrix. Use Calibrate to build a verified homography.
      </p>
      {points.map((point, index) => (
        <div key={point.id} className="mt-1 flex flex-wrap gap-1">
          <NumberField label="img x" value={point.image.x} onChange={(value) => update(index, "image", "x", value)} />
          <NumberField label="img y" value={point.image.y} onChange={(value) => update(index, "image", "y", value)} />
          <NumberField label="map x" value={point.schematic.x} onChange={(value) => update(index, "schematic", "x", value)} />
          <NumberField label="map y" value={point.schematic.y} onChange={(value) => update(index, "schematic", "y", value)} />
          <button type="button" className="text-alert" onClick={() => setPoints(points.filter((item) => item.id !== point.id))}>
            Remove
          </button>
        </div>
      ))}
      <div className="mt-2 flex gap-2">
        <button
          type="button"
          className="rounded-lg border border-line px-2 py-1"
          onClick={() =>
            setPoints([
              ...points,
              { id: crypto.randomUUID(), image: { x: 0.5, y: 0.5 }, schematic: { x: 0.5, y: 0.5 } },
            ])
          }
        >
          Add correspondence
        </button>
        <button
          type="button"
          data-testid="calibration-save"
          className="rounded-lg border border-line px-2 py-1"
          onClick={() => void spatial.saveCalibration(points, spatial.calibration?.cameraId ?? "")}
        >
          Save points
        </button>
      </div>
      {spatial.calibration ? <p className="mt-1 text-muted">{spatial.calibration.statusReason}</p> : null}
    </div>
  );

  function update(index: number, space: "image" | "schematic", axis: "x" | "y", value: number) {
    setPoints(points.map((point, pointIndex) => (pointIndex === index ? { ...point, [space]: { ...point[space], [axis]: value } } : point)));
  }
}

function NumberField({ label, value, onChange }: { label: string; value: number; onChange: (value: number) => void }) {
  return (
    <label className="flex items-center gap-1 text-muted">
      {label}
      <input
        type="number"
        min={0}
        max={1}
        step={0.01}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        className="w-16 rounded border border-line bg-bg px-1 py-0.5 text-ink"
      />
    </label>
  );
}
