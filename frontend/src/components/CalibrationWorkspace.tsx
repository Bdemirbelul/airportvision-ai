import { useEffect, useRef, useState, type PointerEvent, type RefObject } from "react";
import type { useHomography } from "../hooks/useHomography.ts";
import { apiUrl } from "../lib/api.ts";
import {
  calibrationTestPoints,
  pairNumber,
  realMapMarkers,
  referenceLayout,
} from "../lib/homography.ts";
import { displayToNormalized, mapNormalized } from "../lib/zones.ts";

type Calibration = ReturnType<typeof useHomography>;

export function CalibrationLayer({
  videoRef,
  calibration,
}: {
  videoRef: RefObject<HTMLVideoElement | null>;
  calibration: Calibration | null;
}) {
  const [size, setSize] = useState({ width: 0, height: 0, videoWidth: 0, videoHeight: 0 });
  useEffect(() => {
    const video = videoRef.current;
    if (!video || !calibration) return;
    const update = () => {
      setSize({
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
  }, [videoRef]);
  if (!calibration) return null;
  const box = referenceLayout(size.width, size.height, size.videoWidth, size.videoHeight);
  const placing = calibration.placing === "image";

  function addAt(event: PointerEvent<SVGSVGElement>) {
    if (!placing) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const point = displayToNormalized(event.clientX - rect.left, event.clientY - rect.top, box);
    if (point) calibration?.placeImage(point);
  }

  return (
    <svg
      className={`absolute inset-0 h-full w-full ${placing ? "pointer-events-auto" : "pointer-events-none"}`}
      data-testid="calibration-camera"
      onPointerDown={addAt}
    >
      {calibration.pending.image ? <Marker point={calibration.pending.image} box={box} label="?" /> : null}
      {calibration.draft.map((item) => (
        <Marker
          key={item.id}
          point={item.image}
          box={box}
          label={String(pairNumber(calibration.draft, item.id))}
          selected={item.id === calibration.selectedId}
          onSelect={() => calibration.setSelectedId(item.id)}
        />
      ))}
    </svg>
  );
}

export function CalibrationWorkspace({
  calibration,
  realMap,
}: {
  calibration: Calibration;
  realMap: boolean;
}) {
  const map = calibration.selectedMap;
  const stageRef = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const box = map ? referenceLayout(size.width, size.height, map.width, map.height) : null;
  useEffect(() => {
    const node = stageRef.current;
    if (!node) return;
    const update = () => setSize({ width: node.clientWidth, height: node.clientHeight });
    update();
    const observer = new ResizeObserver(update);
    observer.observe(node);
    return () => observer.disconnect();
  }, [map?.id]);
  const markers = realMap ? realMapMarkers(calibration.projections) : [];
  const tests = realMap ? [] : calibrationTestPoints(calibration.session?.diagnostics?.residuals ?? []);
  const placing = calibration.placing === "map";

  function addAt(event: PointerEvent<SVGSVGElement>) {
    if (!placing || !box) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const point = displayToNormalized(event.clientX - rect.left, event.clientY - rect.top, box);
    if (point) calibration.placeMap(point);
  }

  return (
    <section className="panel overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-4 py-3">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-[0.18em] text-muted">
            {realMap ? "Real map" : "Calibration"}
          </p>
          <h2 className="text-base font-semibold">{realMap ? "Reference image" : "Camera to reference map"}</h2>
        </div>
        <span data-testid="homography-status" className="text-xs font-semibold text-cyan">
          {calibration.session?.state ?? "unconfigured"}
        </span>
      </div>
      <div className="space-y-3 p-4 text-xs text-muted">
        <p>{map?.disclaimer ?? "Select a reference map. Harborfield aircraft are not drawn here."}</p>
        <div className="flex flex-wrap gap-2">
          <label className="flex items-center gap-2">
            Map
            <select
              data-testid="reference-map"
              value={calibration.mapId}
              onChange={(event) => calibration.setMapId(event.target.value)}
              className="rounded border border-line bg-bg px-2 py-1 text-ink"
            >
              {calibration.maps.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name} ({item.kind})
                </option>
              ))}
            </select>
          </label>
          <label className="cursor-pointer rounded-lg border border-line px-2 py-1 text-ink">
            Upload map
            <input
              data-testid="map-upload"
              className="sr-only"
              type="file"
              accept="image/png,image/jpeg,.svg"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) void calibration.uploadMap(file);
                event.target.value = "";
              }}
            />
          </label>
        </div>
        <div
          ref={stageRef}
          className="relative aspect-video overflow-hidden rounded-xl border border-line bg-black"
          data-testid="reference-stage"
        >
          {map ? (
            <img
              alt={map.name}
              src={apiUrl(`/api/reference-maps/${map.id}/image`)}
              className="h-full w-full object-contain"
            />
          ) : (
            <div className="grid h-full place-items-center">No reference map</div>
          )}
          <svg
            className={`absolute inset-0 h-full w-full ${placing ? "pointer-events-auto" : "pointer-events-none"}`}
            data-testid="calibration-map"
            onPointerDown={addAt}
          >
            {box && calibration.pending.map ? <Marker point={calibration.pending.map} box={box} label="?" /> : null}
            {box && !realMap
              ? calibration.draft.map((item) => (
                  <Marker
                    key={item.id}
                    point={item.map}
                    box={box}
                    label={String(pairNumber(calibration.draft, item.id))}
                    selected={item.id === calibration.selectedId}
                    onSelect={() => calibration.setSelectedId(item.id)}
                  />
                ))
              : null}
            {box
              ? tests.map((item) => <Marker key={`test-${item.id}`} point={item.point} box={box} label="T" />)
              : null}
            {box
              ? markers.map((item) =>
                  item.mapPoint ? (
                    <Marker key={item.trackId} point={item.mapPoint} box={box} label={item.trackId} />
                  ) : null,
                )
              : null}
          </svg>
        </div>
        {realMap ? (
          <p data-testid="projection-status" className="text-ink">
            {calibration.projectionStatus?.reason ??
              "Projection is unavailable until a verified calibration and a manual ground-contact approval exist."}
          </p>
        ) : (
          <p>
            {calibration.pending.image ? "Image point waiting for a map click. " : ""}
            {calibration.pending.map ? "Map point waiting for an image click. " : ""}
            Numbers match across the two panels. Resizing does not change the stored coordinates.
          </p>
        )}
        <ul className="space-y-1">
          {calibration.draft.map((item) => (
            <li key={item.id} className="flex flex-wrap items-center gap-2" data-testid="correspondence-row">
              <button type="button" className="text-ink" onClick={() => calibration.setSelectedId(item.id)}>
                {pairNumber(calibration.draft, item.id)}. {item.role}
              </button>
              <select
                value={item.role}
                onChange={(event) => calibration.setRole(item.id, event.target.value as "fit" | "validation")}
                className="rounded border border-line bg-bg px-1 py-0.5 text-ink"
              >
                <option value="fit">fit</option>
                <option value="validation">validation</option>
              </select>
              <button type="button" className="text-alert" onClick={() => calibration.deletePoint(item.id)}>
                Delete
              </button>
            </li>
          ))}
        </ul>
        <div className="flex flex-wrap gap-2">
          <button type="button" className="rounded-lg border border-line px-2 py-1" onClick={() => calibration.setPlacing("image")}>
            Place on video
          </button>
          <button type="button" className="rounded-lg border border-line px-2 py-1" onClick={() => calibration.setPlacing("map")}>
            Place on map
          </button>
          <button type="button" data-testid="homography-save" className="rounded-lg border border-line px-2 py-1" onClick={() => void calibration.save()} disabled={calibration.busy}>
            Save
          </button>
          <button type="button" data-testid="homography-reload" className="rounded-lg border border-line px-2 py-1" onClick={calibration.reload}>
            Reload
          </button>
          <button type="button" data-testid="homography-estimate" className="rounded-lg border border-cyan px-2 py-1 text-cyan" onClick={calibration.estimate} disabled={calibration.busy}>
            Estimate
          </button>
          <button type="button" data-testid="homography-verify" className="rounded-lg border border-ok px-2 py-1 text-ok" onClick={calibration.verify} disabled={calibration.busy}>
            Verify
          </button>
          <button type="button" data-testid="homography-reject" className="rounded-lg border border-alert px-2 py-1 text-alert" onClick={calibration.reject} disabled={calibration.busy}>
            Reject
          </button>
        </div>
        <label className="flex items-center gap-2">
          RANSAC px
          <input
            data-testid="homography-ransac"
            type="number"
            min={0.1}
            max={50}
            step={0.5}
            value={calibration.ransacPx}
            onChange={(event) => calibration.setRansacPx(Number(event.target.value))}
            className="w-16 rounded border border-line bg-bg px-1 py-0.5 text-ink"
          />
        </label>
        <label className="flex items-center gap-2">
          Validation px
          <input
            type="number"
            min={0.1}
            max={50}
            step={0.5}
            value={calibration.validationPx}
            onChange={(event) => calibration.setValidationPx(Number(event.target.value))}
            className="w-16 rounded border border-line bg-bg px-1 py-0.5 text-ink"
          />
        </label>
        <div data-testid="homography-diagnostics">
          <p className="text-ink">{calibration.session?.stateReason}</p>
          {calibration.session?.diagnostics ? (
            <p>
              Inliers {calibration.session.diagnostics.inlierCount} ({formatRatio(calibration.session.diagnostics.inlierRatio)}). RMS{" "}
              {formatPx(calibration.session.diagnostics.rmsReprojectionPx)}. Validation max{" "}
              {formatPx(calibration.session.diagnostics.validationMaxPx)}. Condition{" "}
              {formatPx(calibration.session.diagnostics.conditionNumber)}.
              {calibration.session.diagnostics.blocksVerification.length
                ? ` Blocked: ${calibration.session.diagnostics.blocksVerification.join(" ")}`
                : " Diagnostics do not by themselves verify the calibration."}
            </p>
          ) : null}
          <p>{calibration.session?.disclaimer}</p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <input
            data-testid="eligibility-track"
            value={calibration.trackId}
            onChange={(event) => calibration.setTrackId(event.target.value)}
            placeholder="Track id"
            className="w-24 rounded border border-line bg-bg px-2 py-1 text-ink"
          />
          <input
            data-testid="eligibility-reason"
            value={calibration.eligibilityReason}
            onChange={(event) => calibration.setEligibilityReason(event.target.value)}
            placeholder="Why this track is on the ground"
            className="min-w-48 flex-1 rounded border border-line bg-bg px-2 py-1 text-ink"
          />
          <button type="button" data-testid="eligibility-save" className="rounded-lg border border-line px-2 py-1" onClick={calibration.approveGroundContact}>
            Approve ground contact
          </button>
        </div>
        <p>Manual approval covers that track only. Airborne and unknown observations stay unprojected.</p>
        {calibration.notice ? <p data-testid="homography-notice">{calibration.notice}</p> : null}
        {calibration.error ? (
          <p className="text-alert" role="alert" data-testid="homography-error">
            {calibration.error}
          </p>
        ) : null}
      </div>
    </section>
  );
}

function Marker({
  point,
  box,
  label,
  selected = false,
  onSelect,
}: {
  point: { x: number; y: number };
  box: ReturnType<typeof referenceLayout>;
  label: string;
  selected?: boolean;
  onSelect?: () => void;
}) {
  const mapped = mapNormalized(point, box);
  if (!mapped) return null;
  return (
    <g data-testid="correspondence-marker" onPointerDown={onSelect} className={onSelect ? "pointer-events-auto" : undefined}>
      <circle cx={mapped.x} cy={mapped.y} r={selected ? 8 : 6} fill={selected ? "#f5b942" : "#7fd1c7"} />
      <text x={mapped.x + 8} y={mapped.y - 8} fill="#e8eef8" fontSize="12">
        {label}
      </text>
    </g>
  );
}

function formatPx(value: number | null): string {
  return value == null || !Number.isFinite(value) ? "n/a" : value.toFixed(2);
}

function formatRatio(value: number | null): string {
  return value == null ? "n/a" : `${Math.round(value * 100)}%`;
}
