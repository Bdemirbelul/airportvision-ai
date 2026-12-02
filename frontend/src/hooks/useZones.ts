import { useCallback, useEffect, useState } from "react";
import { apiUrl } from "../lib/api.ts";
import { errorDetail } from "../lib/upload.ts";
import {
  applyZoneEdit,
  type CalibrationDraft,
  type CameraZone,
  type EditorState,
  type OccupancyReport,
  type ZoneAssociation,
  type ZoneTimelineEntry,
  type ZoneType,
} from "../lib/zones.ts";

const EMPTY: EditorState = { zones: [], draft: [], drawing: false, selectedId: null };

export function useZones(uploadId: string | null, jobId: string | null, jobStatus: string | null) {
  const [editor, setEditor] = useState<EditorState>(EMPTY);
  const [draftName, setDraftName] = useState("Runway");
  const [draftType, setDraftType] = useState<ZoneType>("RUNWAY");
  const [hysteresisHits, setHysteresisHits] = useState(3);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [associations, setAssociations] = useState<ZoneAssociation[]>([]);
  const [timeline, setTimeline] = useState<ZoneTimelineEntry[]>([]);
  const [occupancy, setOccupancy] = useState<OccupancyReport | null>(null);
  const [calibration, setCalibration] = useState<CalibrationDraft | null>(null);
  const [revision, setRevision] = useState(0);

  const reload = useCallback(async () => {
    if (!uploadId) {
      setEditor(EMPTY);
      setCalibration(null);
      setAssociations([]);
      setTimeline([]);
      setOccupancy(null);
      return;
    }
    const [zoneResponse, calibrationResponse] = await Promise.all([
      fetch(apiUrl(`/api/uploads/${uploadId}/zones`)),
      fetch(apiUrl(`/api/uploads/${uploadId}/calibration`)),
    ]);
    const zonePayload = await zoneResponse.json().catch(() => null);
    const calibrationPayload = await calibrationResponse.json().catch(() => null);
    if (!zoneResponse.ok) {
      setError(errorDetail(zonePayload, "Zone configuration could not be read"));
      return;
    }
    const body = zonePayload as { zones?: CameraZone[]; hysteresisHits?: number; source?: string };
    if (body.source !== "camera-zone") {
      setError("Zone configuration did not come from the camera-zone API.");
      return;
    }
    setEditor({ zones: body.zones ?? [], draft: [], drawing: false, selectedId: body.zones?.[0]?.id ?? null });
    setHysteresisHits(body.hysteresisHits ?? 3);
    if (calibrationResponse.ok) setCalibration(calibrationPayload as CalibrationDraft);
    setError(null);
  }, [uploadId]);

  useEffect(() => {
    void reload();
  }, [reload]);

  useEffect(() => {
    if (!jobId || jobStatus === "queued" || jobStatus === "failed" || jobStatus === "cancelled") {
      setAssociations([]);
      setTimeline([]);
      setOccupancy(null);
      return;
    }
    let stopped = false;
    async function pull() {
      const [associationResponse, timelineResponse] = await Promise.all([
        fetch(apiUrl(`/api/analysis/${jobId}/zones/associations`)),
        fetch(apiUrl(`/api/analysis/${jobId}/zones/occupancy/timeline`)),
      ]);
      if (stopped) return;
      if (associationResponse.ok) {
        const body = (await associationResponse.json()) as { associations?: ZoneAssociation[]; source?: string };
        setAssociations(body.source === "camera-zone" ? (body.associations ?? []) : []);
      }
      if (timelineResponse.ok) {
        const body = (await timelineResponse.json()) as { entries?: ZoneTimelineEntry[]; source?: string };
        setTimeline(body.source === "camera-zone" ? (body.entries ?? []) : []);
      }
    }
    void pull();
    return () => {
      stopped = true;
    };
  }, [jobId, jobStatus, revision]);

  const refreshOccupancy = useCallback(
    async (at: number) => {
      if (!jobId || jobStatus === "queued" || jobStatus === "failed" || jobStatus === "cancelled") {
        setOccupancy(null);
        return;
      }
      const response = await fetch(apiUrl(`/api/analysis/${jobId}/zones/occupancy?at=${encodeURIComponent(at.toFixed(3))}`));
      const payload = await response.json().catch(() => null);
      if (!response.ok) {
        setError(errorDetail(payload, "Occupancy could not be read"));
        return;
      }
      const report = payload as OccupancyReport;
      setOccupancy(report.source === "camera-zone" ? report : null);
    },
    [jobId, jobStatus],
  );

  function edit(action: Parameters<typeof applyZoneEdit>[1]) {
    const next = applyZoneEdit(editor, action);
    setEditor(next.state);
    setError(next.error);
    if (!next.error) setNotice(null);
  }

  async function save() {
    if (!uploadId) return;
    if (editor.draft.length > 0) {
      setError("Finish or cancel the open polygon before saving.");
      return;
    }
    const response = await fetch(apiUrl(`/api/uploads/${uploadId}/zones`), {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ hysteresisHits, staticMotionThreshold: 0.02, zones: editor.zones }),
    });
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      setError(errorDetail(payload, "Zones could not be saved"));
      return;
    }
    const body = payload as { zones?: CameraZone[]; hysteresisHits?: number };
    setEditor({ zones: body.zones ?? [], draft: [], drawing: false, selectedId: editor.selectedId });
    setHysteresisHits(body.hysteresisHits ?? hysteresisHits);
    setNotice("Zone configuration saved for this video.");
    setError(null);
    setRevision((value) => value + 1);
  }

  async function saveCalibration(points: CalibrationDraft["points"], cameraId: string) {
    if (!uploadId) return;
    const response = await fetch(apiUrl(`/api/uploads/${uploadId}/calibration`), {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        cameraId,
        points: points.map((point) => ({ id: point.id, image: point.image, schematic: point.schematic })),
      }),
    });
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      setError(errorDetail(payload, "Calibration points could not be saved"));
      return;
    }
    setCalibration(payload as CalibrationDraft);
    setNotice("Correspondence points saved. Schematic projection is still off.");
    setError(null);
  }

  return {
    editor,
    draftName,
    draftType,
    hysteresisHits,
    error,
    notice,
    associations,
    timeline,
    occupancy,
    calibration,
    setDraftName,
    setDraftType,
    setHysteresisHits,
    edit,
    save,
    reload,
    refreshOccupancy,
    saveCalibration,
  };
}
