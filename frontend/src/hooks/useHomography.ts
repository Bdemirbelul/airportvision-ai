import { useCallback, useEffect, useState } from "react";
import { apiUrl } from "../lib/api.ts";
import {
  type CorrespondencePoint,
  type HomographySession,
  type PlanePoint,
  type ProjectedObservation,
  type ProjectionStatusReport,
  type ReferenceMapRecord,
} from "../lib/homography.ts";
import { errorDetail } from "../lib/upload.ts";

export type Surface = "harborfield" | "calibrate" | "real-map" | "evaluate" | "dataset";

export interface MediaContext {
  uploadId: string | null;
  jobId: string | null;
  jobStatus: string | null;
  cameraWidth: number | null;
  cameraHeight: number | null;
}

export function useHomography(media: MediaContext, atSec: number, surface: Surface) {
  const [maps, setMaps] = useState<ReferenceMapRecord[]>([]);
  const [session, setSession] = useState<HomographySession | null>(null);
  const [draft, setDraft] = useState<CorrespondencePoint[]>([]);
  const [mapId, setMapId] = useState("synthetic-grid");
  const [placing, setPlacing] = useState<"image" | "map" | null>(null);
  const [pending, setPending] = useState<{ image: PlanePoint | null; map: PlanePoint | null }>({ image: null, map: null });
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [ransacPx, setRansacPx] = useState(3);
  const [validationPx, setValidationPx] = useState(5);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [projections, setProjections] = useState<ProjectedObservation[]>([]);
  const [projectionStatus, setProjectionStatus] = useState<ProjectionStatusReport | null>(null);
  const [trackId, setTrackId] = useState("");
  const [eligibilityReason, setEligibilityReason] = useState("");

  const applySession = useCallback((body: HomographySession) => {
    setSession(body);
    setDraft(body.points);
    if (body.referenceMapId) setMapId(body.referenceMapId);
  }, []);

  const reload = useCallback(async () => {
    if (!media.uploadId) {
      setSession(null);
      setDraft([]);
      return;
    }
    const response = await fetch(apiUrl(`/api/uploads/${media.uploadId}/homography`));
    const payload: unknown = await response.json().catch(() => null);
    if (!response.ok) throw new Error(errorDetail(payload, "Calibration could not be loaded"));
    applySession(payload as HomographySession);
  }, [applySession, media.uploadId]);

  useEffect(() => {
    let cancelled = false;
    fetch(apiUrl("/api/reference-maps"))
      .then(async (response) => {
        if (!response.ok) throw new Error("Reference maps could not be loaded");
        return (await response.json()) as { maps: ReferenceMapRecord[] };
      })
      .then((body) => {
        if (!cancelled) setMaps(body.maps);
      })
      .catch((reason: unknown) => {
        if (!cancelled) setError(reason instanceof Error ? reason.message : "Reference maps could not be loaded");
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    setPlacing(null);
    setPending({ image: null, map: null });
    setSelectedId(null);
    reload()
      .catch((reason: unknown) => {
        if (!cancelled) setError(reason instanceof Error ? reason.message : "Calibration could not be loaded");
      });
    return () => {
      cancelled = true;
    };
  }, [reload]);

  useEffect(() => {
    if (surface !== "real-map" || !media.jobId || media.jobStatus !== "completed") {
      setProjections([]);
      setProjectionStatus(null);
      return;
    }
    const jobId = media.jobId;
    const timer = window.setTimeout(() => {
      void (async () => {
        const [rows, status] = await Promise.all([
          fetch(apiUrl(`/api/analysis/${jobId}/projections?at=${encodeURIComponent(String(atSec))}`)),
          fetch(apiUrl(`/api/analysis/${jobId}/projections/status`)),
        ]);
        if (rows.ok) {
          const body = (await rows.json()) as { observations: ProjectedObservation[] };
          setProjections(body.observations.filter((item) => item.source === "homography"));
        }
        if (status.ok) setProjectionStatus((await status.json()) as ProjectionStatusReport);
      })();
    }, 200);
    return () => window.clearTimeout(timer);
  }, [surface, media.jobId, media.jobStatus, atSec, session?.revision, session?.state]);

  function placeImage(point: PlanePoint) {
    if (selectedId && placing === "image") {
      setDraft((points) => points.map((item) => (item.id === selectedId ? { ...item, image: point } : item)));
      setPlacing(null);
      return;
    }
    if (pending.map) {
      const id = newId(draft);
      setDraft((points) => [...points, { id, image: point, map: pending.map as PlanePoint, role: "fit" }]);
      setSelectedId(id);
      setPending({ image: null, map: null });
      return;
    }
    setPending((current) => ({ ...current, image: point }));
  }

  function placeMap(point: PlanePoint) {
    if (selectedId && placing === "map") {
      setDraft((points) => points.map((item) => (item.id === selectedId ? { ...item, map: point } : item)));
      setPlacing(null);
      return;
    }
    if (pending.image) {
      const id = newId(draft);
      setDraft((points) => [...points, { id, image: pending.image as PlanePoint, map: point, role: "fit" }]);
      setSelectedId(id);
      setPending({ image: null, map: null });
      return;
    }
    setPending((current) => ({ ...current, map: point }));
  }

  async function save() {
    if (!media.uploadId || !media.cameraWidth || !media.cameraHeight) {
      setError("The video frame size is not known yet, so camera geometry cannot be stored.");
      return null;
    }
    setBusy(true);
    setError(null);
    try {
      const response = await fetch(apiUrl(`/api/uploads/${media.uploadId}/homography`), {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          referenceMapId: mapId,
          cameraWidth: media.cameraWidth,
          cameraHeight: media.cameraHeight,
          ransacReprojThresholdPx: ransacPx,
          maxValidationErrorPx: validationPx,
          points: draft,
        }),
      });
      const payload: unknown = await response.json().catch(() => null);
      if (!response.ok) throw new Error(errorDetail(payload, "Calibration could not be saved"));
      const body = payload as HomographySession;
      applySession(body);
      setNotice(body.stateReason);
      return body;
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Calibration could not be saved");
      return null;
    } finally {
      setBusy(false);
    }
  }

  async function estimate() {
    const saved = await save();
    if (!saved || !media.uploadId) return;
    setBusy(true);
    try {
      const response = await fetch(apiUrl(`/api/uploads/${media.uploadId}/homography/estimate`), { method: "POST" });
      const payload: unknown = await response.json().catch(() => null);
      if (!response.ok) throw new Error(errorDetail(payload, "Homography could not be estimated"));
      const body = payload as HomographySession;
      applySession(body);
      setNotice(body.stateReason);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Homography could not be estimated");
    } finally {
      setBusy(false);
    }
  }

  async function verify() {
    if (!media.uploadId) return;
    setBusy(true);
    setError(null);
    try {
      const response = await fetch(apiUrl(`/api/uploads/${media.uploadId}/homography/verify`), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ acknowledgeDiagnostics: true }),
      });
      const payload: unknown = await response.json().catch(() => null);
      if (!response.ok) throw new Error(errorDetail(payload, "Calibration was not verified"));
      const body = payload as HomographySession;
      applySession(body);
      setNotice(body.stateReason);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Calibration was not verified");
    } finally {
      setBusy(false);
    }
  }

  async function reject() {
    if (!media.uploadId) return;
    setBusy(true);
    setError(null);
    try {
      const response = await fetch(apiUrl(`/api/uploads/${media.uploadId}/homography/invalidate`), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reason: "Rejected by the operator after reviewing the diagnostics." }),
      });
      const payload: unknown = await response.json().catch(() => null);
      if (!response.ok) throw new Error(errorDetail(payload, "Calibration could not be rejected"));
      applySession(payload as HomographySession);
      setNotice("Calibration rejected. Projection is off.");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Calibration could not be rejected");
    } finally {
      setBusy(false);
    }
  }

  async function approveGroundContact() {
    if (!media.uploadId) return;
    setBusy(true);
    setError(null);
    try {
      const response = await fetch(apiUrl(`/api/uploads/${media.uploadId}/homography/eligibility`), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ trackId, reason: eligibilityReason }),
      });
      const payload: unknown = await response.json().catch(() => null);
      if (!response.ok) throw new Error(errorDetail(payload, "Ground-contact approval was not stored"));
      applySession(payload as HomographySession);
      setNotice("Manual ground-contact approval stored. This is not an automatic landing classification.");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Ground-contact approval was not stored");
    } finally {
      setBusy(false);
    }
  }

  async function uploadMap(file: File) {
    setBusy(true);
    setError(null);
    try {
      const body = new FormData();
      body.append("file", file);
      body.append("name", file.name.replace(/\.[^.]+$/, "") || "Reference map");
      const response = await fetch(apiUrl("/api/reference-maps"), { method: "POST", body });
      const payload: unknown = await response.json().catch(() => null);
      if (!response.ok) throw new Error(errorDetail(payload, "Reference map was rejected"));
      const created = payload as ReferenceMapRecord;
      setMaps((current) => [...current, created]);
      setMapId(created.id);
      setNotice(created.disclaimer);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Reference map was rejected");
    } finally {
      setBusy(false);
    }
  }

  const selectedMap = maps.find((item) => item.id === mapId) ?? null;

  return {
    maps,
    mapId,
    setMapId,
    selectedMap,
    session,
    draft,
    placing,
    setPlacing,
    pending,
    selectedId,
    setSelectedId,
    ransacPx,
    setRansacPx,
    validationPx,
    setValidationPx,
    error,
    notice,
    busy,
    projections,
    projectionStatus,
    trackId,
    setTrackId,
    eligibilityReason,
    setEligibilityReason,
    placeImage,
    placeMap,
    setRole: (id: string, role: "fit" | "validation") =>
      setDraft((points) => points.map((item) => (item.id === id ? { ...item, role } : item))),
    deletePoint: (id: string) => {
      setDraft((points) => points.filter((item) => item.id !== id));
      setSelectedId((current) => (current === id ? null : current));
    },
    save,
    reload: () => void reload().catch((reason: unknown) => setError(reason instanceof Error ? reason.message : "Reload failed")),
    estimate: () => void estimate(),
    verify: () => void verify(),
    reject: () => void reject(),
    approveGroundContact: () => void approveGroundContact(),
    uploadMap,
  };
}

function newId(points: CorrespondencePoint[]): string {
  let id = `p${points.length + 1}`;
  const used = new Set(points.map((point) => point.id));
  while (used.has(id)) id = `${id}x`;
  return id;
}
