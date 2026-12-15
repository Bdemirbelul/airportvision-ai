import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { apiUrl } from "../lib/api.ts";
import { classCompleteness, cycleClass, nextSequenceIndex, reviewExportBlocker, type ClassBox, type ClassFrame } from "../lib/classReview.ts";
import { OFFICIAL_DETECTION_CLASSES, RARE_REVIEW_CLASSES, reviewShortcut } from "../lib/unifiedReview.ts";
import { clientToImage, pixelsToYolo, yoloToPixels } from "../lib/detectionBoxes.ts";

const PRACTICE: ClassFrame = {
  id: "practice",
  sequenceId: "practice",
  imageUrl: "",
  width: 640,
  height: 360,
  status: "unreviewed",
  annotatorId: "",
  boxes: [],
  history: [],
  practice: true,
};

export function ResearchAnnotationEditor() {
  const [frames, setFrames] = useState<ClassFrame[]>([PRACTICE]);
  const [index, setIndex] = useState(0);
  const [className, setClassName] = useState<string>(RARE_REVIEW_CLASSES[0]);
  const [annotator, setAnnotator] = useState("");
  const [selected, setSelected] = useState<string | null>(null);
  const [notice, setNotice] = useState("Practice canvas. It is not an airport photograph.");
  const [rareOnly, setRareOnly] = useState(false);
  const stageRef = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; y: number } | null>(null);
  const frame = frames[index] ?? PRACTICE;
  const visible = rareOnly
    ? frames.filter((item) => item.boxes.some((box) => (RARE_REVIEW_CLASSES as readonly string[]).includes(box.className)))
    : frames;
  const active = visible[index] ?? frame;

  useEffect(() => {
    void fetch(apiUrl("/api/research/multiclass-review?limit=24"))
      .then((response) => (response.ok ? response.json() : null))
      .then((body: { items?: { id: string; sequenceId: string; width: number; height: number }[] } | null) => {
        if (!body?.items?.length) return;
        setFrames([
          PRACTICE,
          ...body.items.map((item) => ({
            id: item.id,
            sequenceId: item.sequenceId,
            imageUrl: apiUrl(`/api/research/multiclass-review/image?id=${encodeURIComponent(item.id)}`),
            width: item.width,
            height: item.height,
            status: "unreviewed" as const,
            annotatorId: "",
            boxes: [],
            history: [`Opened quarantine image ${item.id.slice(0, 12)}. No class was assigned.`],
            practice: false,
          })),
        ]);
        setNotice("Quarantine images are loaded. Detector boxes stay provisional until you press Accept box.");
        return body.items ?? [];
      })
      .catch(() => [])
      .then((quarantine) =>
        fetch(apiUrl("/api/research/proposals"))
          .then((response) => (response.ok ? response.json() : null))
          .then((payload: { items?: { id: string; source: string; width: number; height: number; proposals?: ClassBox[] }[] } | null) => {
            const proposed = (payload?.items ?? [])
              .filter((item) => item.proposals?.length)
              .map((item) => ({
                id: item.id,
                sequenceId: item.source,
                imageUrl: apiUrl(`/api/research/proposals/image?id=${encodeURIComponent(item.id)}`),
                width: item.width,
                height: item.height,
                status: "unreviewed" as const,
                annotatorId: "",
                boxes: (item.proposals ?? []).map((box, boxIndex) => ({
                  ...box,
                  id: `${item.id}-${boxIndex}`,
                  origin: "detector" as const,
                  verified: false,
                })),
                history: ["Loaded provisional detector boxes. They are not verified labels."],
                practice: false,
              }));
            const proposalById = new Map(proposed.map((item) => [item.id, item]));
            const quarantineFrames = (quarantine ?? []).map((item) => {
              const match = proposalById.get(item.id);
              return {
                id: item.id,
                sequenceId: item.sequenceId,
                imageUrl: apiUrl(`/api/research/multiclass-review/image?id=${encodeURIComponent(item.id)}`),
                width: item.width,
                height: item.height,
                status: "unreviewed" as const,
                annotatorId: "",
                boxes: match?.boxes ?? [],
                history: [match ? "Loaded provisional detector boxes. They are not verified labels." : `Opened quarantine image ${item.id.slice(0, 12)}. No class was assigned.`],
                practice: false,
              };
            });
            const seen = new Set(quarantineFrames.map((item) => item.id));
            setFrames([PRACTICE, ...quarantineFrames, ...proposed.filter((item) => !seen.has(item.id))]);
          })
          .catch(() => undefined),
      );
  }, []);

  const completeness = useMemo(() => classCompleteness(active.boxes, RARE_REVIEW_CLASSES), [active.boxes]);

  function update(next: ClassFrame, note: string) {
    setFrames((current) => current.map((item) => (item.id === next.id ? { ...next, history: [...next.history, note] } : item)));
  }

  function onPointerDown(event: PointerEvent<HTMLDivElement>) {
    const bounds = stageRef.current?.getBoundingClientRect();
    if (!bounds) return;
    const point = clientToImage(event.clientX, event.clientY, bounds, active.width, active.height);
    if (!point) return;
    drag.current = point;
  }

  function onPointerUp(event: PointerEvent<HTMLDivElement>) {
    const start = drag.current;
    drag.current = null;
    const bounds = stageRef.current?.getBoundingClientRect();
    if (!start || !bounds) return;
    const point = clientToImage(event.clientX, event.clientY, bounds, active.width, active.height);
    if (!point) return;
    const box = pixelsToYolo({ x: Math.min(start.x, point.x), y: Math.min(start.y, point.y), w: Math.abs(point.x - start.x), h: Math.abs(point.y - start.y) }, active.width, active.height);
    if (!box) {
      setNotice("The box is under 2 pixels and was not stored.");
      return;
    }
    const created: ClassBox = { id: `box-${Date.now()}`, className, origin: "human", verified: false, ...box };
    update({ ...active, boxes: [...active.boxes, created], annotatorId: annotator }, `Added unverified ${className}.`);
    setSelected(created.id);
  }

  function exportFrame() {
    const candidate = { ...active, annotatorId: annotator };
    const blocker = reviewExportBlocker(candidate);
    if (blocker) {
      setNotice(blocker);
      return;
    }
    const blob = new Blob([JSON.stringify(candidate, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `review-${candidate.id.slice(0, 12)}.json`;
    link.click();
    URL.revokeObjectURL(url);
    update(candidate, "Exported a review file. The training manifest was not changed.");
  }

  function importFrame() {
    const candidate = { ...active, annotatorId: annotator };
    const blocker = reviewExportBlocker(candidate);
    if (blocker) {
      setNotice(blocker);
      return;
    }
    void fetch(apiUrl("/api/research/multiclass-review/import"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(candidate),
    })
      .then(async (response) => {
        const body = (await response.json().catch(() => null)) as { detail?: string; written?: boolean; accepted_boxes?: number; release?: string } | null;
        if (!response.ok) {
          setNotice(typeof body?.detail === "string" ? body.detail : "The review import was refused.");
          return;
        }
        if (!body?.written) {
          setNotice("The review was checked. No official box was written.");
          return;
        }
        update(candidate, `Imported ${body.accepted_boxes ?? 0} reviewed boxes into ${body.release ?? "the successor manifest"}.`);
        setNotice(`Reviewed boxes were written to ${body.release ?? "the successor manifest"}. Validation and test were not changed.`);
      })
      .catch(() => setNotice("The review import could not reach the research API."));
  }

  function onKey(event: KeyboardEvent) {
    const action = reviewShortcut(event.key);
    if (event.key === "[") setClassName((current) => cycleClass(current, -1));
    if (event.key === "]") setClassName((current) => cycleClass(current, 1));
    if (event.key === "Delete" && selected) {
      update({ ...active, boxes: active.boxes.filter((box) => box.id !== selected) }, "Deleted a box.");
      setSelected(null);
    }
    if (action === "empty") update({ ...active, status: "verified-empty", annotatorId: annotator }, "Marked verified-empty. Export still checks the annotator.");
    if (action === "partial") update({ ...active, status: "partial", annotatorId: annotator }, "Marked partial.");
    if (action === "reject") update({ ...active, status: "rejected", annotatorId: annotator }, "Rejected the frame.");
    if (action === "save") exportFrame();
    if (action === "next-rare") setIndex(nextSequenceIndex(visible, index));
  }

  return (
    <div className="mt-3 grid min-h-0 flex-1 gap-3 xl:grid-cols-12" data-testid="research-annotation-editor" onKeyDown={onKey}>
      <div className="xl:col-span-3">
        <p className="text-xs text-muted">{notice}</p>
        <label className="mt-2 block text-xs text-muted">
          Annotator
          <input className="mt-1 w-full rounded border border-line bg-transparent px-2 py-1 text-sm text-ink" value={annotator} onChange={(event) => setAnnotator(event.target.value)} data-testid="review-annotator" />
        </label>
        <label className="mt-2 block text-xs text-muted">
          Class
          <select className="mt-1 w-full rounded border border-line bg-transparent px-2 py-1 text-sm text-ink" value={className} onChange={(event) => setClassName(event.target.value)} data-testid="review-class">
            {OFFICIAL_DETECTION_CLASSES.map((name) => <option key={name} value={name}>{name}</option>)}
          </select>
        </label>
        <button type="button" className="mt-2 rounded border border-line px-2 py-1 text-xs" onClick={() => setRareOnly((current) => !current)}>{rareOnly ? "Show every frame" : "Rare-source frames only"}</button>
        <ul className="mt-2 max-h-64 overflow-auto text-xs">
          {visible.map((item, itemIndex) => (
            <li key={item.id}>
              <button type="button" className={`block w-full truncate px-1 py-1 text-left ${item.id === active.id ? "text-cyan" : "text-muted"}`} onClick={() => setIndex(itemIndex)}>
                {item.practice ? "Practice canvas" : `${item.sequenceId} · ${item.boxes.length} provisional`}
              </button>
            </li>
          ))}
        </ul>
      </div>
      <div className="grid gap-2 xl:col-span-6 xl:grid-cols-2">
        <figure className="rounded border border-line bg-[#0b1220] p-2" data-testid="review-original">
          {active.imageUrl ? <img src={active.imageUrl} alt="Original training frame" className="block h-auto w-full" /> : <div className="h-40 bg-[linear-gradient(135deg,#1e293b,#0f172a)]" />}
          <figcaption className="mt-1 text-xs text-muted">Original. No boxes.</figcaption>
        </figure>
        <div ref={stageRef} className="relative rounded border border-line bg-[#0b1220]" data-testid="review-annotated" onPointerDown={onPointerDown} onPointerUp={onPointerUp} tabIndex={0}>
          {active.imageUrl ? <img src={active.imageUrl} alt="Annotated training frame" className="pointer-events-none block h-auto w-full" /> : <div className="h-40 bg-[linear-gradient(135deg,#1e293b,#0f172a)]" />}
          <svg className="absolute inset-0 h-full w-full" viewBox={`0 0 ${active.width} ${active.height}`}>
            {active.boxes.map((box) => {
              const rect = yoloToPixels(box, active.width, active.height);
              const stroke = box.verified ? "#22c55e" : box.agreement === "conflict" ? "#f87171" : box.agreement === "propagated" ? "#c084fc" : "#facc15";
              return <rect key={box.id} x={rect.x} y={rect.y} width={rect.w} height={rect.h} fill={box.id === selected ? "rgba(92,225,255,0.25)" : "rgba(250,204,21,0.15)"} stroke={stroke} onClick={(event) => { event.stopPropagation(); setSelected(box.id); }} />;
            })}
          </svg>
        </div>
      </div>
      <div className="text-xs text-muted xl:col-span-3">
        <p>Status: {active.status}. Boxes stay provisional until you press Accept box.</p>
        <p className="mt-2">Completeness: {Object.entries(completeness).map(([name, state]) => `${name} ${state}`).join(", ") || "none"}.</p>
        <div className="mt-2 flex flex-wrap gap-2">
          <button type="button" className="rounded border border-line px-2 py-1" onClick={() => selected && update({ ...active, boxes: active.boxes.map((box) => box.id === selected ? { ...box, verified: true, origin: "human" } : box) }, "Accepted one box after review. It is a human label.")}>Accept box</button>
          <button type="button" className="rounded border border-line px-2 py-1" onClick={() => selected && update({ ...active, boxes: active.boxes.filter((box) => box.id !== selected) }, "Rejected a detector box.")}>Reject box</button>
          <button type="button" className="rounded border border-line px-2 py-1" onClick={() => selected && update({ ...active, boxes: active.boxes.map((box) => box.id === selected ? { ...box, className, verified: false, origin: "detector" } : box) }, `Corrected the class to ${className}. The box stays provisional.`)}>Correct class</button>
          <button type="button" data-testid="review-export" className="rounded border border-cyan px-2 py-1 text-cyan" onClick={exportFrame}>Export review</button>
          <button type="button" data-testid="review-import" className="rounded border border-cyan px-2 py-1 text-cyan" onClick={importFrame}>Import reviewed</button>
        </div>
        <ul className="mt-3 max-h-32 overflow-auto">
          {active.boxes.map((box) => (
            <li key={box.id}>
              <button type="button" className={box.id === selected ? "text-cyan" : ""} onClick={() => setSelected(box.id)}>
                {box.className} · {box.tier || (box.verified ? "gold" : "quarantine")} · {box.verified ? "accepted" : box.agreement || "provisional"}
              </button>
            </li>
          ))}
        </ul>
        <ol className="mt-3 max-h-40 overflow-auto">
          {active.history.map((line, lineIndex) => <li key={`${active.id}-${lineIndex}`}>{line}</li>)}
        </ol>
      </div>
    </div>
  );
}
