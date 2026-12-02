interface SimulationBannerProps {
  warning: string | null;
}

export function SimulationBanner({ warning }: SimulationBannerProps) {
  return (
    <div className="border-b border-amber/30 bg-amber/10">
      <div className="mx-auto flex max-w-[1680px] flex-col gap-1 px-4 py-2 text-sm text-amber">
        <p>
          <strong className="font-semibold">Simulated scenario.</strong> Positions, activities, runway status, and
          events are scripted. Detector boxes on the video, when Detector mode is selected, come from YOLO and are
          separate from this scenario.
        </p>
        {warning ? <p className="text-xs text-ink">{warning}</p> : null}
      </div>
    </div>
  );
}
