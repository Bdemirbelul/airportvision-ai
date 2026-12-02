"""Stage timings for one analysis. Disabled clocks do not synchronize the GPU."""

from __future__ import annotations

import subprocess
import threading
import time
from contextlib import contextmanager


def synchronize_cuda() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class StageClock:
    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self.seconds: dict[str, float] = {}
        self.calls: dict[str, int] = {}

    def add(self, name: str, elapsed: float) -> None:
        if not self.enabled:
            return
        self.seconds[name] = self.seconds.get(name, 0.0) + max(0.0, elapsed)
        self.calls[name] = self.calls.get(name, 0) + 1

    @contextmanager
    def measure(self, name: str):
        if not self.enabled:
            yield
            return
        synchronize_cuda()
        started = time.perf_counter()
        try:
            yield
        finally:
            synchronize_cuda()
            self.add(name, time.perf_counter() - started)


class GpuSampler:
    """Best-effort nvidia-smi samples. A missing tool leaves the summary empty."""

    def __init__(self) -> None:
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="airportvision-gpu-sample", daemon=True)
        self._thread.start()

    def finish(self) -> dict[str, float | int | None]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        if not self.samples:
            return {"samples": 0, "meanGpuPct": None, "maxGpuPct": None, "maxUsedMb": None}
        return {
            "samples": len(self.samples),
            "meanGpuPct": sum(item["gpuPct"] for item in self.samples) / len(self.samples),
            "maxGpuPct": max(item["gpuPct"] for item in self.samples),
            "maxUsedMb": max(item["usedMb"] for item in self.samples),
        }

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                output = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=2,
                )
                gpu_text, used_text = [part.strip() for part in output.splitlines()[0].split(",")]
                self.samples.append({"gpuPct": float(gpu_text), "usedMb": float(used_text)})
            except Exception:
                return
            self._stop.wait(0.5)
