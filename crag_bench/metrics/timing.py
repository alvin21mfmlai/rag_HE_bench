"""High-resolution timing, memory tracking, and repeated-trial statistics.

The benchmark reports *median* latency with dispersion (IQR / bootstrap CI) over several
trials after warmup, which is the robust choice for FHE microbenchmarks whose tails are
dominated by occasional GC / cache effects.
"""

from __future__ import annotations

import gc
import statistics
import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, List, Optional


# --------------------------------------------------------------------------------------
# Timer
# --------------------------------------------------------------------------------------
@dataclass
class TimingStats:
    samples_s: List[float] = field(default_factory=list)

    def add(self, seconds: float) -> None:
        self.samples_s.append(float(seconds))

    @property
    def n(self) -> int:
        return len(self.samples_s)

    @property
    def median_s(self) -> float:
        return statistics.median(self.samples_s) if self.samples_s else 0.0

    @property
    def mean_s(self) -> float:
        return statistics.fmean(self.samples_s) if self.samples_s else 0.0

    @property
    def stdev_s(self) -> float:
        return statistics.stdev(self.samples_s) if len(self.samples_s) > 1 else 0.0

    @property
    def min_s(self) -> float:
        return min(self.samples_s) if self.samples_s else 0.0

    @property
    def max_s(self) -> float:
        return max(self.samples_s) if self.samples_s else 0.0

    def quantile(self, q: float) -> float:
        if not self.samples_s:
            return 0.0
        xs = sorted(self.samples_s)
        idx = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
        return xs[idx]

    @property
    def iqr_s(self) -> float:
        return self.quantile(0.75) - self.quantile(0.25)

    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "median_s": self.median_s, "mean_s": self.mean_s, "stdev_s": self.stdev_s,
            "min_s": self.min_s, "max_s": self.max_s, "iqr_s": self.iqr_s,
            "median_ms": self.median_s * 1e3, "samples_s": list(self.samples_s),
        }


@contextmanager
def timer(stats: Optional[TimingStats] = None):
    """Context manager measuring elapsed wall-clock; appends to ``stats`` if given."""
    t0 = time.perf_counter()
    box = {"elapsed_s": 0.0}
    try:
        yield box
    finally:
        box["elapsed_s"] = time.perf_counter() - t0
        if stats is not None:
            stats.add(box["elapsed_s"])


def time_repeat(fn: Callable[[], object], repeats: int = 5, warmup: int = 1,
                collect_gc: bool = True) -> TimingStats:
    """Run ``fn`` ``warmup``+``repeats`` times, discard warmups, return TimingStats."""
    stats = TimingStats()
    for i in range(warmup + repeats):
        if collect_gc:
            gc.collect()
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        if i >= warmup:
            stats.add(dt)
    return stats


# --------------------------------------------------------------------------------------
# Memory
# --------------------------------------------------------------------------------------
@dataclass
class MemoryStats:
    peak_bytes: int = 0
    current_bytes: int = 0

    def to_dict(self) -> dict:
        return {"peak_bytes": self.peak_bytes, "current_bytes": self.current_bytes,
                "peak_mb": self.peak_bytes / 2**20}


@contextmanager
def memory_probe(enabled: bool = True):
    """Measure peak Python-heap allocation during the block via tracemalloc."""
    box = MemoryStats()
    if not enabled:
        yield box
        return
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        yield box
    finally:
        cur, peak = tracemalloc.get_traced_memory()
        box.current_bytes = int(cur)
        box.peak_bytes = int(peak)
        if started:
            tracemalloc.stop()
