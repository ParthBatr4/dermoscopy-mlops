"""Latency benchmarking helper (p50, p95) on CPU and GPU (when available)."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np


def benchmark_callable(
    fn: Callable[[], Any], warmup: int = 5, iters: int = 30
) -> dict[str, float]:
    """Measure p50, p95, and mean latency in milliseconds."""
    for _ in range(max(1, warmup)):
        fn()
    latencies_ms: list[float] = []
    for _ in range(max(1, iters)):
        t0 = time.perf_counter()
        fn()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(arr.mean()),
        "iters": float(len(arr)),
    }
