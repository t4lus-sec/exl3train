"""Locked, interleaved ABBA GPU benchmark & roofline utilities for sm_120."""

from __future__ import annotations

import contextlib
import fcntl
import os
import statistics
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch

LOCK_PATH = "/tmp/gpu_bench.lock"

# Measured hardware peaks for NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120)
RTX_PRO_6000_PEAKS = {
    "hbm_gbps": 1460.0,
    "bf16_tflops": 378.0,
    "fp16_tflops": 378.0,
    "int8_tops": 656.0,
    "fp8_tflops": 710.0,
}


@contextlib.contextmanager
def gpu_bench_lock(path: str = LOCK_PATH):
    """Acquire an exclusive flock around timed GPU benchmarks (no-op if outer flock holds it)."""
    if os.environ.get("EXL3_GPU_LOCKED") == "1":
        yield
        return
    with open(path, "w") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


_L2_FLUSH_BUF: Optional[torch.Tensor] = None


def flush_l2_cache(size_mb: int = 256):
    """Evict the 134 MB Blackwell L2 cache cleanly before a timed launch."""
    global _L2_FLUSH_BUF
    n_bytes = size_mb * 1024 * 1024
    if _L2_FLUSH_BUF is None or _L2_FLUSH_BUF.numel() < n_bytes:
        _L2_FLUSH_BUF = torch.empty(n_bytes, dtype=torch.uint8, device="cuda")
    _L2_FLUSH_BUF.zero_()


@dataclass
class TimingStats:
    name: str
    median_ms: float
    mean_ms: float
    min_ms: float
    p90_ms: float
    wall_median_ms: float
    peak_vram_mb: float
    samples_ms: List[float]


def time_single_fn(
    fn: Callable[[], object],
    warmup: int = 10,
    iters: int = 30,
    flush_l2: bool = True,
) -> Tuple[List[float], List[float], float]:
    """Time `fn` with CUDA events + wall-clock under clean synchronization."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    # One clean pass to measure peak allocation
    fn()
    torch.cuda.synchronize()
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    gpu_ms: List[float] = []
    wall_ms: List[float] = []
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    for _ in range(iters):
        if flush_l2:
            flush_l2_cache()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        start_ev.record()
        fn()
        end_ev.record()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        gpu_ms.append(float(start_ev.elapsed_time(end_ev)))
        wall_ms.append((t1 - t0) * 1000.0)

    return gpu_ms, wall_ms, peak_vram_mb


def benchmark_interleaved_abba(
    arms: List[Tuple[str, Callable[[], object]]],
    warmup: int = 8,
    rounds: int = 6,
    iters_per_round: int = 5,
    flush_l2: bool = True,
    use_lock: bool = True,
) -> Dict[str, TimingStats]:
    """Interleaved symmetric ABBA-style timing across multiple arms to eliminate thermal drift.

    For arms [A, B, C], even rounds run A->B->C and odd rounds run C->B->A.
    """
    ctx = gpu_bench_lock() if use_lock else contextlib.nullcontext()
    with ctx:
        # Warmup every arm
        for _, fn in arms:
            for _ in range(warmup):
                fn()
        torch.cuda.synchronize()

        peak_mb: Dict[str, float] = {}
        for name, fn in arms:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            fn()
            torch.cuda.synchronize()
            peak_mb[name] = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

        gpu_samples: Dict[str, List[float]] = {name: [] for name, _ in arms}
        wall_samples: Dict[str, List[float]] = {name: [] for name, _ in arms}
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)

        for r in range(rounds):
            order = arms if (r % 2 == 0) else list(reversed(arms))
            for name, fn in order:
                for _ in range(iters_per_round):
                    if flush_l2:
                        flush_l2_cache()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    start_ev.record()
                    fn()
                    end_ev.record()
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    gpu_samples[name].append(float(start_ev.elapsed_time(end_ev)))
                    wall_samples[name].append((t1 - t0) * 1000.0)

    results: Dict[str, TimingStats] = {}
    for name, _ in arms:
        s = sorted(gpu_samples[name])
        w = sorted(wall_samples[name])
        p90_idx = min(len(s) - 1, int(0.9 * len(s)))
        results[name] = TimingStats(
            name=name,
            median_ms=float(statistics.median(s)),
            mean_ms=float(statistics.mean(s)),
            min_ms=float(s[0]),
            p90_ms=float(s[p90_idx]),
            wall_median_ms=float(statistics.median(w)),
            peak_vram_mb=peak_mb[name],
            samples_ms=s,
        )
    return results


def moe_layer_flops_and_bytes(
    T: int,
    E: int,
    top_k: int,
    H: int,
    I: int,
    bpw: float,
    include_bwd: bool = True,
) -> Dict[str, float]:
    """Compute exact GEMM FLOPs and minimum weight bytes for a SwiGLU MoE expert layer.

    Forward:
      gate_up: [T*top_k, H] @ [H, 2*I]  -> 2 * (T*top_k) * H * (2*I)
      down:    [T*top_k, I] @ [I, H]    -> 2 * (T*top_k) * I * H
      Total fwd FLOPs = 6 * T * top_k * H * I
    Backward (dgrad only for frozen quantized weights):
      down dgrad:    2 * (T*top_k) * H * I
      gate_up dgrad: 2 * (T*top_k) * (2*I) * H
      Total bwd dgrad FLOPs = 6 * T * top_k * H * I
    Weight params (all E experts): E * (3 * H * I)
    """
    fwd_flops = 6.0 * T * top_k * H * I
    total_flops = fwd_flops * (2.0 if include_bwd else 1.0)
    weight_params = float(E * 3 * H * I)
    weight_bytes_per_pass = weight_params * (bpw / 8.0)
    total_weight_bytes = weight_bytes_per_pass * (2.0 if include_bwd else 1.0)
    return {
        "fwd_flops": fwd_flops,
        "total_flops": total_flops,
        "weight_params": weight_params,
        "weight_bytes_per_pass": weight_bytes_per_pass,
        "total_weight_bytes": total_weight_bytes,
        "hbm_floor_ms": (total_weight_bytes / (RTX_PRO_6000_PEAKS["hbm_gbps"] * 1e9)) * 1e3,
        "bf16_compute_floor_ms": (total_flops / (RTX_PRO_6000_PEAKS["bf16_tflops"] * 1e12)) * 1e3,
        "int8_compute_floor_ms": (total_flops / (RTX_PRO_6000_PEAKS["int8_tops"] * 1e12)) * 1e3,
        "fp8_compute_floor_ms": (total_flops / (RTX_PRO_6000_PEAKS["fp8_tflops"] * 1e12)) * 1e3,
    }
