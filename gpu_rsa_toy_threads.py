"""
gpu_rsa_toy_threads.py

Educational toy example:
Parallel factor search for a very small RSA-like modulus using ONE GPU
and many CUDA threads.

This is NOT intended to break real cryptographic keys.
It only demonstrates GPU parallelism with Numba CUDA.

Requirements:
    pip install numba numpy

Run from terminal:
    python gpu_rsa_toy_threads.py --n 100160063
    python gpu_rsa_toy_threads.py --n 1000036000099 --threads-per-block 256
    python gpu_rsa_toy_threads.py --compare --n 1000036000099

Run from Jupyter:
    from gpu_rsa_toy_threads import run_experiment
    run_experiment(n=100160063, use_gpu=True, compare=True)

Author: Educational example
"""

import argparse
import math
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

try:
    from numba import cuda
    CUDA_IMPORT_OK = True
except Exception:
    CUDA_IMPORT_OK = False
    cuda = None


# ============================================================
# Data structures
# ============================================================

@dataclass
class FactorizationResult:
    mode: str
    n: int
    p: Optional[int]
    q: Optional[int]
    search_start: int
    search_end: int
    elapsed_seconds: float
    threads_per_block: Optional[int] = None
    blocks_per_grid: Optional[int] = None
    total_threads: Optional[int] = None
    gpu_id: Optional[int] = None


# ============================================================
# CUDA kernel
# ============================================================

if CUDA_IMPORT_OK:
    @cuda.jit
    def find_factor_kernel(n, search_start, search_end, result):
        """
        Each CUDA thread tests exactly one candidate divisor.

        result[0] = 0 means no factor has been found yet.
        result[0] = d means d is a divisor of n.
        """

        idx = cuda.grid(1)
        candidate = search_start + idx

        if candidate > search_end:
            return

        # If another thread already found a factor, skip work.
        if result[0] != 0:
            return

        if candidate < 2:
            return

        if n % candidate == 0:
            result[0] = candidate


# ============================================================
# CPU sequential baseline
# ============================================================

def factorize_cpu(n: int) -> FactorizationResult:
    """
    Sequential CPU baseline.
    Tries candidates from 2 to sqrt(n).
    """

    search_start = 2
    search_end = math.isqrt(n)

    t0 = time.perf_counter()

    factor = None
    for candidate in range(search_start, search_end + 1):
        if n % candidate == 0:
            factor = candidate
            break

    t1 = time.perf_counter()

    if factor is None:
        p = None
        q = None
    else:
        p = factor
        q = n // factor

    return FactorizationResult(
        mode="cpu",
        n=n,
        p=p,
        q=q,
        search_start=search_start,
        search_end=search_end,
        elapsed_seconds=t1 - t0,
    )


# ============================================================
# Single GPU, many CUDA threads
# ============================================================

def factorize_gpu_threads(
    n: int,
    gpu_id: int = 0,
    threads_per_block: int = 256,
) -> FactorizationResult:
    """
    GPU factorization using ONE GPU and many CUDA threads.

    This function is notebook-safe because it does not use multiprocessing.
    """

    if not CUDA_IMPORT_OK:
        raise RuntimeError("Numba CUDA could not be imported.")

    if not cuda.is_available():
        raise RuntimeError("CUDA is not available. Check NVIDIA driver, CUDA and Numba.")

    cuda.select_device(gpu_id)

    search_start = 2
    search_end = math.isqrt(n)
    total_candidates = search_end - search_start + 1

    blocks_per_grid = math.ceil(total_candidates / threads_per_block)
    total_threads = blocks_per_grid * threads_per_block

    result_host = np.array([0], dtype=np.int64)
    result_device = cuda.to_device(result_host)

    # First call may include JIT compilation time.
    t0 = time.perf_counter()

    find_factor_kernel[blocks_per_grid, threads_per_block](
        np.int64(n),
        np.int64(search_start),
        np.int64(search_end),
        result_device,
    )

    cuda.synchronize()

    result_host = result_device.copy_to_host()

    t1 = time.perf_counter()

    factor = int(result_host[0])

    if factor == 0:
        p = None
        q = None
    else:
        p = factor
        q = n // factor

    return FactorizationResult(
        mode="gpu_threads",
        n=n,
        p=p,
        q=q,
        search_start=search_start,
        search_end=search_end,
        elapsed_seconds=t1 - t0,
        threads_per_block=threads_per_block,
        blocks_per_grid=blocks_per_grid,
        total_threads=total_threads,
        gpu_id=gpu_id,
    )


# ============================================================
# Optional warm-up
# ============================================================

def warmup_gpu(gpu_id: int = 0, threads_per_block: int = 256) -> None:
    """
    Runs a tiny GPU job to trigger Numba JIT compilation before measuring.
    Useful for fairer timing.
    """

    if CUDA_IMPORT_OK and cuda.is_available():
        factorize_gpu_threads(
            n=100160063,
            gpu_id=gpu_id,
            threads_per_block=threads_per_block,
        )


# ============================================================
# Reporting utilities
# ============================================================

def print_result(result: FactorizationResult) -> None:
    print("=" * 70)
    print(f"Mode: {result.mode}")
    print("=" * 70)
    print(f"n: {result.n}")
    print(f"Search interval: [{result.search_start}, {result.search_end}]")

    if result.mode == "gpu_threads":
        print(f"GPU id: {result.gpu_id}")
        print(f"Threads per block: {result.threads_per_block}")
        print(f"Blocks per grid: {result.blocks_per_grid}")
        print(f"Total launched CUDA threads: {result.total_threads}")

    print(f"p: {result.p}")
    print(f"q: {result.q}")

    if result.p is not None and result.q is not None:
        print(f"Verification p*q: {result.p * result.q}")
        print(f"Correct: {result.p * result.q == result.n}")

    print(f"Elapsed time: {result.elapsed_seconds:.8f} seconds")
    print()


def print_comparison(cpu_result: FactorizationResult, gpu_result: FactorizationResult) -> None:
    print("=" * 70)
    print("CPU vs GPU comparison")
    print("=" * 70)
    print(f"n: {cpu_result.n}")
    print(f"CPU time: {cpu_result.elapsed_seconds:.8f} seconds")
    print(f"GPU time: {gpu_result.elapsed_seconds:.8f} seconds")

    if gpu_result.elapsed_seconds > 0:
        speedup = cpu_result.elapsed_seconds / gpu_result.elapsed_seconds
        print(f"Speedup CPU/GPU: {speedup:.4f}x")

    print()
    print("Interpretation note:")
    print("- For small n, GPU can be slower because CUDA startup and JIT overhead dominate.")
    print("- For larger toy n, more CUDA threads do useful work and GPU may become beneficial.")
    print("- This does not represent a practical attack against real RSA.")
    print()


# ============================================================
# Public function for notebooks
# ============================================================

def run_experiment(
    n: int = 100160063,
    use_gpu: bool = True,
    compare: bool = False,
    gpu_id: int = 0,
    threads_per_block: int = 256,
    warmup: bool = False,
) -> Tuple[Optional[FactorizationResult], Optional[FactorizationResult]]:
    """
    Notebook-friendly entry point.

    Examples:
        run_experiment(n=100160063, use_gpu=True)
        run_experiment(n=1000036000099, compare=True)
        run_experiment(n=1000036000099, threads_per_block=512)
    """

    cpu_result = None
    gpu_result = None

    if warmup and use_gpu:
        print("Running GPU warm-up...")
        warmup_gpu(gpu_id=gpu_id, threads_per_block=threads_per_block)

    if compare:
        cpu_result = factorize_cpu(n)
        print_result(cpu_result)

        if use_gpu:
            gpu_result = factorize_gpu_threads(
                n=n,
                gpu_id=gpu_id,
                threads_per_block=threads_per_block,
            )
            print_result(gpu_result)
            print_comparison(cpu_result, gpu_result)

        return cpu_result, gpu_result

    if use_gpu:
        gpu_result = factorize_gpu_threads(
            n=n,
            gpu_id=gpu_id,
            threads_per_block=threads_per_block,
        )
        print_result(gpu_result)
        return None, gpu_result

    cpu_result = factorize_cpu(n)
    print_result(cpu_result)
    return cpu_result, None


# ============================================================
# CLI
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Toy RSA factorization using one GPU and many CUDA threads."
    )

    parser.add_argument(
        "--n",
        type=int,
        default=100160063,
        help="Toy RSA modulus to factorize. Default: 10007 * 10009.",
    )

    parser.add_argument(
        "--gpu-id",
        type=int,
        default=0,
        help="GPU id to use. Default: 0.",
    )

    parser.add_argument(
        "--threads-per-block",
        type=int,
        default=256,
        help="CUDA threads per block. Common values: 128, 256, 512, 1024.",
    )

    parser.add_argument(
        "--mode",
        choices=["cpu", "gpu"],
        default="gpu",
        help="Execution mode. Default: gpu.",
    )

    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run CPU and GPU and compare times.",
    )

    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Run a small GPU warm-up before measuring.",
    )

    return parser


def main(argv=None) -> None:
    parser = build_parser()

    # parse_known_args makes this safe in Jupyter because it ignores -f kernel.json
    args, unknown = parser.parse_known_args(argv)

    if unknown:
        print(f"Warning: ignored external arguments: {unknown}")

    use_gpu = args.mode == "gpu"

    run_experiment(
        n=args.n,
        use_gpu=use_gpu,
        compare=args.compare,
        gpu_id=args.gpu_id,
        threads_per_block=args.threads_per_block,
        warmup=args.warmup,
    )


if __name__ == "__main__":
    main()
