"""Profiling utilities for performance analysis."""

import time
import jax
from typing import Callable, Dict, Any
from contextlib import contextmanager


@contextmanager
def profile_training_step(step_name: str = "step"):
    """Context manager for profiling training steps."""
    # Warmup
    yield
    
    # Profile
    start = time.time()
    yield
    end = time.time()
    
    print(f"{step_name} took {end - start:.4f} seconds")


def benchmark_function(
    fn: Callable,
    *args,
    num_warmup: int = 10,
    num_runs: int = 100,
    **kwargs,
) -> Dict[str, float]:
    """Benchmark a JAX function.
    
    Args:
        fn: Function to benchmark
        *args: Positional arguments
        num_warmup: Number of warmup runs
        num_runs: Number of benchmark runs
        **kwargs: Keyword arguments
    
    Returns:
        Dictionary with timing statistics
    """
    # Warmup
    for _ in range(num_warmup):
        _ = fn(*args, **kwargs)
    
    # Synchronize
    jax.block_until_ready(fn(*args, **kwargs))
    
    # Benchmark
    times = []
    for _ in range(num_runs):
        start = time.time()
        result = fn(*args, **kwargs)
        jax.block_until_ready(result)
        end = time.time()
        times.append(end - start)
    
    return {
        'mean': sum(times) / len(times),
        'min': min(times),
        'max': max(times),
        'std': (sum((t - sum(times) / len(times))**2 for t in times) / len(times))**0.5,
    }


def print_memory_usage():
    """Print current memory usage."""
    try:
        import psutil
        import os
        process = psutil.Process(os.getpid())
        mem_info = process.memory_info()
        print(f"RSS: {mem_info.rss / 1024 / 1024:.2f} MB")
        print(f"VMS: {mem_info.vms / 1024 / 1024:.2f} MB")
    except ImportError:
        print("psutil not installed, cannot show memory usage")
