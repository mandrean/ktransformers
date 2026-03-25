import platform
import time
from functools import lru_cache
from statistics import mean, median
from typing import Any, Callable

import torch

from ktransformers.util.runtime import synchronize_runtime_device


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


@lru_cache(maxsize=1)
def get_mlx_core():
    if not is_apple_silicon():
        return None
    try:
        import mlx.core as mx
    except Exception:
        return None
    return mx


@lru_cache(maxsize=1)
def get_mlx_nn():
    if get_mlx_core() is None:
        return None
    try:
        import mlx.nn as nn
    except Exception:
        return None
    return nn


def mlx_is_available() -> bool:
    return get_mlx_core() is not None


def torch_tensor_to_mlx(tensor: torch.Tensor):
    mx = get_mlx_core()
    if mx is None:
        raise RuntimeError("MLX is unavailable on this system")
    return mx.array(tensor.detach().contiguous().cpu())


def mlx_array_to_torch(array: Any, dtype: torch.dtype | None = None) -> torch.Tensor:
    mx = get_mlx_core()
    if mx is None:
        raise RuntimeError("MLX is unavailable on this system")
    mx.eval(array)
    tensor = torch.utils.dlpack.from_dlpack(array)
    if dtype is not None and tensor.dtype != dtype:
        tensor = tensor.to(dtype=dtype)
    return tensor.contiguous()


def synchronize_apple_result(result: Any = None, device: str | None = "mps") -> None:
    mx = get_mlx_core()
    if mx is not None and result is not None and hasattr(result, "__dlpack_device__"):
        mx.eval(result)
    synchronize_runtime_device(device)


def benchmark_callable(
    fn: Callable[[], Any],
    warmup: int = 10,
    iterations: int = 50,
    device: str | None = "mps",
) -> dict[str, float | int]:
    for _ in range(max(warmup, 0)):
        result = fn()
        synchronize_apple_result(result, device)

    timings_ms: list[float] = []
    for _ in range(max(iterations, 1)):
        start = time.perf_counter()
        result = fn()
        synchronize_apple_result(result, device)
        timings_ms.append((time.perf_counter() - start) * 1000.0)

    return {
        "iterations": len(timings_ms),
        "median_ms": median(timings_ms),
        "mean_ms": mean(timings_ms),
        "min_ms": min(timings_ms),
        "max_ms": max(timings_ms),
    }
