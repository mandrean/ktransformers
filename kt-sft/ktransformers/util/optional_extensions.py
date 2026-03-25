import importlib
from functools import lru_cache

import torch


@lru_cache(maxsize=None)
def _load_optional_module(module_name: str):
    try:
        return importlib.import_module(module_name), None
    except Exception as exc:
        return None, exc


def _detect_backend() -> str:
    xpu_backend = getattr(torch, "xpu", None)
    if xpu_backend is not None and xpu_backend.is_available():
        return "xpu"

    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"

    if torch.cuda.is_available():
        return "cuda"

    return "cpu"


def get_optional_module(module_name: str):
    module, _ = _load_optional_module(module_name)
    return module


def require_optional_module(module_name: str, feature: str, backend: str | None = None):
    module, error = _load_optional_module(module_name)
    if module is not None:
        return module

    active_backend = backend or _detect_backend()
    raise RuntimeError(
        f"{feature} requires optional module '{module_name}', but it is unavailable "
        f"for backend '{active_backend}'. Build or install the matching extension "
        "before selecting this path."
    ) from error


def get_cpuinfer_ext():
    return get_optional_module("cpuinfer_ext")


def require_cpuinfer_ext(feature: str, backend: str | None = None):
    return require_optional_module("cpuinfer_ext", feature, backend)


def get_ktransformers_ops():
    return get_optional_module("KTransformersOps")


def require_ktransformers_ops(feature: str, backend: str | None = None):
    return require_optional_module("KTransformersOps", feature, backend)


def get_vllm_marlin():
    return get_optional_module("vLLMMarlin")


def require_vllm_marlin(feature: str, backend: str | None = None):
    return require_optional_module("vLLMMarlin", feature, backend)


def get_triton_fp8_module():
    return get_optional_module("ktransformers.ktransformers_ext.triton.fp8gemm")


def get_triton_fp8_ops():
    module = get_triton_fp8_module()
    if module is None:
        return None
    return module.fp8_gemm, module.act_quant, module.weight_dequant


def load_triton_fp8_ops(feature: str):
    ops = get_triton_fp8_ops()
    if ops is not None:
        return ops

    module = require_optional_module(
        "ktransformers.ktransformers_ext.triton.fp8gemm",
        feature,
    )
    return module.fp8_gemm, module.act_quant, module.weight_dequant
