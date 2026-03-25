import platform

import torch


def get_device_type(device: str | None) -> str:
    if device is None:
        return "auto"
    return str(device).strip().lower().split(":", 1)[0]


def normalize_runtime_device(device: str | None) -> str:
    value = "auto" if device is None else str(device).strip().lower()
    return value or "auto"


def normalize_torch_device(device: str | None) -> str:
    normalized = normalize_runtime_device(device)
    if normalized == "cuda":
        return "cuda:0"
    if normalized == "xpu":
        return "xpu:0"
    return normalized


def mps_is_available() -> bool:
    return (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and platform.system() == "Darwin"
    )


def xpu_is_available() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def resolve_runtime_device(device: str | None = "auto") -> str:
    normalized = normalize_runtime_device(device)
    if normalized != "auto":
        return normalized
    if mps_is_available():
        return "mps"
    if xpu_is_available():
        return "xpu"
    return "cuda"


def device_supports_cuda_graph(device: str | None) -> bool:
    return get_device_type(resolve_runtime_device(device)) == "cuda"


def set_runtime_device(device: str | None) -> None:
    normalized = normalize_torch_device(device)
    device_type = get_device_type(normalized)
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(normalized)
    elif device_type == "xpu" and xpu_is_available():
        torch.xpu.set_device(normalized)


def synchronize_runtime_device(device: str | None) -> None:
    normalized = normalize_torch_device(device)
    device_type = get_device_type(normalized)
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(normalized)
    elif device_type == "xpu" and xpu_is_available():
        torch.xpu.synchronize(normalized)
    elif device_type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()
