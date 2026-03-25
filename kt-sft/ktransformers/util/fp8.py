import math
from typing import Union

import torch

from ktransformers.util.apple_accel import (
    is_apple_silicon,
    mlx_array_to_torch,
    mlx_is_available,
    torch_tensor_to_mlx,
)
from ktransformers.util.optional_extensions import get_triton_fp8_ops


DEFAULT_FP8_BLOCK_SIZE = 128


def _device_string(device: Union[str, torch.device]) -> str:
    if isinstance(device, torch.device):
        return str(device)
    return str(device)


def _device_type(device: Union[str, torch.device]) -> str:
    return _device_string(device).split(":", 1)[0]


def _expected_scale_shape(weight: torch.Tensor, block_size: int) -> tuple[int, int]:
    return (
        math.ceil(weight.size(0) / block_size),
        math.ceil(weight.size(1) / block_size),
    )


def validate_fp8_weight_dequant_inputs(
    weight: torch.Tensor,
    scale: torch.Tensor,
    block_size: int = DEFAULT_FP8_BLOCK_SIZE,
) -> None:
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    if weight.dim() != 2:
        raise ValueError(
            f"FP8 weight dequantization expects a 2D weight tensor, got shape {tuple(weight.shape)}"
        )
    if scale.dim() != 2:
        raise ValueError(
            f"FP8 weight dequantization expects a 2D scale tensor, got shape {tuple(scale.shape)}"
        )

    expected_shape = _expected_scale_shape(weight, block_size)
    if tuple(scale.shape) != expected_shape:
        raise ValueError(
            "FP8 weight_scale_inv shape mismatch: "
            f"expected {expected_shape} for weight shape {tuple(weight.shape)} with block_size={block_size}, "
            f"got {tuple(scale.shape)}"
        )


def torch_weight_dequant(
    weight: torch.Tensor,
    scale: torch.Tensor,
    block_size: int = DEFAULT_FP8_BLOCK_SIZE,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    validate_fp8_weight_dequant_inputs(weight, scale, block_size=block_size)

    weight = weight.contiguous()
    scale = scale.contiguous()

    expanded_scale = scale.to(torch.float32)
    expanded_scale = expanded_scale.repeat_interleave(block_size, dim=0)
    expanded_scale = expanded_scale.repeat_interleave(block_size, dim=1)
    expanded_scale = expanded_scale[: weight.size(0), : weight.size(1)]

    result = weight.to(torch.float32) * expanded_scale
    target_dtype = out_dtype or torch.get_default_dtype()
    return result.to(target_dtype).contiguous()


def mlx_weight_dequant(
    weight: torch.Tensor,
    scale: torch.Tensor,
    block_size: int = DEFAULT_FP8_BLOCK_SIZE,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    validate_fp8_weight_dequant_inputs(weight, scale, block_size=block_size)
    if not mlx_is_available():
        raise RuntimeError("MLX is unavailable for FP8 weight dequantization")

    mx_weight = torch_tensor_to_mlx(weight.contiguous().cpu().to(torch.float32))
    mx_scale = torch_tensor_to_mlx(scale.contiguous().cpu().to(torch.float32))

    mx = type(mx_weight).__module__.split(".")[0]
    if mx != "mlx":
        raise RuntimeError("Unexpected MLX array type during FP8 dequantization")
    import mlx.core as mlx_core

    expanded_scale = mlx_core.repeat(mx_scale, block_size, axis=0)
    expanded_scale = mlx_core.repeat(expanded_scale, block_size, axis=1)
    expanded_scale = expanded_scale[: weight.size(0), : weight.size(1)]
    result = mx_weight.astype(mlx_core.float32) * expanded_scale

    target_dtype = out_dtype or torch.get_default_dtype()
    return mlx_array_to_torch(result, dtype=target_dtype)


def _can_use_mlx_weight_dequant(device: str, prefer_mlx: bool) -> bool:
    if not prefer_mlx:
        return False
    if not is_apple_silicon() or not mlx_is_available():
        return False
    return _device_type(device) in {"cpu", "mps"}


def dequantize_fp8_weight(
    weight: torch.Tensor,
    scale: torch.Tensor,
    device: Union[str, torch.device] = "cpu",
    block_size: int = DEFAULT_FP8_BLOCK_SIZE,
    prefer_mlx: bool = True,
) -> torch.Tensor:
    validate_fp8_weight_dequant_inputs(weight, scale, block_size=block_size)

    target_device = _device_string(device)
    if _device_type(target_device) == "cuda":
        ops = get_triton_fp8_ops()
        if ops is not None:
            _, _, weight_dequant = ops
            return weight_dequant(
                weight.contiguous().to(target_device),
                scale.contiguous().to(target_device),
                block_size=block_size,
            ).contiguous()

    if _can_use_mlx_weight_dequant(target_device, prefer_mlx):
        return mlx_weight_dequant(weight, scale, block_size=block_size).to(target_device)

    return torch_weight_dequant(weight, scale, block_size=block_size).to(target_device)
