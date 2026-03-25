import torch
from torch import nn

from ktransformers.util.runtime import normalize_torch_device


def resolve_module_device(
    module: nn.Module, fallback: str | torch.device | None = None
) -> torch.device:
    weight = getattr(module, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.device.type != "meta":
        return weight.device

    for tensor in module.parameters():
        if tensor is not None and tensor.device.type != "meta":
            return tensor.device

    for tensor in module.buffers():
        if tensor is not None and tensor.device.type != "meta":
            return tensor.device

    if isinstance(fallback, torch.device):
        return fallback
    if fallback is None:
        return torch.device("cpu")

    normalized = normalize_torch_device(str(fallback))
    if normalized == "auto":
        return torch.device("cpu")
    return torch.device(normalized)


def resolve_requested_device(device: str | torch.device | None) -> torch.device | None:
    if device is None:
        return None
    if isinstance(device, torch.device):
        return device

    normalized = normalize_torch_device(str(device))
    if normalized == "auto":
        return torch.device("cpu")
    return torch.device(normalized)


def embed_input_ids(
    embed_tokens: nn.Module,
    input_ids: torch.Tensor,
    output_device: str | torch.device | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    lookup_device = resolve_module_device(embed_tokens, fallback=input_ids.device)
    tokens = input_ids if input_ids.device == lookup_device else input_ids.to(lookup_device)
    inputs_embeds = embed_tokens(tokens)

    if output_dtype is not None and inputs_embeds.dtype != output_dtype:
        inputs_embeds = inputs_embeds.to(dtype=output_dtype)

    if output_device is None:
        return inputs_embeds

    target_device = resolve_requested_device(output_device)
    if inputs_embeds.device != target_device:
        inputs_embeds = inputs_embeds.to(target_device)
    return inputs_embeds


def embed_model_input_ids(
    model,
    input_ids: torch.Tensor,
    output_device: str | torch.device | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return embed_input_ids(
        model.model.embed_tokens,
        input_ids,
        output_device=output_device,
        output_dtype=output_dtype,
    )
