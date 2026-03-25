import gc
from collections.abc import Mapping, Sequence

import torch
import yaml
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from ktransformers.models.custom_cache import StaticCache
from ktransformers.optimize.optimize import del_meta, gen_optimize_config, inject, translate_model_config
from ktransformers.util.custom_loader import GGUFLoader
from ktransformers.util.custom_gguf import translate_name_to_gguf
from ktransformers.util.embedding_runtime import embed_model_input_ids
from ktransformers.util.model_runtime import custom_models, prepare_model_runtime
from ktransformers.util.runtime import normalize_torch_device, resolve_runtime_device, set_runtime_device, synchronize_runtime_device
from ktransformers.util.utils import (
    configure_deterministic_smoke_generation,
    get_all_used_cuda_device,
    get_device,
    load_weights,
    sync_all_device,
)


DEFAULT_TINYLLAMA_TRACE_MODULES = [
    "model.embed_tokens",
    "model.layers.0.input_layernorm",
    "model.layers.0.self_attn.q_proj",
    "model.layers.0.self_attn.k_proj",
    "model.layers.0.self_attn.v_proj",
    "model.layers.0.self_attn.o_proj",
    "model.layers.0.post_attention_layernorm",
    "model.layers.0.mlp.gate_proj",
    "model.layers.0.mlp.up_proj",
    "model.layers.0.mlp.down_proj",
    "model.norm",
    "lm_head",
]

DEFAULT_TINYLLAMA_LOADER_KEYS = [
    "model.embed_tokens.weight",
    "lm_head.weight",
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.self_attn.k_proj.weight",
    "model.layers.0.self_attn.v_proj.weight",
    "model.layers.0.self_attn.o_proj.weight",
    "model.layers.0.mlp.gate_proj.weight",
    "model.layers.0.mlp.up_proj.weight",
    "model.layers.0.mlp.down_proj.weight",
]


def resolve_module(root, path: str):
    cur = root
    for part in path.split("."):
        if part.isdigit():
            cur = cur[int(part)]
        else:
            cur = getattr(cur, part)
    return cur


def _extract_tensor(value):
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, Mapping):
        for item in value.values():
            tensor = _extract_tensor(item)
            if tensor is not None:
                return tensor
        return None
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            tensor = _extract_tensor(item)
            if tensor is not None:
                return tensor
    return None


def summarize_tensor(tensor: torch.Tensor | None):
    if tensor is None:
        return {
            "has_tensor": False,
            "shape": None,
            "device": None,
            "dtype": None,
            "isfinite": None,
            "all_zero": None,
            "all_nan_or_inf": None,
            "nan_count": None,
            "inf_count": None,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
        }

    data = tensor.detach()
    stats_tensor = data.to(torch.float32).cpu()
    finite_mask = torch.isfinite(stats_tensor)
    finite_values = stats_tensor[finite_mask]
    isfinite = bool(finite_mask.all().item())
    nan_count = int(torch.isnan(stats_tensor).sum().item()) if torch.is_floating_point(stats_tensor) else 0
    inf_count = int(torch.isinf(stats_tensor).sum().item()) if torch.is_floating_point(stats_tensor) else 0
    all_zero = bool(torch.count_nonzero(stats_tensor).item() == 0)
    all_nan_or_inf = bool(finite_mask.sum().item() == 0)

    if finite_values.numel() == 0:
        min_val = max_val = mean_val = std_val = None
    else:
        min_val = float(finite_values.min().item())
        max_val = float(finite_values.max().item())
        mean_val = float(finite_values.mean().item())
        std_val = float(finite_values.std(unbiased=False).item()) if finite_values.numel() > 1 else 0.0

    return {
        "has_tensor": True,
        "shape": list(data.shape),
        "device": str(data.device),
        "dtype": str(data.dtype),
        "isfinite": isfinite,
        "all_zero": all_zero,
        "all_nan_or_inf": all_nan_or_inf,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "min": min_val,
        "max": max_val,
        "mean": mean_val,
        "std": std_val,
    }


def _build_meta_model(config):
    with torch.device("meta"):
        if config.architectures[0] in custom_models:
            return custom_models[config.architectures[0]](config)
        attn_implementation = "eager"
        return AutoModelForCausalLM.from_config(
            config, trust_remote_code=True, attn_implementation=attn_implementation
        )


def _load_ktransformers_model_with_loader(module, rule_file: str, gguf_loader: GGUFLoader, model_config, default_device: str):
    with open(rule_file, "r", encoding="utf-8") as f:
        rule_list = yaml.load(f.read(), Loader=yaml.FullLoader)

    optimize_config = {}
    gen_optimize_config(module, optimize_config, rule_list, default_device=default_device)
    model_config = translate_model_config(model_config)

    with torch.device("meta"):
        inject(module, optimize_config, model_config, gguf_loader)
    load_weights(module.lm_head, gguf_loader, "lm_head.", device=default_device)
    load_weights(module, gguf_loader, device=default_device)
    module.gguf_loader = gguf_loader
    del_meta(module)


def build_ktransformers_debug_model(
    model_path: str,
    model_config_path: str,
    gguf_path: str,
    optimize_config_path: str,
    device: str = "mps",
    seed: int = 0,
    apply_llama_qk_remap: bool = True,
):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    config = AutoConfig.from_pretrained(model_config_path or model_path, trust_remote_code=True)
    runtime_device = resolve_runtime_device(device)
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(prepare_model_runtime(config, runtime_device))
    try:
        model = _build_meta_model(config)
    finally:
        torch.set_default_dtype(old_dtype)

    loader = GGUFLoader(gguf_path, apply_llama_qk_remap=apply_llama_qk_remap)
    _load_ktransformers_model_with_loader(model, optimize_config_path, loader, config, runtime_device)
    try:
        model.generation_config = GenerationConfig.from_pretrained(model_path)
    except Exception:
        model.generation_config = GenerationConfig(do_sample=False)
    if model.generation_config.pad_token_id is None:
        model.generation_config.pad_token_id = model.generation_config.eos_token_id
    configure_deterministic_smoke_generation(model, deterministic_smoke=True, seed=seed)
    model.eval()
    return model, tokenizer, loader


def build_transformers_reference_model(model_path: str, device: str = "mps"):
    runtime_device = resolve_runtime_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if runtime_device == "mps" else None,
        trust_remote_code=True,
    ).to(runtime_device).eval()
    return model, tokenizer


def cleanup_model(model, device: str):
    del model
    synchronize_runtime_device(device)
    gc.collect()


def _run_ktransformers_prefill(model, inputs, mode: str = "normal", chunk_size: int = 16384):
    device_map = model.gguf_loader.tensor_device_map
    torch_device = normalize_torch_device(get_device("model.layers.0.self_attn", device_map))
    inputs = inputs.to(torch_device)
    batch_size, seq_length = inputs.shape
    all_devices = get_all_used_cuda_device(device_map)

    def chunk_prefill(prefill_inputs, cache_position, past_key_values):
        output_device = None if mode == "long_context" else torch_device
        inputs_embeds = embed_model_input_ids(
            model,
            prefill_inputs,
            output_device=output_device,
        )
        logits = model(
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            past_key_values=past_key_values,
            return_dict=False,
            use_cache=True,
        )[0]
        return logits[:, -1:, :].clone().to(torch_device)

    set_runtime_device(torch_device)
    with torch.no_grad():
        if mode != "long_context":
            past_key_values = StaticCache(
                config=model.config,
                max_batch_size=batch_size,
                max_cache_len=seq_length + 1,
                device=device_map,
                dtype=model.dtype,
            )
        else:
            past_key_values = None

        cache_position = torch.arange(seq_length, device=torch_device, dtype=torch.int32)
        chunk_start = 0
        logits = None
        while chunk_start < seq_length:
            chunk_end = min(chunk_start + chunk_size, seq_length)
            if past_key_values is not None:
                past_key_values.cur_idx = cache_position[chunk_start:chunk_end]
            logits = chunk_prefill(
                inputs[:, chunk_start:chunk_end],
                cache_position[chunk_start:chunk_end],
                past_key_values,
            )
            chunk_start += chunk_size

        if logits is None:
            raise RuntimeError("Failed to produce prefill logits")
        sync_all_device(all_devices)
        return logits.detach().cpu()


def _run_transformers_prefill(model, inputs, device: str):
    runtime_device = resolve_runtime_device(device)
    with torch.no_grad():
        logits = model(input_ids=inputs.to(runtime_device)).logits[:, -1:, :]
    return logits.detach().cpu()


def trace_module_outputs(model, module_names: list[str], runner):
    traces = {name: [] for name in module_names}
    handles = []
    call_counter = {"value": 0}

    def make_hook(name):
        def hook(_module, _inputs, output):
            tensor = _extract_tensor(output)
            stats = summarize_tensor(tensor)
            stats["call_index"] = call_counter["value"]
            traces[name].append(stats)
            call_counter["value"] += 1

        return hook

    for name in module_names:
        module = resolve_module(model, name)
        handles.append(module.register_forward_hook(make_hook(name)))

    try:
        logits = runner()
    finally:
        for handle in handles:
            handle.remove()

    ordered = []
    for name in module_names:
        for entry in traces[name]:
            ordered.append({"module": name, **entry})
    ordered.sort(key=lambda item: item["call_index"])
    first_nonfinite = next((entry for entry in ordered if entry["isfinite"] is False), None)
    return {
        "module_traces": traces,
        "ordered_traces": ordered,
        "first_nonfinite": first_nonfinite,
        "prefill_logits": logits,
        "prefill_logits_stats": summarize_tensor(logits),
    }


def trace_ktransformers_prefill(model, inputs, module_names: list[str] | None = None, mode: str = "normal", chunk_size: int = 16384):
    if module_names is None:
        module_names = DEFAULT_TINYLLAMA_TRACE_MODULES
    return trace_module_outputs(
        model,
        module_names,
        runner=lambda: _run_ktransformers_prefill(model, inputs, mode=mode, chunk_size=chunk_size),
    )


def trace_transformers_prefill(model, inputs, device: str = "mps", module_names: list[str] | None = None):
    if module_names is None:
        module_names = DEFAULT_TINYLLAMA_TRACE_MODULES
    return trace_module_outputs(
        model,
        module_names,
        runner=lambda: _run_transformers_prefill(model, inputs, device=device),
    )


def build_binary_layer_probe_names(num_hidden_layers: int):
    pending = [(0, num_hidden_layers - 1)]
    indices = []
    while pending:
        start, end = pending.pop(0)
        if start > end:
            continue
        mid = (start + end) // 2
        if mid not in indices:
            indices.append(mid)
        if start < mid:
            pending.append((start, mid - 1))
        if mid < end:
            pending.append((mid + 1, end))

    probe_names = ["model.embed_tokens"]
    for idx in indices:
        probe_names.extend(
            [
                f"model.layers.{idx}.input_layernorm",
                f"model.layers.{idx}.self_attn.q_proj",
                f"model.layers.{idx}.post_attention_layernorm",
                f"model.layers.{idx}.mlp.down_proj",
            ]
        )
    probe_names.extend(["model.norm", "lm_head"])
    return probe_names


def inspect_loader_tensor(loader: GGUFLoader, name: str, device: str = "cpu", target_dtype=None):
    translated_name = translate_name_to_gguf(name)
    tensor = loader.load_gguf_tensor(name, device=device, target_dtype=target_dtype)
    return {
        "name": name,
        "translated_name": translated_name,
        "ggml_type": int(loader.get_ggml_type(name)),
        "stats": summarize_tensor(tensor),
    }


def inspect_llama_qk_remap(loader: GGUFLoader, name: str, device: str = "cpu", target_dtype=None):
    before = loader.load_gguf_tensor(
        name,
        device=device,
        target_dtype=target_dtype,
        apply_llama_qk_remap=False,
    )
    after = loader.load_gguf_tensor(
        name,
        device=device,
        target_dtype=target_dtype,
        apply_llama_qk_remap=True,
    )
    return {
        "name": name,
        "translated_name": translate_name_to_gguf(name),
        "before_remap": summarize_tensor(before),
        "after_remap": summarize_tensor(after),
    }


def inspect_backend_weight(model, module_name: str):
    module = resolve_module(model, module_name)
    if hasattr(module, "prefill_linear") and getattr(module, "prefill_linear", None) is not None:
        prefill_weight = getattr(module.prefill_linear, "weight", None)
        generate_weight = getattr(module.generate_linear, "weight", None) if getattr(module, "generate_linear", None) is not None else None
        return {
            "module": module_name,
            "prefill_weight": summarize_tensor(prefill_weight),
            "generate_weight": summarize_tensor(generate_weight),
        }
    return {
        "module": module_name,
        "weight": summarize_tensor(getattr(module, "weight", None)),
    }


def first_nonfinite_module(trace_result):
    first = trace_result.get("first_nonfinite")
    return None if first is None else first["module"]
