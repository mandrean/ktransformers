import gc
from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F
import yaml
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from ktransformers.models.custom_cache import StaticCache
from ktransformers.optimize.optimize import (
    del_meta,
    gen_optimize_config,
    inject,
    materialize_meta_runtime_buffers,
    translate_model_config,
)
from ktransformers.util.custom_loader import GGUFLoader
from ktransformers.util.custom_gguf import translate_name_to_gguf
from ktransformers.util.embedding_runtime import embed_model_input_ids
from ktransformers.util.inference_state import InferenceState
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

DEFAULT_TINYLLAMA_ATTENTION_MODULES = [
    "model.layers.0.self_attn",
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


def _inference_state_name(mode):
    if isinstance(mode, InferenceState):
        return mode.name
    if hasattr(mode, "name"):
        return mode.name
    return None if mode is None else str(mode)


def summarize_linear_runtime_state(module, input_tensor: torch.Tensor | None = None):
    if not hasattr(module, "mode"):
        return None

    mode = getattr(module, "mode", None)
    if mode == InferenceState.PREFILL:
        selected_backend_name = "prefill_linear"
    elif mode in (InferenceState.GENERATE, InferenceState.UNLOAD):
        selected_backend_name = "generate_linear"
    else:
        selected_backend_name = None

    selected_backend = (
        getattr(module, selected_backend_name, None) if selected_backend_name is not None else None
    )
    prefill_backend = getattr(module, "prefill_linear", None)
    generate_backend = getattr(module, "generate_linear", None)
    return {
        "mode": _inference_state_name(mode),
        "selected_backend": selected_backend_name,
        "selected_backend_type": (
            type(selected_backend).__name__ if selected_backend is not None else None
        ),
        "prefill_backend_type": (
            type(prefill_backend).__name__ if prefill_backend is not None else None
        ),
        "generate_backend_type": (
            type(generate_backend).__name__ if generate_backend is not None else None
        ),
        "prefill_weight_loaded": bool(getattr(prefill_backend, "weight", None) is not None),
        "generate_weight_loaded": bool(getattr(generate_backend, "weight", None) is not None),
        "device": str(getattr(module, "device", None)) if getattr(module, "device", None) is not None else None,
        "input_device": str(input_tensor.device) if input_tensor is not None else None,
        "input_dtype": str(input_tensor.dtype) if input_tensor is not None else None,
    }


def _clone_tensor_for_capture(tensor: torch.Tensor | None):
    if tensor is None:
        return None
    return tensor.detach().cpu().clone()


def _summarize_diff(lhs: torch.Tensor | None, rhs: torch.Tensor | None):
    if lhs is None or rhs is None:
        return {"max_abs_diff": None, "mean_abs_diff": None}

    lhs_cpu = lhs.detach().to(torch.float32).cpu()
    rhs_cpu = rhs.detach().to(torch.float32).cpu()
    if lhs_cpu.shape != rhs_cpu.shape:
        return {"max_abs_diff": None, "mean_abs_diff": None}
    diff = (lhs_cpu - rhs_cpu).abs()
    return {
        "max_abs_diff": float(diff.max().item()),
        "mean_abs_diff": float(diff.mean().item()),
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
    materialize_meta_runtime_buffers(module, gguf_loader, default_device=default_device)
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


def _run_ktransformers_prefill(
    model,
    inputs,
    mode: str = "normal",
    chunk_size: int = 16384,
    use_cache: bool = True,
):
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
            use_cache=use_cache,
        )[0]
        return logits[:, -1:, :].clone().to(torch_device)

    set_runtime_device(torch_device)
    with torch.no_grad():
        if use_cache and mode != "long_context":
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


def trace_module_outputs(
    model,
    module_names: list[str],
    runner,
    *,
    attention_module_names: list[str] | None = None,
    capture_tensors_for_modules: list[str] | None = None,
):
    traces = {name: [] for name in module_names}
    handles = []
    call_counter = {"value": 0}
    inflight = {name: [] for name in module_names}
    capture_set = set(capture_tensors_for_modules or [])
    captured_tensors = {}

    attention_traces = {name: [] for name in attention_module_names or []}
    attention_counter = {"value": 0}
    attention_callbacks = []

    def make_pre_hook(name):
        def pre_hook(module, inputs):
            input_tensor = _extract_tensor(inputs)
            entry = {
                "call_index": call_counter["value"],
                "input_stats": summarize_tensor(input_tensor),
            }
            linear_state = summarize_linear_runtime_state(module, input_tensor)
            if linear_state is not None:
                entry["linear_state"] = linear_state
            if name in capture_set:
                entry["_captured_input_tensor"] = _clone_tensor_for_capture(input_tensor)
                entry["_captured_input_device"] = str(input_tensor.device) if input_tensor is not None else None
            inflight[name].append(entry)

        return pre_hook

    def make_hook(name):
        def hook(_module, _inputs, output):
            tensor = _extract_tensor(output)
            stats = summarize_tensor(tensor)
            if inflight[name]:
                entry = inflight[name].pop(0)
            else:
                entry = {
                    "call_index": call_counter["value"],
                    "input_stats": summarize_tensor(_extract_tensor(_inputs)),
                }
            entry.update(stats)
            entry["output_stats"] = stats
            if name in capture_set:
                entry["_captured_output_tensor"] = _clone_tensor_for_capture(tensor)
                entry["_captured_output_device"] = str(tensor.device) if tensor is not None else None
                captured_tensors[name] = {
                    "input": entry.get("_captured_input_tensor"),
                    "input_device": entry.get("_captured_input_device"),
                    "output": entry.get("_captured_output_tensor"),
                    "output_device": entry.get("_captured_output_device"),
                }
            traces[name].append(entry)
            call_counter["value"] += 1

        return hook

    def make_attention_callback(name):
        def callback(_module, stage, tensor):
            stats = summarize_tensor(tensor)
            stats["call_index"] = attention_counter["value"]
            stats["stage"] = stage
            attention_traces[name].append(stats)
            attention_counter["value"] += 1

        return callback

    for name in module_names:
        module = resolve_module(model, name)
        handles.append(module.register_forward_pre_hook(make_pre_hook(name)))
        handles.append(module.register_forward_hook(make_hook(name)))

    for name in attention_module_names or []:
        module = resolve_module(model, name)
        old_callback = getattr(module, "_ktransformers_debug_attention_callback", None)
        callback = make_attention_callback(name)
        setattr(module, "_ktransformers_debug_attention_callback", callback)
        attention_callbacks.append((module, old_callback))

    try:
        logits = runner()
    finally:
        for handle in handles:
            handle.remove()
        for module, old_callback in attention_callbacks:
            if old_callback is None:
                if hasattr(module, "_ktransformers_debug_attention_callback"):
                    delattr(module, "_ktransformers_debug_attention_callback")
            else:
                setattr(module, "_ktransformers_debug_attention_callback", old_callback)

    ordered = []
    for name in module_names:
        for entry in traces[name]:
            ordered.append({"module": name, **entry})
    ordered.sort(key=lambda item: item["call_index"])
    first_nonfinite = next((entry for entry in ordered if entry["isfinite"] is False), None)
    first_nonfinite_input = next(
        (entry for entry in ordered if entry["input_stats"]["isfinite"] is False),
        None,
    )

    ordered_attention = []
    for name in attention_module_names or []:
        for entry in attention_traces[name]:
            ordered_attention.append({"module": name, **entry})
    ordered_attention.sort(key=lambda item: item["call_index"])
    first_nonfinite_attention = next(
        (entry for entry in ordered_attention if entry["isfinite"] is False),
        None,
    )

    return {
        "module_traces": traces,
        "ordered_traces": ordered,
        "first_nonfinite": first_nonfinite,
        "first_nonfinite_input": first_nonfinite_input,
        "prefill_logits": logits,
        "prefill_logits_stats": summarize_tensor(logits),
        "captured_tensors": captured_tensors,
        "attention_stage_traces": attention_traces,
        "ordered_attention_stage_traces": ordered_attention,
        "first_nonfinite_attention_stage": first_nonfinite_attention,
    }


def trace_ktransformers_prefill(
    model,
    inputs,
    module_names: list[str] | None = None,
    mode: str = "normal",
    chunk_size: int = 16384,
    *,
    attention_module_names: list[str] | None = None,
    capture_tensors_for_modules: list[str] | None = None,
    use_cache: bool = True,
):
    if module_names is None:
        module_names = DEFAULT_TINYLLAMA_TRACE_MODULES
    return trace_module_outputs(
        model,
        module_names,
        runner=lambda: _run_ktransformers_prefill(
            model,
            inputs,
            mode=mode,
            chunk_size=chunk_size,
            use_cache=use_cache,
        ),
        attention_module_names=attention_module_names,
        capture_tensors_for_modules=capture_tensors_for_modules,
    )


def trace_transformers_prefill(
    model,
    inputs,
    device: str = "mps",
    module_names: list[str] | None = None,
    *,
    capture_tensors_for_modules: list[str] | None = None,
):
    if module_names is None:
        module_names = DEFAULT_TINYLLAMA_TRACE_MODULES
    return trace_module_outputs(
        model,
        module_names,
        runner=lambda: _run_transformers_prefill(model, inputs, device=device),
        capture_tensors_for_modules=capture_tensors_for_modules,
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


def inspect_linear_runtime(model, module_name: str, input_tensor: torch.Tensor | None = None):
    module = resolve_module(model, module_name)
    runtime = summarize_linear_runtime_state(module, input_tensor)
    return {
        "module": module_name,
        "runtime": runtime,
    }


def _load_dense_linear_weight(module, *, device: str, dtype: torch.dtype):
    backend = getattr(module, "generate_linear", None) or getattr(module, "prefill_linear", None)
    if backend is None or not hasattr(backend, "load_weight"):
        raise TypeError(f"{type(module).__name__} does not expose a loadable backend linear weight")

    raw = backend.load_weight(device=device)
    if isinstance(raw, tuple):
        raw_weight, raw_bias = raw
    else:
        raw_weight, raw_bias = raw, None

    weight = raw_weight.to(device=device, dtype=dtype)
    weight = weight.view(module.out_features, module.in_features).contiguous()
    bias = None if raw_bias is None else raw_bias.to(device=device, dtype=dtype).contiguous()
    return weight, bias


def replay_linear_with_captured_input(
    model,
    module_name: str,
    captured_input: torch.Tensor,
    *,
    input_device: str | None = None,
):
    from ktransformers.operators.linear import KLinearTorch

    module = resolve_module(model, module_name)
    if captured_input is None:
        raise ValueError("captured_input must be provided for replay")

    replay_device = input_device or getattr(module, "device", None) or str(captured_input.device)
    replay_dtype = captured_input.dtype
    replay_input = captured_input.to(device=replay_device, dtype=replay_dtype)

    active_output = None
    torch_output = None
    f_linear_output = None
    torch_backend = None
    dense_weight = None
    dense_bias = None

    with torch.no_grad():
        active_output = module(replay_input.clone())

        torch_backend = KLinearTorch(
            module.key,
            module.gguf_loader,
            module.config,
            module.orig_module,
            device=replay_device,
        )
        torch_backend.load(device=replay_device)
        torch_output = torch_backend.forward(replay_input.clone())

        dense_weight, dense_bias = _load_dense_linear_weight(
            module,
            device=replay_device,
            dtype=replay_dtype,
        )
        flat_input = replay_input.reshape(-1, replay_input.shape[-1])
        flat_output = F.linear(flat_input, dense_weight, dense_bias)
        f_linear_output = flat_output.reshape(*replay_input.shape[:-1], module.out_features)

    if torch_backend is not None:
        torch_backend.unload()
        del torch_backend

    return {
        "module": module_name,
        "input_stats": summarize_tensor(replay_input),
        "active_output": summarize_tensor(active_output),
        "torch_output": summarize_tensor(torch_output),
        "f_linear_output": summarize_tensor(f_linear_output),
        "active_vs_torch": _summarize_diff(active_output, torch_output),
        "active_vs_f_linear": _summarize_diff(active_output, f_linear_output),
        "torch_vs_f_linear": _summarize_diff(torch_output, f_linear_output),
        "active_output_tensor": _clone_tensor_for_capture(active_output),
        "torch_output_tensor": _clone_tensor_for_capture(torch_output),
        "f_linear_output_tensor": _clone_tensor_for_capture(f_linear_output),
        "dense_weight_stats": summarize_tensor(dense_weight),
        "dense_bias_stats": summarize_tensor(dense_bias),
    }


def first_nonfinite_module(trace_result):
    first = trace_result.get("first_nonfinite")
    return None if first is None else first["module"]
