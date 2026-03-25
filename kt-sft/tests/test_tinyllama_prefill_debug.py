import gc
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig

from ktransformers.local_chat import run_local_chat_prompt
from ktransformers.models.modeling_llama import LlamaRotaryEmbedding
from ktransformers.optimize.optimize import materialize_meta_runtime_buffers
from ktransformers.util.embedding_runtime import embed_model_input_ids
from ktransformers.util.model_runtime import custom_models, prepare_model_runtime
from ktransformers.util.prefill_debug import (
    DEFAULT_TINYLLAMA_ATTENTION_MODULES,
    DEFAULT_TINYLLAMA_LOADER_KEYS,
    DEFAULT_TINYLLAMA_TRACE_MODULES,
    build_ktransformers_debug_model,
    cleanup_model,
    first_nonfinite_module,
    inspect_backend_weight,
    inspect_linear_runtime,
    inspect_llama_qk_remap,
    inspect_loader_tensor,
    replay_linear_with_captured_input,
    resolve_module,
    trace_ktransformers_prefill,
)
from ktransformers.util.runtime import synchronize_runtime_device


def _tinyllama_paths():
    model_path = os.environ.get("KTRANSFORMERS_TINYLLAMA_MODEL_PATH")
    gguf_path = os.environ.get("KTRANSFORMERS_TINYLLAMA_GGUF_PATH")
    if not model_path or not gguf_path:
        pytest.skip("requires KTRANSFORMERS_TINYLLAMA_MODEL_PATH and KTRANSFORMERS_TINYLLAMA_GGUF_PATH")
    if not Path(model_path).exists() or not Path(gguf_path).exists():
        pytest.skip("TinyLlama model or GGUF path does not exist")
    return model_path, gguf_path


def _build_meta_model(model_path: str):
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(prepare_model_runtime(config, "mps"))
    try:
        with torch.device("meta"):
            if config.architectures[0] in custom_models:
                model = custom_models[config.architectures[0]](config)
            else:
                model = AutoModelForCausalLM.from_config(
                    config, trust_remote_code=True, attn_implementation="eager"
                )
    finally:
        torch.set_default_dtype(old_dtype)
    return model


class _RotaryModuleHolder(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.rotary = LlamaRotaryEmbedding(config=config, device="meta")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_tinyllama_prefill_trace_is_reproducible():
    model_path, gguf_path = _tinyllama_paths()
    rule_path = "kt-sft/ktransformers/optimize/optimize_rules/mps/TinyLlama-smoke.yaml"
    model, tokenizer, _ = build_ktransformers_debug_model(
        model_path=model_path,
        model_config_path=model_path,
        gguf_path=gguf_path,
        optimize_config_path=rule_path,
        device="mps",
        seed=0,
    )
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hello"}],
        add_generation_prompt=True,
        return_tensors="pt",
    )

    first = trace_ktransformers_prefill(
        model,
        inputs,
        module_names=DEFAULT_TINYLLAMA_TRACE_MODULES,
        attention_module_names=DEFAULT_TINYLLAMA_ATTENTION_MODULES,
        capture_tensors_for_modules=["model.layers.0.self_attn.o_proj"],
    )
    second = trace_ktransformers_prefill(
        model,
        inputs,
        module_names=DEFAULT_TINYLLAMA_TRACE_MODULES,
        attention_module_names=DEFAULT_TINYLLAMA_ATTENTION_MODULES,
        capture_tensors_for_modules=["model.layers.0.self_attn.o_proj"],
    )

    assert first_nonfinite_module(first) == first_nonfinite_module(second)
    assert (
        None if first.get("first_nonfinite_attention_stage") is None else first["first_nonfinite_attention_stage"]["stage"]
    ) == (
        None if second.get("first_nonfinite_attention_stage") is None else second["first_nonfinite_attention_stage"]["stage"]
    )
    assert "model.layers.0.self_attn.o_proj" in first["captured_tensors"]
    o_proj_trace = first["module_traces"]["model.layers.0.self_attn.o_proj"][0]
    assert "input_stats" in o_proj_trace
    assert "linear_state" in o_proj_trace
    assert o_proj_trace["linear_state"]["selected_backend"] is not None
    assert first["prefill_logits_stats"]["isfinite"] is True
    assert second["prefill_logits_stats"]["isfinite"] is True
    assert first.get("first_nonfinite_attention_stage") is None
    assert o_proj_trace["input_stats"]["isfinite"] is True

    cleanup_model(model, "mps")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_tinyllama_prefill_first_nonfinite_matches_across_rules():
    model_path, gguf_path = _tinyllama_paths()
    apple_rule = "kt-sft/ktransformers/optimize/optimize_rules/mps/TinyLlama-smoke.yaml"
    torch_rule = "kt-sft/ktransformers/optimize/optimize_rules/mps/TinyLlama-smoke-torch.yaml"

    apple_model, tokenizer, _ = build_ktransformers_debug_model(
        model_path=model_path,
        model_config_path=model_path,
        gguf_path=gguf_path,
        optimize_config_path=apple_rule,
        device="mps",
        seed=0,
    )
    torch_model, _, _ = build_ktransformers_debug_model(
        model_path=model_path,
        model_config_path=model_path,
        gguf_path=gguf_path,
        optimize_config_path=torch_rule,
        device="mps",
        seed=0,
    )
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hello"}],
        add_generation_prompt=True,
        return_tensors="pt",
    )

    apple_trace = trace_ktransformers_prefill(
        apple_model,
        inputs,
        module_names=DEFAULT_TINYLLAMA_TRACE_MODULES,
        attention_module_names=DEFAULT_TINYLLAMA_ATTENTION_MODULES,
        capture_tensors_for_modules=["model.layers.0.self_attn.o_proj"],
    )
    torch_trace = trace_ktransformers_prefill(
        torch_model,
        inputs,
        module_names=DEFAULT_TINYLLAMA_TRACE_MODULES,
        attention_module_names=DEFAULT_TINYLLAMA_ATTENTION_MODULES,
        capture_tensors_for_modules=["model.layers.0.self_attn.o_proj"],
    )
    apple_first = first_nonfinite_module(apple_trace)
    torch_first = first_nonfinite_module(torch_trace)
    apple_attention_first = apple_trace.get("first_nonfinite_attention_stage")
    torch_attention_first = torch_trace.get("first_nonfinite_attention_stage")

    assert apple_first is None
    assert torch_first is None
    assert apple_trace["prefill_logits_stats"]["isfinite"] is True
    assert torch_trace["prefill_logits_stats"]["isfinite"] is True
    assert apple_attention_first is None
    assert torch_attention_first is None

    cleanup_model(apple_model, "mps")
    cleanup_model(torch_model, "mps")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_tinyllama_loader_diagnostics_are_finite_and_shapes_match():
    model_path, gguf_path = _tinyllama_paths()
    rule_path = "kt-sft/ktransformers/optimize/optimize_rules/mps/TinyLlama-smoke.yaml"
    model, _, loader = build_ktransformers_debug_model(
        model_path=model_path,
        model_config_path=model_path,
        gguf_path=gguf_path,
        optimize_config_path=rule_path,
        device="mps",
        seed=0,
    )
    meta_model = _build_meta_model(model_path)

    for key in DEFAULT_TINYLLAMA_LOADER_KEYS:
        info = inspect_loader_tensor(loader, key, device="cpu")
        module_path = key[: -len(".weight")]
        expected_shape = list(resolve_module(meta_model, module_path).weight.shape)
        assert info["stats"]["isfinite"] is True
        assert info["stats"]["shape"] == expected_shape

    for key in [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
    ]:
        info = inspect_llama_qk_remap(loader, key, device="cpu")
        assert info["before_remap"]["isfinite"] is True
        assert info["after_remap"]["isfinite"] is True
        assert info["before_remap"]["shape"] == info["after_remap"]["shape"]

    backend = inspect_backend_weight(model, "model.layers.0.self_attn.q_proj")
    assert backend["generate_weight"]["has_tensor"] is True
    assert backend["generate_weight"]["isfinite"] is True

    del meta_model
    cleanup_model(model, "mps")
    synchronize_runtime_device("mps")
    gc.collect()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_tinyllama_o_proj_replay_classifies_failure_location():
    model_path, gguf_path = _tinyllama_paths()
    rule_path = "kt-sft/ktransformers/optimize/optimize_rules/mps/TinyLlama-smoke.yaml"
    model, tokenizer, _ = build_ktransformers_debug_model(
        model_path=model_path,
        model_config_path=model_path,
        gguf_path=gguf_path,
        optimize_config_path=rule_path,
        device="mps",
        seed=0,
    )
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hello"}],
        add_generation_prompt=True,
        return_tensors="pt",
    )

    trace = trace_ktransformers_prefill(
        model,
        inputs,
        module_names=DEFAULT_TINYLLAMA_TRACE_MODULES,
        attention_module_names=DEFAULT_TINYLLAMA_ATTENTION_MODULES,
        capture_tensors_for_modules=["model.layers.0.self_attn.o_proj"],
    )
    captured = trace["captured_tensors"]["model.layers.0.self_attn.o_proj"]
    replay = replay_linear_with_captured_input(
        model,
        "model.layers.0.self_attn.o_proj",
        captured["input"],
        input_device=captured["input_device"],
    )
    runtime = inspect_linear_runtime(model, "model.layers.0.self_attn.o_proj", captured["input"].to("mps"))

    assert runtime["runtime"] is not None
    assert runtime["runtime"]["selected_backend"] is not None
    assert replay["input_stats"]["has_tensor"] is True
    assert replay["active_output"]["has_tensor"] is True
    assert replay["torch_output"]["has_tensor"] is True
    assert replay["f_linear_output"]["has_tensor"] is True
    assert replay["input_stats"]["isfinite"] is True
    assert replay["active_output"]["isfinite"] is True
    assert replay["torch_output"]["isfinite"] is True
    assert replay["f_linear_output"]["isfinite"] is True
    torch.testing.assert_close(
        replay["active_output_tensor"],
        replay["torch_output_tensor"],
        rtol=1e-3,
        atol=2e-3,
    )

    cleanup_model(model, "mps")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_tinyllama_rotary_runtime_buffers_are_materialized():
    model_path, gguf_path = _tinyllama_paths()
    rule_path = "kt-sft/ktransformers/optimize/optimize_rules/mps/TinyLlama-smoke.yaml"
    model, _, _ = build_ktransformers_debug_model(
        model_path=model_path,
        model_config_path=model_path,
        gguf_path=gguf_path,
        optimize_config_path=rule_path,
        device="mps",
        seed=0,
    )
    rotary = resolve_module(model, "model.layers.0.self_attn.rotary_emb")

    assert rotary.inv_freq.is_meta is False
    assert rotary.inv_freq.device.type == "mps"
    if hasattr(rotary, "original_inv_freq") and isinstance(rotary.original_inv_freq, torch.Tensor):
        assert rotary.original_inv_freq.is_meta is False
        assert rotary.original_inv_freq.device.type == "mps"

    cleanup_model(model, "mps")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_tinyllama_rotary_outputs_are_finite():
    model_path, gguf_path = _tinyllama_paths()
    rule_path = "kt-sft/ktransformers/optimize/optimize_rules/mps/TinyLlama-smoke.yaml"
    model, tokenizer, _ = build_ktransformers_debug_model(
        model_path=model_path,
        model_config_path=model_path,
        gguf_path=gguf_path,
        optimize_config_path=rule_path,
        device="mps",
        seed=0,
    )
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hello"}],
        add_generation_prompt=True,
        return_tensors="pt",
    ).to("mps")

    layer = resolve_module(model, "model.layers.0")
    attn = layer.self_attn
    cache_position = torch.arange(inputs.shape[1], device="mps", dtype=torch.int32)
    position_ids = cache_position.unsqueeze(0)
    inputs_embeds = embed_model_input_ids(model, inputs, output_device="mps")
    hidden_states = layer.input_layernorm(inputs_embeds)
    query_states = attn.q_proj(hidden_states).view(1, inputs.shape[1], attn.num_heads, attn.head_dim).transpose(1, 2)
    key_states = attn.k_proj(hidden_states).view(1, inputs.shape[1], attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
    value_states = attn.v_proj(hidden_states).view(1, inputs.shape[1], attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
    cos, sin = attn.rotary_emb(value_states, position_ids)

    assert torch.isfinite(cos).all()
    assert torch.isfinite(sin).all()
    assert torch.isfinite(query_states).all()
    assert torch.isfinite(key_states).all()

    cleanup_model(model, "mps")


def test_materialize_meta_runtime_buffers_rebuilds_llama_rotary_on_target_device():
    config = LlamaConfig(
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
    )
    holder = _RotaryModuleHolder(config)
    loader = SimpleNamespace(
        tensor_device_map={"rotary": {"generate_device": "cpu"}}
    )

    assert holder.rotary.inv_freq.is_meta is True

    materialize_meta_runtime_buffers(holder, loader, default_device="cpu")

    assert holder.rotary.inv_freq.is_meta is False
    assert holder.rotary.inv_freq.device.type == "cpu"
    if hasattr(holder.rotary, "original_inv_freq") and isinstance(holder.rotary.original_inv_freq, torch.Tensor):
        assert holder.rotary.original_inv_freq.is_meta is False
        assert holder.rotary.original_inv_freq.device.type == "cpu"


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_tinyllama_local_chat_prompt_returns_sane_text():
    model_path, gguf_path = _tinyllama_paths()
    rule_path = "kt-sft/ktransformers/optimize/optimize_rules/mps/TinyLlama-smoke.yaml"
    model, tokenizer, _ = build_ktransformers_debug_model(
        model_path=model_path,
        model_config_path=model_path,
        gguf_path=gguf_path,
        optimize_config_path=rule_path,
        device="mps",
        seed=0,
    )

    response = run_local_chat_prompt(
        model,
        tokenizer,
        model.config,
        "hello",
        runtime_device="mps",
        max_new_tokens=16,
        use_cuda_graph=False,
        mode="normal",
        force_think=False,
        chunk_size=8192,
        capture_text=True,
    )

    assert response.strip()
    assert "<unk>" not in response
    assert re.search(r"[A-Za-z]", response) is not None

    cleanup_model(model, "mps")
