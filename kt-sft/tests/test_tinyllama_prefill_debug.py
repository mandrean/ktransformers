import gc
import os
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from ktransformers.util.model_runtime import custom_models, prepare_model_runtime
from ktransformers.util.prefill_debug import (
    DEFAULT_TINYLLAMA_LOADER_KEYS,
    DEFAULT_TINYLLAMA_TRACE_MODULES,
    build_ktransformers_debug_model,
    cleanup_model,
    first_nonfinite_module,
    inspect_backend_weight,
    inspect_llama_qk_remap,
    inspect_loader_tensor,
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

    first = trace_ktransformers_prefill(model, inputs, module_names=DEFAULT_TINYLLAMA_TRACE_MODULES)
    second = trace_ktransformers_prefill(model, inputs, module_names=DEFAULT_TINYLLAMA_TRACE_MODULES)

    assert first_nonfinite_module(first) == first_nonfinite_module(second)
    if first_nonfinite_module(first) is None:
        assert first["prefill_logits_stats"]["isfinite"] is True
        assert second["prefill_logits_stats"]["isfinite"] is True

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

    apple_trace = trace_ktransformers_prefill(apple_model, inputs, module_names=DEFAULT_TINYLLAMA_TRACE_MODULES)
    torch_trace = trace_ktransformers_prefill(torch_model, inputs, module_names=DEFAULT_TINYLLAMA_TRACE_MODULES)
    apple_first = first_nonfinite_module(apple_trace)
    torch_first = first_nonfinite_module(torch_trace)

    if apple_first is None or torch_first is None:
        assert apple_trace["prefill_logits_stats"]["isfinite"] == torch_trace["prefill_logits_stats"]["isfinite"]
    else:
        assert apple_first == torch_first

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
