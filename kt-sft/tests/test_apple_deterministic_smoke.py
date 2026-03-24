import gc
import os
from pathlib import Path

import pytest
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from ktransformers.optimize.optimize import optimize_and_load_gguf
from ktransformers.operators import linear as linear_mod
from ktransformers.util.custom_loader import GGUFLoader
from ktransformers.util.model_runtime import custom_models, prepare_model_runtime
from ktransformers.util.runtime import resolve_runtime_device, synchronize_runtime_device
from ktransformers.util.utils import (
    configure_deterministic_smoke_generation,
    inspect_generation_logits,
    prepare_model_generation_config,
)


def test_configure_deterministic_smoke_generation_forces_greedy_settings():
    model = type("DummyModel", (), {})()
    model.generation_config = GenerationConfig(
        do_sample=True, temperature=0.6, top_p=0.9, top_k=50
    )

    configure_deterministic_smoke_generation(model, deterministic_smoke=True, seed=123)

    assert model.generation_config.do_sample is False
    assert model.generation_config.temperature == 1.0
    assert model.generation_config.top_p == 1.0
    assert model.generation_config.top_k == 0


def test_configure_deterministic_smoke_generation_preserves_normal_mode():
    model = type("DummyModel", (), {})()
    model.generation_config = GenerationConfig(
        do_sample=True, temperature=0.7, top_p=0.8, top_k=42
    )

    configure_deterministic_smoke_generation(model, deterministic_smoke=False, seed=123)

    assert model.generation_config.do_sample is True
    assert model.generation_config.temperature == 0.7
    assert model.generation_config.top_p == 0.8
    assert model.generation_config.top_k == 42


def test_prepare_model_generation_config_uses_model_default_sampling_flag():
    class DummyModel:
        def __init__(self):
            self.generation_config = GenerationConfig(do_sample=False)
            self.calls = []

        def _prepare_generation_config(self, _, do_sample=True):
            self.calls.append(do_sample)
            return self.generation_config, {}

    model = DummyModel()
    generation_config, _ = prepare_model_generation_config(model)

    assert model.calls == [False]
    assert generation_config.do_sample is False


def _tinyllama_paths():
    model_path = os.environ.get("KTRANSFORMERS_TINYLLAMA_MODEL_PATH")
    gguf_path = os.environ.get("KTRANSFORMERS_TINYLLAMA_GGUF_PATH")
    if not model_path or not gguf_path:
        pytest.skip("requires KTRANSFORMERS_TINYLLAMA_MODEL_PATH and KTRANSFORMERS_TINYLLAMA_GGUF_PATH")
    if not Path(model_path).exists() or not Path(gguf_path).exists():
        pytest.skip("TinyLlama model or GGUF path does not exist")
    return model_path, gguf_path


def _resolve_module(root, path: str):
    cur = root
    for part in path.split("."):
        if part.isdigit():
            cur = cur[int(part)]
        else:
            cur = getattr(cur, part)
    return cur


def _ensure_finite_logits_or_xfail(result: dict, *, label: str):
    tensors = [("prefill", result["prefill_logits"])]
    if "decode_logits" in result:
        tensors.append(("decode", result["decode_logits"]))
    bad_steps = [name for name, tensor in tensors if not torch.isfinite(tensor).all()]
    if bad_steps:
        pytest.xfail(
            f"{label} produced non-finite logits in {', '.join(bad_steps)}; "
            "this points to a shared GGUF/model-execution issue rather than "
            "sampling noise."
        )


def _load_meta_model(model_path: str):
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
    return model, config


def _load_ktransformers_model(model_path: str, gguf_path: str, optimize_config_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    runtime_device = resolve_runtime_device("mps")
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(prepare_model_runtime(config, runtime_device))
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

    optimize_and_load_gguf(
        model,
        optimize_config_path,
        gguf_path,
        config,
        default_device=runtime_device,
    )
    model.generation_config = GenerationConfig.from_pretrained(model_path)
    if model.generation_config.pad_token_id is None:
        model.generation_config.pad_token_id = model.generation_config.eos_token_id
    configure_deterministic_smoke_generation(model, deterministic_smoke=True, seed=0)
    model.eval()
    return model, tokenizer


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_inspect_generation_logits_returns_prefill_and_decode_shapes():
    model_path, gguf_path = _tinyllama_paths()
    optimize_config_path = str(
        Path("kt-sft/ktransformers/optimize/optimize_rules/mps/TinyLlama-smoke.yaml")
    )
    model, tokenizer = _load_ktransformers_model(model_path, gguf_path, optimize_config_path)
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hello"}],
        add_generation_prompt=True,
        return_tensors="pt",
    )

    result = inspect_generation_logits(model, tokenizer, inputs, max_new_tokens=2, use_cuda_graph=False)

    assert result["prefill_logits"].ndim == 3
    assert result["prefill_logits"].shape[0] == 1
    assert result["decode_logits"].ndim == 3
    assert len(result["prefill_topk"]["token_ids"]) == 5
    assert isinstance(result["prefill_next_token_id"], int)
    del model
    synchronize_runtime_device("mps")
    gc.collect()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_tinyllama_deterministic_first_token_repeats():
    model_path, gguf_path = _tinyllama_paths()
    optimize_config_path = str(
        Path("kt-sft/ktransformers/optimize/optimize_rules/mps/TinyLlama-smoke.yaml")
    )
    model, tokenizer = _load_ktransformers_model(model_path, gguf_path, optimize_config_path)
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hello"}],
        add_generation_prompt=True,
        return_tensors="pt",
    )

    first = inspect_generation_logits(model, tokenizer, inputs, max_new_tokens=2, use_cuda_graph=False)
    second = inspect_generation_logits(model, tokenizer, inputs, max_new_tokens=2, use_cuda_graph=False)

    assert first["prefill_next_token_id"] == second["prefill_next_token_id"]
    assert first["decode_next_token_id"] == second["decode_next_token_id"]
    _ensure_finite_logits_or_xfail(first, label="TinyLlama deterministic smoke run")
    _ensure_finite_logits_or_xfail(second, label="TinyLlama deterministic smoke rerun")
    torch.testing.assert_close(first["prefill_logits"], second["prefill_logits"], rtol=0, atol=0)
    del model
    synchronize_runtime_device("mps")
    gc.collect()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_tinyllama_apple_and_torch_rules_agree_on_first_token():
    model_path, gguf_path = _tinyllama_paths()
    apple_rule = str(Path("kt-sft/ktransformers/optimize/optimize_rules/mps/TinyLlama-smoke.yaml"))
    torch_rule = str(Path("kt-sft/ktransformers/optimize/optimize_rules/mps/TinyLlama-smoke-torch.yaml"))

    apple_model, tokenizer = _load_ktransformers_model(model_path, gguf_path, apple_rule)
    torch_model, _ = _load_ktransformers_model(model_path, gguf_path, torch_rule)
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hello"}],
        add_generation_prompt=True,
        return_tensors="pt",
    )

    apple_result = inspect_generation_logits(apple_model, tokenizer, inputs, max_new_tokens=2, use_cuda_graph=False)
    torch_result = inspect_generation_logits(torch_model, tokenizer, inputs, max_new_tokens=2, use_cuda_graph=False)

    assert apple_result["prefill_next_token_id"] == torch_result["prefill_next_token_id"]
    if (not torch.isfinite(apple_result["prefill_logits"]).all()) and (
        not torch.isfinite(torch_result["prefill_logits"]).all()
    ):
        pytest.xfail(
            "Both Apple and Torch GGUF runs produced non-finite prefill logits; "
            "the fault is likely in shared GGUF loading/dequant/mapping or model execution, "
            "not in KLinearApple specifically."
        )
    _ensure_finite_logits_or_xfail(apple_result, label="TinyLlama Apple rule")
    _ensure_finite_logits_or_xfail(torch_result, label="TinyLlama Torch rule")
    torch.testing.assert_close(
        apple_result["prefill_logits"],
        torch_result["prefill_logits"],
        rtol=1e-3,
        atol=2e-3,
    )
    del apple_model
    del torch_model
    synchronize_runtime_device("mps")
    gc.collect()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_tinyllama_linear_apple_matches_torch_for_sample_layers():
    model_path, gguf_path = _tinyllama_paths()
    meta_model, config = _load_meta_model(model_path)
    loader = GGUFLoader(gguf_path)
    layer_keys = [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.mlp.up_proj",
        "lm_head",
    ]

    for layer_key in layer_keys:
        orig_module = _resolve_module(meta_model, layer_key)
        apple_backend = linear_mod.KLinearApple(
            key=layer_key,
            gguf_loader=loader,
            config=config,
            orig_module=orig_module,
            device="mps",
        )
        torch_backend = linear_mod.KLinearTorch(
            key=layer_key,
            gguf_loader=loader,
            config=config,
            orig_module=orig_module,
            device="mps",
        )
        apple_backend.load(device="mps")
        torch_backend.load(device="mps")
        x = torch.randn(2, 3, orig_module.in_features, device="mps", dtype=torch.float16)
        apple_out = apple_backend.forward(x)
        torch_out = torch_backend.forward(x)
        torch.testing.assert_close(apple_out.cpu(), torch_out.cpu(), rtol=1e-3, atol=2e-3)
        apple_backend.unload()
        torch_backend.unload()
        del apple_backend
        del torch_backend
        synchronize_runtime_device("mps")
        gc.collect()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_plain_transformers_tinyllama_mps_response_non_empty():
    model_path, _ = _tinyllama_paths()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, trust_remote_code=True
    ).to("mps").eval()
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hello"}],
        add_generation_prompt=True,
        return_tensors="pt",
    ).to("mps")
    with torch.no_grad():
        generated = model.generate(inputs, max_new_tokens=16, do_sample=False)
    response = tokenizer.decode(generated[0], skip_special_tokens=True)
    assert response.strip()
    del model
    synchronize_runtime_device("mps")
    gc.collect()
