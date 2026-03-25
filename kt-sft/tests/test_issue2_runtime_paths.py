from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ktransformers.operators import attention as attention_mod
from ktransformers.operators import experts as experts_mod
from ktransformers.util.model_runtime import resolve_default_serve_optimize_rule


class FakeExpertsBackend:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.device = kwargs["device"]
        FakeExpertsBackend.instances.append(self)

    def load(self, *args, **kwargs):
        return None

    def unload(self):
        return None


def test_ktransformers_experts_uses_keyword_wiring(monkeypatch):
    FakeExpertsBackend.instances.clear()
    monkeypatch.setitem(experts_mod.EXPERTS_MAP, "KExpertsMPS", FakeExpertsBackend)

    orig_module = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])
    experts_mod.KTransformersExperts(
        key="model.layers.0.mlp.experts",
        gguf_loader=object(),
        config=SimpleNamespace(),
        orig_module=orig_module,
        prefill_device="mps",
        prefill_op="KExpertsMPS",
        generate_device="mps",
        generate_op="KExpertsMPS",
        out_device="mps",
    )

    generate_backend, prefill_backend = FakeExpertsBackend.instances
    assert generate_backend.kwargs["n_routed_experts"] == 2
    assert generate_backend.kwargs["orig_module"] is orig_module
    assert generate_backend.kwargs["device"] == "mps"
    assert generate_backend.kwargs["out_device"] == "mps"
    assert prefill_backend.kwargs["n_routed_experts"] == 2
    assert prefill_backend.kwargs["orig_module"] is orig_module


def test_ktransformers_experts_v2_uses_keyword_wiring(monkeypatch):
    FakeExpertsBackend.instances.clear()
    monkeypatch.setitem(experts_mod.EXPERTS_MAP, "KExpertsMPS", FakeExpertsBackend)

    orig_module = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])
    experts_mod.KTransformersExpertsV2(
        key="model.layers.0.mlp.experts",
        gguf_loader=object(),
        config=SimpleNamespace(),
        orig_module=orig_module,
        prefill_device="mps",
        prefill_op="KExpertsMPS",
        generate_device="mps",
        generate_op="KExpertsMPS",
        out_device="mps",
    )

    generate_backend, prefill_backend = FakeExpertsBackend.instances
    assert generate_backend.kwargs["n_routed_experts"] == 2
    assert prefill_backend.kwargs["n_routed_experts"] == 2
    assert generate_backend.kwargs["orig_module"] is orig_module
    assert prefill_backend.kwargs["orig_module"] is orig_module


def test_attention_forward_uses_active_tensor_device(monkeypatch):
    attn = object.__new__(attention_mod.KDeepseekV2Attention)
    attn.forward_xpu = lambda *args, **kwargs: "xpu"
    attn.forward_windows = lambda *args, **kwargs: "fallback"
    attn.forward_linux_triton = lambda *args, **kwargs: "triton"
    attn.forward_linux_flashinfer = lambda *args, **kwargs: "flashinfer"

    monkeypatch.setattr(attention_mod, "get_compute_capability", lambda: 9)
    monkeypatch.setattr(attention_mod, "flashinfer_enabled", False)
    monkeypatch.setattr(attention_mod.device_manager, "gpu_vendor", attention_mod.GPUVendor.NVIDIA)

    mps_hidden_states = SimpleNamespace(device=SimpleNamespace(type="mps"))
    xpu_hidden_states = SimpleNamespace(device=SimpleNamespace(type="xpu"))
    cuda_hidden_states = SimpleNamespace(device=SimpleNamespace(type="cuda"))

    assert attn.forward(mps_hidden_states) == "fallback"
    assert attn.forward(xpu_hidden_states) == "xpu"
    assert attn.forward(cuda_hidden_states) == "triton"


def test_balance_serve_resolves_mps_serve_rules():
    assert resolve_default_serve_optimize_rule("DeepseekV2ForCausalLM", "mps").endswith(
        "optimize_rules/mps/DeepSeek-V2-Chat-serve.yaml"
    )
    assert resolve_default_serve_optimize_rule("DeepseekV3ForCausalLM", "mps").endswith(
        "optimize_rules/mps/DeepSeek-V3-Chat-serve.yaml"
    )
    assert resolve_default_serve_optimize_rule("Qwen2MoeForCausalLM", "mps").endswith(
        "optimize_rules/mps/Qwen2-serve.yaml"
    )
    assert resolve_default_serve_optimize_rule("Qwen3MoeForCausalLM", "mps").endswith(
        "optimize_rules/mps/Qwen3Moe-serve.yaml"
    )
