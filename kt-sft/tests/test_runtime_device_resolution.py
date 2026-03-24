from ktransformers.util.model_runtime import resolve_default_optimize_rule
from ktransformers.util.runtime import (
    device_supports_cuda_graph,
    normalize_torch_device,
    resolve_runtime_device,
)


def test_auto_device_prefers_mps(monkeypatch):
    monkeypatch.setattr("ktransformers.util.runtime.mps_is_available", lambda: True)
    monkeypatch.setattr("ktransformers.util.runtime.xpu_is_available", lambda: True)
    assert resolve_runtime_device("auto") == "mps"


def test_auto_device_prefers_xpu_when_mps_is_missing(monkeypatch):
    monkeypatch.setattr("ktransformers.util.runtime.mps_is_available", lambda: False)
    monkeypatch.setattr("ktransformers.util.runtime.xpu_is_available", lambda: True)
    assert resolve_runtime_device("auto") == "xpu"


def test_auto_device_falls_back_to_cuda(monkeypatch):
    monkeypatch.setattr("ktransformers.util.runtime.mps_is_available", lambda: False)
    monkeypatch.setattr("ktransformers.util.runtime.xpu_is_available", lambda: False)
    assert resolve_runtime_device("auto") == "cuda"


def test_cuda_graph_support_is_cuda_only():
    assert device_supports_cuda_graph("cuda")
    assert device_supports_cuda_graph("cuda:1")
    assert not device_supports_cuda_graph("mps")
    assert not device_supports_cuda_graph("xpu")


def test_normalize_torch_device_only_expands_indexed_backends():
    assert normalize_torch_device("cuda") == "cuda:0"
    assert normalize_torch_device("xpu") == "xpu:0"
    assert normalize_torch_device("mps") == "mps"


def test_resolve_default_optimize_rule_uses_mps_variants():
    assert resolve_default_optimize_rule("DeepseekV2ForCausalLM", "mps").endswith(
        "optimize_rules/mps/DeepSeek-V2-Chat.yaml"
    )
    assert resolve_default_optimize_rule("DeepseekV3ForCausalLM", "mps").endswith(
        "optimize_rules/mps/DeepSeek-V3-Chat.yaml"
    )
    assert resolve_default_optimize_rule("Qwen2MoeForCausalLM", "mps").endswith(
        "optimize_rules/mps/Qwen2-57B-A14B-Instruct.yaml"
    )
    assert resolve_default_optimize_rule("LlamaForCausalLM", "mps").endswith(
        "optimize_rules/mps/Internlm2_5-7b-Chat-1m.yaml"
    )
    assert resolve_default_optimize_rule("MixtralForCausalLM", "mps").endswith(
        "optimize_rules/mps/Mixtral.yaml"
    )
