import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from ktransformers.operators import experts as experts_mod
from ktransformers.operators import linear as linear_mod
from ktransformers.util import apple_accel
from ktransformers.util import fp8 as fp8_mod
from ktransformers.util.custom_loader import SafeTensorLoader as CustomSafeTensorLoader


pytestmark = pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn"),
    reason="requires torch float8 support",
)


def _make_fp8_weight_and_scale(rows, cols, block_size=fp8_mod.DEFAULT_FP8_BLOCK_SIZE):
    weight = torch.linspace(-3.0, 3.0, steps=rows * cols, dtype=torch.float32)
    weight = weight.reshape(rows, cols).to(torch.float8_e4m3fn).contiguous()
    scale = torch.linspace(
        0.25,
        1.25,
        steps=math.ceil(rows / block_size) * math.ceil(cols / block_size),
        dtype=torch.float32,
    ).reshape(math.ceil(rows / block_size), math.ceil(cols / block_size))
    return weight, scale.contiguous()


def _mps_available():
    return torch.backends.mps.is_available()


def _clone_linear_weights(module: nn.Linear):
    weight = nn.Parameter(module.weight.detach().clone())
    bias = nn.Parameter(module.bias.detach().clone()) if module.bias is not None else None
    return (weight, bias) if bias is not None else weight


def test_mlx_weight_dequant_matches_torch_reference():
    if not apple_accel.mlx_is_available():
        pytest.skip("requires MLX")

    weight, scale = _make_fp8_weight_and_scale(256, 256)
    actual = fp8_mod.mlx_weight_dequant(weight, scale)
    expected = fp8_mod.torch_weight_dequant(weight, scale)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_dequantize_fp8_weight_falls_back_when_mlx_is_unavailable(monkeypatch):
    weight, scale = _make_fp8_weight_and_scale(192, 160)

    monkeypatch.setattr(fp8_mod, "mlx_is_available", lambda: False)
    monkeypatch.setattr(
        fp8_mod,
        "mlx_weight_dequant",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("MLX path should not run")),
    )

    actual = fp8_mod.dequantize_fp8_weight(weight, scale, device="cpu")
    expected = fp8_mod.torch_weight_dequant(weight, scale)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_klinear_apple_matches_klinear_torch_on_mps():
    if not _mps_available():
        pytest.skip("requires MPS")

    orig_module = nn.Linear(8, 6, bias=False)
    config = SimpleNamespace()
    apple_backend = linear_mod.KLinearApple(
        key="model.layers.0.mlp.up_proj",
        gguf_loader=object(),
        config=config,
        orig_module=orig_module,
        device="mps",
    )
    torch_backend = linear_mod.KLinearTorch(
        key="model.layers.0.mlp.up_proj",
        gguf_loader=object(),
        config=config,
        orig_module=orig_module,
        device="mps",
    )

    apple_backend.load(w=_clone_linear_weights(orig_module), device="mps")
    torch_backend.load(w=_clone_linear_weights(orig_module), device="mps")

    x = torch.randn(4, 3, 8, device="mps", dtype=torch.float16)
    apple_out = apple_backend.forward(x)
    torch_out = torch_backend.forward(x)
    torch.testing.assert_close(apple_out.cpu(), torch_out.cpu(), rtol=5e-3, atol=5e-3)


def test_klinear_apple_loads_fp8_safetensor_weights_on_mps(tmp_path):
    if not _mps_available():
        pytest.skip("requires MPS")

    weight_name = "model.layers.0.mlp.down_proj.weight"
    weight, scale = _make_fp8_weight_and_scale(6, 8)
    file_path = tmp_path / "linear.safetensors"
    save_file(
        {
            weight_name: weight,
            "model.layers.0.mlp.down_proj.weight_scale_inv": scale,
        },
        str(file_path),
    )

    loader = CustomSafeTensorLoader(str(tmp_path))
    orig_module = nn.Linear(8, 6, bias=False)
    backend = linear_mod.KLinearApple(
        key="model.layers.0.mlp.down_proj",
        gguf_loader=loader,
        config=SimpleNamespace(),
        orig_module=orig_module,
        device="mps",
    )
    backend.load(device="mps")

    x = torch.randn(3, 8, device="mps", dtype=torch.float16)
    actual = backend.forward(x)
    expected_weight = fp8_mod.torch_weight_dequant(weight, scale).to("mps", dtype=torch.float16)
    expected = torch.nn.functional.linear(x, expected_weight)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=1e-3, atol=1e-3)
    loader.close_all_handles()


def test_kexperts_apple_matches_kexperts_mps_on_mps():
    if not _mps_available():
        pytest.skip("requires MPS")

    expert_num = 4
    hidden_size = 8
    intermediate_size = 12
    config = SimpleNamespace(
        hidden_act="silu",
        hidden_size=hidden_size,
        moe_intermediate_size=intermediate_size,
        num_experts_per_tok=2,
    )
    orig_module = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(expert_num)])

    gate = torch.randn(expert_num, intermediate_size, hidden_size, dtype=torch.float16)
    up = torch.randn(expert_num, intermediate_size, hidden_size, dtype=torch.float16)
    down = torch.randn(expert_num, hidden_size, intermediate_size, dtype=torch.float16)
    weights = {"gate": gate, "up": up, "down": down}

    apple_backend = experts_mod.KExpertsApple(
        key="model.layers.0.mlp.experts",
        gguf_loader=object(),
        config=config,
        n_routed_experts=expert_num,
        orig_module=orig_module,
        device="mps",
        out_device="mps",
    )
    mps_backend = experts_mod.KExpertsMPS(
        key="model.layers.0.mlp.experts",
        gguf_loader=object(),
        config=config,
        n_routed_experts=expert_num,
        orig_module=orig_module,
        device="mps",
        out_device="mps",
    )

    apple_backend.load(w=weights, device="mps")
    mps_backend.load(w=weights, device="mps")

    hidden_states = torch.randn(16, hidden_size, device="mps", dtype=torch.float16)
    selected_experts = torch.randint(0, expert_num, (16, 2), device="mps", dtype=torch.int64)
    routing_weights = torch.softmax(torch.randn(16, 2, device="mps", dtype=torch.float16), dim=-1)

    actual = apple_backend.forward(hidden_states, selected_experts, routing_weights)
    expected = mps_backend.forward(hidden_states, selected_experts, routing_weights)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=2e-3, atol=2e-3)


def test_mps_optimize_rules_use_apple_backends():
    rule_dir = Path("kt-sft/ktransformers/optimize/optimize_rules/mps")
    no_expert_rules = {
        "Internlm2_5-7b-Chat-1m.yaml",
        "TinyLlama-smoke.yaml",
    }
    for rule_file in sorted(rule_dir.glob("*.yaml")):
        content = rule_file.read_text()
        if rule_file.name.endswith("-torch.yaml"):
            assert "KLinearTorch" in content
            continue
        assert "KLinearApple" in content
        if rule_file.name not in no_expert_rules:
            assert "KExpertsApple" in content
