import math

import pytest
import torch
from safetensors.torch import save_file

from ktransformers.util import fp8 as fp8_mod
from ktransformers.util.custom_loader import SafeTensorLoader as CustomSafeTensorLoader
from ktransformers.util.fp8 import (
    DEFAULT_FP8_BLOCK_SIZE,
    dequantize_fp8_weight,
    torch_weight_dequant,
)
from ktransformers.util.weight_loader import SafeTensorLoader as WeightSafeTensorLoader


pytestmark = pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn"),
    reason="requires torch float8 support",
)


def _make_fp8_weight_and_scale(rows, cols, block_size=DEFAULT_FP8_BLOCK_SIZE):
    weight = torch.linspace(-4.0, 4.0, steps=rows * cols, dtype=torch.float32)
    weight = weight.reshape(rows, cols).to(torch.float8_e4m3fn).contiguous()

    scale_rows = math.ceil(rows / block_size)
    scale_cols = math.ceil(cols / block_size)
    scale = torch.linspace(
        0.5,
        1.5,
        steps=scale_rows * scale_cols,
        dtype=torch.float32,
    ).reshape(scale_rows, scale_cols)
    return weight, scale.contiguous()


def _manual_reference(weight, scale, block_size=DEFAULT_FP8_BLOCK_SIZE):
    rows, cols = weight.shape
    expected = torch.empty((rows, cols), dtype=torch.get_default_dtype())
    for block_row in range(scale.size(0)):
        row_start = block_row * block_size
        row_end = min(row_start + block_size, rows)
        for block_col in range(scale.size(1)):
            col_start = block_col * block_size
            col_end = min(col_start + block_size, cols)
            expected[row_start:row_end, col_start:col_end] = (
                weight[row_start:row_end, col_start:col_end].to(torch.float32)
                * scale[block_row, block_col]
            )
    return expected.contiguous()


def _write_test_safetensors(tmp_path, weight_name, weight, scale):
    file_path = tmp_path / "model.safetensors"
    save_file(
        {
            weight_name: weight,
            weight_name[:-7] + ".weight_scale_inv": scale,
        },
        str(file_path),
    )
    return file_path


def test_torch_weight_dequant_matches_reference_on_aligned_blocks():
    weight, scale = _make_fp8_weight_and_scale(256, 256)
    actual = torch_weight_dequant(weight, scale)
    expected = _manual_reference(weight, scale)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.is_contiguous()


def test_torch_weight_dequant_matches_reference_on_ragged_blocks():
    weight, scale = _make_fp8_weight_and_scale(192, 160)
    actual = torch_weight_dequant(weight, scale)
    expected = _manual_reference(weight, scale)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_torch_weight_dequant_rejects_malformed_scale_shape():
    weight, _ = _make_fp8_weight_and_scale(256, 256)
    bad_scale = torch.ones((1, 1), dtype=torch.float32)

    with pytest.raises(ValueError, match="weight_scale_inv shape mismatch"):
        torch_weight_dequant(weight, bad_scale)


def test_weight_loader_dequantizes_without_triton_on_cpu(tmp_path, monkeypatch):
    def fail_if_called():
        raise AssertionError("CPU fallback should not probe Triton FP8 ops")

    monkeypatch.setattr(fp8_mod, "get_triton_fp8_ops", fail_if_called)

    weight_name = "model.layers.0.mlp.down_proj.weight"
    weight, scale = _make_fp8_weight_and_scale(192, 160)
    _write_test_safetensors(tmp_path, weight_name, weight, scale)

    loader = WeightSafeTensorLoader(str(tmp_path))
    actual = loader.load_dequantized_tensor(weight_name, device="cpu")
    loader.close_all_handles()

    expected = _manual_reference(weight, scale)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_custom_loader_dequantizes_without_triton_on_cpu(tmp_path, monkeypatch):
    def fail_if_called():
        raise AssertionError("CPU fallback should not probe Triton FP8 ops")

    monkeypatch.setattr(fp8_mod, "get_triton_fp8_ops", fail_if_called)

    weight_name = "model.layers.0.mlp.down_proj.weight"
    weight, scale = _make_fp8_weight_and_scale(256, 256)
    _write_test_safetensors(tmp_path, weight_name, weight, scale)

    loader = CustomSafeTensorLoader(str(tmp_path))
    actual = loader.load_dequantized_tensor(weight_name, device="cpu")
    loader.close_all_handles()

    expected = _manual_reference(weight, scale)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_dequantize_fp8_weight_matches_triton_when_available():
    triton_ops = fp8_mod.get_triton_fp8_ops()
    if triton_ops is None or not torch.cuda.is_available():
        pytest.skip("requires CUDA and Triton FP8 ops")

    _, _, weight_dequant = triton_ops
    weight, scale = _make_fp8_weight_and_scale(256, 256)

    actual = dequantize_fp8_weight(weight, scale, device="cuda")
    expected = weight_dequant(weight.cuda(), scale.cuda()).cpu()
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-5)


def test_mps_loader_returns_dequantized_tensor_without_triton(tmp_path, monkeypatch):
    if not torch.backends.mps.is_available():
        pytest.skip("requires MPS")

    def fail_if_called():
        raise AssertionError("MPS fallback should not probe Triton FP8 ops")

    monkeypatch.setattr(fp8_mod, "get_triton_fp8_ops", fail_if_called)

    weight_name = "model.layers.0.mlp.down_proj.weight"
    weight, scale = _make_fp8_weight_and_scale(192, 160)
    _write_test_safetensors(tmp_path, weight_name, weight, scale)

    loader = WeightSafeTensorLoader(str(tmp_path))
    actual = loader.load_dequantized_tensor(weight_name, device="mps")
    loader.close_all_handles()

    expected = _manual_reference(weight, scale)
    assert actual.device.type == "mps"
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def test_custom_loader_returns_dequantized_tensor_without_triton_on_mps(tmp_path, monkeypatch):
    if not torch.backends.mps.is_available():
        pytest.skip("requires MPS")

    def fail_if_called():
        raise AssertionError("MPS fallback should not probe Triton FP8 ops")

    monkeypatch.setattr(fp8_mod, "get_triton_fp8_ops", fail_if_called)

    weight_name = "model.layers.0.mlp.down_proj.weight"
    weight, scale = _make_fp8_weight_and_scale(256, 256)
    _write_test_safetensors(tmp_path, weight_name, weight, scale)

    loader = CustomSafeTensorLoader(str(tmp_path))
    actual = loader.load_dequantized_tensor(weight_name, device="mps")
    loader.close_all_handles()

    expected = _manual_reference(weight, scale)
    assert actual.device.type == "mps"
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
