from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ktransformers.util.custom_gguf import (
    GGML_BLOCK_SIZES,
    GGML_TYPES,
    dequantize_iq4_xs,
    dequantize_q4_k,
    dequantize_q8_0,
)


QK = 256
LINEAR_INPUT_SIZE = 256
LINEAR_OUTPUT_SIZE = 8
LINEAR_QLEN = 4
MOE_EXPERTS = 4
MOE_HIDDEN_SIZE = 256
MOE_INTERMEDIATE_SIZE = 256
MOE_ROUTED_EXPERTS = 2
MOE_QLEN = 4


@dataclass(frozen=True)
class LinearFixture:
    quant_name: str
    proj_type: int
    hidden_type: int
    stride: int
    group_max_len: int
    packed_weight: torch.Tensor
    input_tensor: torch.Tensor
    expected_output: torch.Tensor


@dataclass(frozen=True)
class MoeFixture:
    quant_name: str
    gate_type: int
    up_type: int
    down_type: int
    hidden_type: int
    stride: int
    group_min_len: int
    group_max_len: int
    gate_proj: torch.Tensor
    up_proj: torch.Tensor
    down_proj: torch.Tensor
    expert_ids: torch.Tensor
    expert_weights: torch.Tensor
    input_tensor: torch.Tensor
    expected_output: torch.Tensor


def build_linear_fixture(quant_name: str) -> LinearFixture:
    packed = _packed_matrix(quant_name, LINEAR_OUTPUT_SIZE, LINEAR_INPUT_SIZE, seed=17)
    weight = _dequantized_matrix(quant_name, packed, LINEAR_OUTPUT_SIZE, LINEAR_INPUT_SIZE)
    input_tensor = _input_tensor(LINEAR_QLEN, LINEAR_INPUT_SIZE, seed=11)
    quantized_input = _quantized_q8_reference(input_tensor)
    expected = quantized_input @ weight.T
    return LinearFixture(
        quant_name=quant_name,
        proj_type=GGML_TYPES[quant_name],
        hidden_type=GGML_TYPES["F32"],
        stride=LINEAR_OUTPUT_SIZE,
        group_max_len=LINEAR_QLEN,
        packed_weight=torch.from_numpy(np.frombuffer(packed, dtype=np.uint8).copy()),
        input_tensor=torch.from_numpy(input_tensor.copy()),
        expected_output=torch.from_numpy(expected.copy()),
    )


def build_moe_fixture(quant_name: str) -> MoeFixture:
    gate_packed = _packed_matrix(
        quant_name,
        MOE_EXPERTS * MOE_INTERMEDIATE_SIZE,
        MOE_HIDDEN_SIZE,
        seed=101,
    )
    up_packed = _packed_matrix(
        quant_name,
        MOE_EXPERTS * MOE_INTERMEDIATE_SIZE,
        MOE_HIDDEN_SIZE,
        seed=211,
    )
    down_packed = _packed_matrix(
        quant_name,
        MOE_EXPERTS * MOE_HIDDEN_SIZE,
        MOE_INTERMEDIATE_SIZE,
        seed=307,
    )

    gate = _dequantized_matrix(
        quant_name,
        gate_packed,
        MOE_EXPERTS * MOE_INTERMEDIATE_SIZE,
        MOE_HIDDEN_SIZE,
    ).reshape(MOE_EXPERTS, MOE_INTERMEDIATE_SIZE, MOE_HIDDEN_SIZE)
    up = _dequantized_matrix(
        quant_name,
        up_packed,
        MOE_EXPERTS * MOE_INTERMEDIATE_SIZE,
        MOE_HIDDEN_SIZE,
    ).reshape(MOE_EXPERTS, MOE_INTERMEDIATE_SIZE, MOE_HIDDEN_SIZE)
    down = _dequantized_matrix(
        quant_name,
        down_packed,
        MOE_EXPERTS * MOE_HIDDEN_SIZE,
        MOE_INTERMEDIATE_SIZE,
    ).reshape(MOE_EXPERTS, MOE_HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE)

    input_tensor = _input_tensor(MOE_QLEN, MOE_HIDDEN_SIZE, seed=29)
    quantized_input = _quantized_q8_reference(input_tensor)
    expert_ids = torch.tensor(
        [
            [0, 1],
            [2, 3],
            [1, 2],
            [3, 0],
        ],
        dtype=torch.int64,
    )
    expert_weights = torch.tensor(
        [
            [0.75, 0.25],
            [0.20, 0.80],
            [0.55, 0.45],
            [0.10, 0.90],
        ],
        dtype=torch.float32,
    )
    expected = _moe_reference(quantized_input, expert_ids, expert_weights, gate, up, down)

    return MoeFixture(
        quant_name=quant_name,
        gate_type=GGML_TYPES[quant_name],
        up_type=GGML_TYPES[quant_name],
        down_type=GGML_TYPES[quant_name],
        hidden_type=GGML_TYPES["F32"],
        stride=16,
        group_min_len=1,
        group_max_len=MOE_QLEN,
        gate_proj=torch.from_numpy(np.frombuffer(gate_packed, dtype=np.uint8).copy()),
        up_proj=torch.from_numpy(np.frombuffer(up_packed, dtype=np.uint8).copy()),
        down_proj=torch.from_numpy(np.frombuffer(down_packed, dtype=np.uint8).copy()),
        expert_ids=expert_ids.contiguous(),
        expert_weights=expert_weights.contiguous(),
        input_tensor=torch.from_numpy(input_tensor.copy()),
        expected_output=torch.from_numpy(expected.copy()),
    )


def _input_tensor(rows: int, cols: int, seed: int) -> np.ndarray:
    idx = np.arange(rows * cols, dtype=np.float32).reshape(rows, cols)
    values = np.sin((idx + seed) / 17.0).astype(np.float32) * 0.35
    values += np.cos((idx + 3 * seed) / 29.0).astype(np.float32) * 0.15
    return values.astype(np.float32)


def _quantized_q8_reference(values: np.ndarray) -> np.ndarray:
    packed = _pack_q8_0(values.reshape(-1))
    return dequantize_q8_0(packed).reshape(values.shape).astype(np.float32)


def _packed_matrix(quant_name: str, rows: int, cols: int, seed: int) -> bytes:
    if cols != QK:
        raise ValueError("These regression fixtures assume one 256-element block per row.")
    block_size = GGML_BLOCK_SIZES[quant_name]
    packed = np.empty(rows * block_size, dtype=np.uint8)
    for row in range(rows):
        start = row * block_size
        packed[start : start + block_size] = _pack_row(quant_name, row + seed)
    return packed.tobytes()


def _pack_row(quant_name: str, row_seed: int) -> np.ndarray:
    if quant_name == "Q4_K":
        return _pack_q4_k_row(row_seed)
    if quant_name == "IQ4_XS":
        return _pack_iq4_xs_row(row_seed)
    raise ValueError(f"Unsupported quant fixture format: {quant_name}")


def _pack_q4_k_row(row_seed: int) -> np.ndarray:
    block_size = GGML_BLOCK_SIZES["Q4_K"]
    block = np.empty(block_size, dtype=np.uint8)
    block[0:2] = np.frombuffer(np.float16(0.010 + (row_seed % 7) * 0.002).tobytes(), dtype=np.uint8)
    block[2:4] = np.frombuffer(np.float16(0.005 + (row_seed % 5) * 0.001).tobytes(), dtype=np.uint8)
    block[4:16] = ((np.arange(12, dtype=np.uint16) * (row_seed % 13 + 3) + 17) & 0xFF).astype(np.uint8)
    block[16:] = ((np.arange(block_size - 16, dtype=np.uint16) * (row_seed % 29 + 5) + 31) & 0xFF).astype(np.uint8)
    return block


def _pack_iq4_xs_row(row_seed: int) -> np.ndarray:
    block_size = GGML_BLOCK_SIZES["IQ4_XS"]
    block = np.empty(block_size, dtype=np.uint8)
    block[0:2] = np.frombuffer(np.float16(0.004 + (row_seed % 11) * 0.0005).tobytes(), dtype=np.uint8)
    scales_h = np.uint16(0x1555 ^ ((row_seed & 0x3F) << 2))
    block[2:4] = np.frombuffer(scales_h.tobytes(), dtype=np.uint8)
    block[4:8] = ((np.arange(4, dtype=np.uint16) * (row_seed % 7 + 9) + 19) & 0xFF).astype(np.uint8)
    block[8:] = ((np.arange(block_size - 8, dtype=np.uint16) * (row_seed % 23 + 7) + 43) & 0xFF).astype(np.uint8)
    return block


def _pack_q8_0(values: np.ndarray) -> bytes:
    if values.size % 32 != 0:
        raise ValueError("Q8_0 reference quantization requires a multiple of 32 values.")
    blocks = []
    for chunk in values.reshape(-1, 32).astype(np.float32):
        max_abs = float(np.max(np.abs(chunk)))
        if max_abs == 0.0:
            scale = 0.0
            quantized = np.zeros(32, dtype=np.int8)
        else:
            scale = max_abs / 127.0
            quantized = np.clip(np.rint(chunk / scale), -127, 127).astype(np.int8)
        block = np.empty(GGML_BLOCK_SIZES["Q8_0"], dtype=np.uint8)
        block[0:2] = np.frombuffer(np.float16(scale).tobytes(), dtype=np.uint8)
        block[2:] = np.frombuffer(quantized.tobytes(), dtype=np.uint8)
        blocks.append(block)
    return np.concatenate(blocks).tobytes()


def _dequantized_matrix(quant_name: str, packed: bytes, rows: int, cols: int) -> np.ndarray:
    if quant_name == "Q4_K":
        values = dequantize_q4_k(packed)
    elif quant_name == "IQ4_XS":
        values = dequantize_iq4_xs(packed)
    else:
        raise ValueError(f"Unsupported quant fixture format: {quant_name}")
    return np.asarray(values, dtype=np.float32).reshape(rows, cols)


def _moe_reference(
    inputs: np.ndarray,
    expert_ids: torch.Tensor,
    expert_weights: torch.Tensor,
    gate: np.ndarray,
    up: np.ndarray,
    down: np.ndarray,
) -> np.ndarray:
    weights = expert_weights.numpy()
    ids = expert_ids.numpy()
    outputs = np.zeros((inputs.shape[0], down.shape[1]), dtype=np.float32)
    for token_idx, token in enumerate(inputs):
        for route_idx, expert_id in enumerate(ids[token_idx]):
            gate_out = token @ gate[expert_id].T
            up_out = token @ up[expert_id].T
            intermediate = _act_fn(gate_out) * up_out
            down_out = intermediate @ down[expert_id].T
            outputs[token_idx] += down_out * weights[token_idx, route_idx]
    return outputs


def _act_fn(values: np.ndarray) -> np.ndarray:
    return values / (1.0 + np.exp(-values))
