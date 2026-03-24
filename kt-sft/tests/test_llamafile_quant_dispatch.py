from __future__ import annotations

from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
LLAMAFILE_DIR = REPO_ROOT / "third_party" / "llamafile"


def test_set_mul_mat_dispatch_is_not_stubbed():
    for relative_path in ("iqk_mul_mat_x86.inc", "iqk_mul_mat_arm.inc"):
        lines = (LLAMAFILE_DIR / relative_path).read_text().splitlines()
        for idx, line in enumerate(lines):
            if "set_mul_mat(" not in line:
                continue
            trailing = []
            for candidate in lines[idx + 1 : idx + 8]:
                stripped = candidate.strip()
                if not stripped or stripped.startswith("//"):
                    continue
                trailing.append(stripped)
            assert trailing, f"Expected implementation body after {relative_path}:{idx + 1}"
            assert trailing[0] != "return true;", f"{relative_path}:{idx + 1} regressed to an unconditional-success stub"


@pytest.mark.parametrize("quant_name", ["Q4_K", "IQ4_XS"])
def test_llamafile_linear_matches_dequantized_reference(quant_name):
    import torch

    from .llamafile_quant_fixtures import build_linear_fixture

    cpuinfer_ext = pytest.importorskip("cpuinfer_ext")
    fixture = build_linear_fixture(quant_name)
    cpu_infer = cpuinfer_ext.CPUInfer(1)
    config = cpuinfer_ext.linear.LinearConfig(
        fixture.input_tensor.shape[1],
        fixture.expected_output.shape[1],
        fixture.stride,
        fixture.group_max_len,
        fixture.packed_weight.data_ptr(),
        fixture.proj_type,
        fixture.hidden_type,
    )
    linear = cpuinfer_ext.linear.Linear(config)
    output = torch.empty_like(fixture.expected_output)

    cpu_infer.submit(
        linear.forward(
            fixture.input_tensor.shape[0],
            fixture.input_tensor.data_ptr(),
            output.data_ptr(),
        )
    )
    cpu_infer.sync()

    torch.testing.assert_close(output, fixture.expected_output, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("quant_name", ["Q4_K", "IQ4_XS"])
def test_llamafile_moe_matches_dequantized_reference(quant_name):
    import torch

    from .llamafile_quant_fixtures import (
        MOE_EXPERTS,
        MOE_HIDDEN_SIZE,
        MOE_INTERMEDIATE_SIZE,
        MOE_ROUTED_EXPERTS,
        build_moe_fixture,
    )

    cpuinfer_ext = pytest.importorskip("cpuinfer_ext")
    fixture = build_moe_fixture(quant_name)
    cpu_infer = cpuinfer_ext.CPUInfer(1)
    config = cpuinfer_ext.moe.MOEConfig(
        MOE_EXPERTS,
        MOE_ROUTED_EXPERTS,
        MOE_HIDDEN_SIZE,
        MOE_INTERMEDIATE_SIZE,
        fixture.stride,
        fixture.group_min_len,
        fixture.group_max_len,
        fixture.gate_proj.data_ptr(),
        fixture.up_proj.data_ptr(),
        fixture.down_proj.data_ptr(),
        fixture.gate_type,
        fixture.up_type,
        fixture.down_type,
        fixture.hidden_type,
    )
    moe = cpuinfer_ext.moe.MOE(config)
    output = torch.empty_like(fixture.expected_output)

    cpu_infer.submit(
        moe.forward(
            fixture.input_tensor.shape[0],
            MOE_ROUTED_EXPERTS,
            fixture.expert_ids.data_ptr(),
            fixture.expert_weights.data_ptr(),
            fixture.input_tensor.data_ptr(),
            output.data_ptr(),
        )
    )
    cpu_infer.sync()

    torch.testing.assert_close(output, fixture.expected_output, rtol=2e-4, atol=2e-3)
