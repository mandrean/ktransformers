import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from ktransformers.operators.experts import KExpertsApple, KExpertsMPS
from ktransformers.operators.linear import KLinearApple, KLinearTorch
from ktransformers.util.apple_accel import benchmark_callable, mlx_is_available
from ktransformers.util.fp8 import (
    DEFAULT_FP8_BLOCK_SIZE,
    dequantize_fp8_weight,
    torch_weight_dequant,
)


def make_fp8_weight_and_scale(rows, cols, block_size=DEFAULT_FP8_BLOCK_SIZE):
    weight = torch.linspace(-3.0, 3.0, steps=rows * cols, dtype=torch.float32)
    weight = weight.reshape(rows, cols).to(torch.float8_e4m3fn).contiguous()
    scale = torch.linspace(
        0.25,
        1.25,
        steps=math.ceil(rows / block_size) * math.ceil(cols / block_size),
        dtype=torch.float32,
    ).reshape(math.ceil(rows / block_size), math.ceil(cols / block_size))
    return weight, scale.contiguous()


def clone_linear_weights(module: nn.Linear):
    weight = nn.Parameter(module.weight.detach().clone())
    if module.bias is None:
        return weight
    return weight, nn.Parameter(module.bias.detach().clone())


def build_linear_backends(input_size: int, output_size: int):
    orig_module = nn.Linear(input_size, output_size, bias=False)
    config = SimpleNamespace()
    apple = KLinearApple(
        key="benchmark.linear",
        gguf_loader=object(),
        config=config,
        orig_module=orig_module,
        device="mps",
    )
    baseline = KLinearTorch(
        key="benchmark.linear",
        gguf_loader=object(),
        config=config,
        orig_module=orig_module,
        device="mps",
    )
    baseline.load(w=clone_linear_weights(orig_module), device="mps")
    apple.load(w=clone_linear_weights(orig_module), device="mps")
    return baseline, apple


def build_expert_backends(expert_num: int, hidden_size: int, intermediate_size: int, top_k: int):
    config = SimpleNamespace(
        hidden_act="silu",
        hidden_size=hidden_size,
        moe_intermediate_size=intermediate_size,
        num_experts_per_tok=top_k,
    )
    orig_module = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(expert_num)])
    weights = {
        "gate": torch.randn(expert_num, intermediate_size, hidden_size, dtype=torch.float16),
        "up": torch.randn(expert_num, intermediate_size, hidden_size, dtype=torch.float16),
        "down": torch.randn(expert_num, hidden_size, intermediate_size, dtype=torch.float16),
    }
    baseline = KExpertsMPS(
        key="benchmark.experts",
        gguf_loader=object(),
        config=config,
        n_routed_experts=expert_num,
        orig_module=orig_module,
        device="mps",
        out_device="mps",
    )
    apple = KExpertsApple(
        key="benchmark.experts",
        gguf_loader=object(),
        config=config,
        n_routed_experts=expert_num,
        orig_module=orig_module,
        device="mps",
        out_device="mps",
    )
    baseline.load(w=weights, device="mps")
    apple.load(w=weights, device="mps")
    return baseline, apple


def benchmark_fp8_cases():
    results = []
    for rows, cols in [(7168, 2048), (192, 160)]:
        weight, scale = make_fp8_weight_and_scale(rows, cols)
        baseline = benchmark_callable(
            lambda: torch_weight_dequant(weight, scale).to("mps"),
            warmup=3,
            iterations=10,
            device="mps",
        )
        if mlx_is_available():
            accelerated = benchmark_callable(
                lambda: dequantize_fp8_weight(weight, scale, device="mps"),
                warmup=3,
                iterations=10,
                device="mps",
            )
        else:
            accelerated = None
        results.append(format_case_result(f"fp8_{rows}x{cols}", baseline, accelerated))
    return results


def benchmark_linear_cases():
    results = []
    for tokens, input_size, output_size in [(1, 4096, 4096), (32, 4096, 4096), (1, 7168, 2048)]:
        baseline_backend, apple_backend = build_linear_backends(input_size, output_size)
        x = torch.randn(tokens, input_size, device="mps", dtype=torch.float16)
        baseline = benchmark_callable(lambda: baseline_backend.forward(x), warmup=5, iterations=20, device="mps")
        accelerated = benchmark_callable(lambda: apple_backend.forward(x), warmup=5, iterations=20, device="mps")
        results.append(format_case_result(f"linear_{tokens}x{input_size}x{output_size}", baseline, accelerated))
    return results


def benchmark_expert_cases():
    results = []
    for tokens in (32, 128):
        baseline_backend, apple_backend = build_expert_backends(8, 2048, 5632, 2)
        hidden_states = torch.randn(tokens, 2048, device="mps", dtype=torch.float16)
        selected_experts = torch.randint(0, 8, (tokens, 2), device="mps", dtype=torch.int64)
        routing_weights = torch.softmax(torch.randn(tokens, 2, device="mps", dtype=torch.float16), dim=-1)
        baseline = benchmark_callable(
            lambda: baseline_backend.forward(hidden_states, selected_experts, routing_weights),
            warmup=3,
            iterations=10,
            device="mps",
        )
        accelerated = benchmark_callable(
            lambda: apple_backend.forward(hidden_states, selected_experts, routing_weights),
            warmup=3,
            iterations=10,
            device="mps",
        )
        results.append(format_case_result(f"experts_tokens_{tokens}", baseline, accelerated))
    return results


def format_case_result(name: str, baseline: dict, accelerated: dict | None):
    result = {
        "name": name,
        "baseline": baseline,
        "accelerated": accelerated,
        "speedup": None,
    }
    if accelerated is not None and accelerated["median_ms"] > 0:
        result["speedup"] = baseline["median_ms"] / accelerated["median_ms"]
    return result


def render_markdown(results: dict):
    lines = ["# Apple Native Acceleration Benchmarks", ""]
    for section, cases in results.items():
        lines.append(f"## {section}")
        lines.append("")
        lines.append("| Case | Baseline median (ms) | Accelerated median (ms) | Speedup |")
        lines.append("| --- | ---: | ---: | ---: |")
        for case in cases:
            accelerated = case["accelerated"]["median_ms"] if case["accelerated"] is not None else "n/a"
            speedup = f"{case['speedup']:.2f}x" if case["speedup"] is not None else "n/a"
            lines.append(
                f"| {case['name']} | {case['baseline']['median_ms']:.3f} | {accelerated if accelerated == 'n/a' else f'{accelerated:.3f}'} | {speedup} |"
            )
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="artifacts/apple-native-acceleration")
    args = parser.parse_args()

    if not torch.backends.mps.is_available():
        raise SystemExit("MPS is required for Apple acceleration benchmarks")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        results = {
            "fp8_dequant": benchmark_fp8_cases(),
            "linear": benchmark_linear_cases(),
            "experts": benchmark_expert_cases(),
        }

    (output_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    (output_dir / "summary.md").write_text(render_markdown(results))


if __name__ == "__main__":
    main()
