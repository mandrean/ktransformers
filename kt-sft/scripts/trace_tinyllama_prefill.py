#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
KT_SFT_ROOT = WORKSPACE_ROOT / "kt-sft"
if str(KT_SFT_ROOT) not in sys.path:
    sys.path.insert(0, str(KT_SFT_ROOT))

import torch
from transformers import AutoConfig

from ktransformers.util.prefill_debug import (
    DEFAULT_TINYLLAMA_LOADER_KEYS,
    DEFAULT_TINYLLAMA_TRACE_MODULES,
    build_binary_layer_probe_names,
    build_ktransformers_debug_model,
    build_transformers_reference_model,
    cleanup_model,
    first_nonfinite_module,
    inspect_backend_weight,
    inspect_llama_qk_remap,
    inspect_loader_tensor,
    trace_ktransformers_prefill,
    trace_transformers_prefill,
)


def _print_trace_summary(label: str, trace_result: dict):
    logits_stats = trace_result["prefill_logits_stats"]
    print(f"[{label}] logits finite: {logits_stats['isfinite']}")
    print(
        f"[{label}] logits min/max/mean/std: "
        f"{logits_stats['min']} / {logits_stats['max']} / {logits_stats['mean']} / {logits_stats['std']}"
    )
    first = trace_result.get("first_nonfinite")
    if first is None:
        print(f"[{label}] first non-finite module: none")
    else:
        print(
            f"[{label}] first non-finite module: {first['module']} "
            f"(call={first['call_index']}, dtype={first['dtype']}, device={first['device']})"
        )

    seen = set()
    for entry in trace_result["ordered_traces"]:
        if entry["module"] in seen:
            continue
        seen.add(entry["module"])
        print(
            f"[{label}] {entry['module']}: "
            f"finite={entry['isfinite']} shape={entry['shape']} "
            f"min={entry['min']} max={entry['max']} mean={entry['mean']}"
        )


def _print_loader_inspection(loader, model, module_names, first_nonfinite):
    print("[loader] direct tensor diagnostics")
    for key in DEFAULT_TINYLLAMA_LOADER_KEYS:
        info = inspect_loader_tensor(loader, key, device="cpu")
        stats = info["stats"]
        print(
            f"[loader] {info['name']} -> {info['translated_name']}: "
            f"ggml_type={info['ggml_type']} shape={stats['shape']} "
            f"finite={stats['isfinite']} min={stats['min']} max={stats['max']}"
        )

    print("[loader] backend-loaded weight diagnostics")
    for module_name in module_names:
        if module_name.endswith(("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head")):
            info = inspect_backend_weight(model, module_name)
            if "prefill_weight" in info:
                print(
                    f"[backend] {module_name} prefill_weight: "
                    f"shape={info['prefill_weight']['shape']} finite={info['prefill_weight']['isfinite']}"
                )
                print(
                    f"[backend] {module_name} generate_weight: "
                    f"shape={info['generate_weight']['shape']} finite={info['generate_weight']['isfinite']}"
                )
            else:
                print(
                    f"[backend] {module_name} weight: "
                    f"shape={info['weight']['shape']} finite={info['weight']['isfinite']}"
                )

    if first_nonfinite is not None:
        weight_key = f"{first_nonfinite}.weight"
        try:
            info = inspect_loader_tensor(loader, weight_key, device="cpu")
            print(
                f"[loader] first failing module weight {weight_key}: "
                f"shape={info['stats']['shape']} finite={info['stats']['isfinite']}"
            )
        except Exception as exc:
            print(f"[loader] no direct weight tensor for {first_nonfinite}: {exc}")
        try:
            backend = inspect_backend_weight(model, first_nonfinite)
            print(f"[backend] first failing module backend stats: {backend}")
        except Exception as exc:
            print(f"[backend] unable to inspect backend weights for {first_nonfinite}: {exc}")


def _print_qk_remap_inspection(loader):
    print("[remap] Llama q/k remap diagnostics")
    for name in [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
    ]:
        info = inspect_llama_qk_remap(loader, name, device="cpu")
        print(
            f"[remap] {name} before shape={info['before_remap']['shape']} "
            f"finite={info['before_remap']['isfinite']}"
        )
        print(
            f"[remap] {name} after shape={info['after_remap']['shape']} "
            f"finite={info['after_remap']['isfinite']}"
        )


def main():
    parser = argparse.ArgumentParser(description="Trace TinyLlama prompt prefill and find the first non-finite module")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-config-path")
    parser.add_argument("--gguf-path", required=True)
    parser.add_argument("--optimize-config-path", required=True)
    parser.add_argument("--compare-rule-path")
    parser.add_argument("--prompt", default="hello")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compare-transformers", action="store_true")
    parser.add_argument("--inspect-loader", action="store_true")
    parser.add_argument("--inspect-remap", action="store_true")
    parser.add_argument("--disable-llama-qk-remap", action="store_true")
    parser.add_argument("--binary-layer-sweep", action="store_true")
    parser.add_argument("--trace-modules", nargs="*")
    args = parser.parse_args()

    model_config_path = args.model_config_path or args.model_path
    module_names = args.trace_modules
    if not module_names:
        if args.binary_layer_sweep:
            config = AutoConfig.from_pretrained(model_config_path, trust_remote_code=True)
            module_names = build_binary_layer_probe_names(config.num_hidden_layers)
        else:
            module_names = DEFAULT_TINYLLAMA_TRACE_MODULES

    primary_model, tokenizer, loader = build_ktransformers_debug_model(
        model_path=args.model_path,
        model_config_path=model_config_path,
        gguf_path=args.gguf_path,
        optimize_config_path=args.optimize_config_path,
        device=args.device,
        seed=args.seed,
        apply_llama_qk_remap=not args.disable_llama_qk_remap,
    )
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        add_generation_prompt=True,
        return_tensors="pt",
    )
    primary_trace = trace_ktransformers_prefill(primary_model, inputs, module_names=module_names)
    _print_trace_summary("ktransformers-primary", primary_trace)

    if args.inspect_loader:
        _print_loader_inspection(loader, primary_model, module_names, first_nonfinite_module(primary_trace))
    if args.inspect_remap:
        _print_qk_remap_inspection(loader)

    compare_trace = None
    if args.compare_rule_path:
        compare_model, _, _ = build_ktransformers_debug_model(
            model_path=args.model_path,
            model_config_path=model_config_path,
            gguf_path=args.gguf_path,
            optimize_config_path=args.compare_rule_path,
            device=args.device,
            seed=args.seed,
            apply_llama_qk_remap=not args.disable_llama_qk_remap,
        )
        compare_trace = trace_ktransformers_prefill(compare_model, inputs, module_names=module_names)
        _print_trace_summary("ktransformers-compare", compare_trace)
        primary_first = first_nonfinite_module(primary_trace)
        compare_first = first_nonfinite_module(compare_trace)
        if primary_first == compare_first and primary_first is not None:
            print(
                "[diagnosis] Primary and compare rules fail at the same module. "
                "This points to shared GGUF loading/dequant/mapping or shared model execution."
            )
        elif primary_first is None and compare_first is None:
            print("[diagnosis] Both traces stay finite through the selected modules.")
        else:
            print("[diagnosis] Divergent first failure points suggest a backend-specific execution issue.")
        cleanup_model(compare_model, args.device)

    if args.compare_transformers:
        ref_model, ref_tokenizer = build_transformers_reference_model(args.model_path, device=args.device)
        ref_inputs = ref_tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
        )
        ref_trace = trace_transformers_prefill(ref_model, ref_inputs, device=args.device, module_names=module_names)
        _print_trace_summary("transformers-reference", ref_trace)
        cleanup_model(ref_model, args.device)

    cleanup_model(primary_model, args.device)


if __name__ == "__main__":
    main()
