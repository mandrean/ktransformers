#!/usr/bin/env python3

import argparse
import gc
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
KT_SFT_ROOT = WORKSPACE_ROOT / "kt-sft"
if str(KT_SFT_ROOT) not in sys.path:
    sys.path.insert(0, str(KT_SFT_ROOT))

from ktransformers.optimize.optimize import optimize_and_load_gguf
from ktransformers.util.model_runtime import custom_models, prepare_model_runtime
from ktransformers.util.runtime import resolve_runtime_device, synchronize_runtime_device
from ktransformers.util.utils import (
    configure_deterministic_smoke_generation,
    inspect_generation_logits,
)


def _build_ktransformers_model(model_path: str, model_config_path: str, gguf_path: str, optimize_config_path: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    config = AutoConfig.from_pretrained(model_config_path or model_path, trust_remote_code=True)
    runtime_device = resolve_runtime_device(device)
    torch.set_default_dtype(prepare_model_runtime(config, runtime_device))

    with torch.device("meta"):
        if config.architectures[0] in custom_models:
            model = custom_models[config.architectures[0]](config)
        else:
            attn_implementation = "eager" if runtime_device != "cuda" else "flash_attention_2"
            model = AutoModelForCausalLM.from_config(
                config, trust_remote_code=True, attn_implementation=attn_implementation
            )

    optimize_and_load_gguf(
        model,
        optimize_config_path,
        gguf_path,
        config,
        default_device=runtime_device,
    )
    try:
        model.generation_config = GenerationConfig.from_pretrained(model_path)
    except Exception:
        model.generation_config = GenerationConfig(do_sample=False)
    if model.generation_config.pad_token_id is None:
        model.generation_config.pad_token_id = model.generation_config.eos_token_id
    configure_deterministic_smoke_generation(model, deterministic_smoke=True, seed=0)
    model.eval()
    return model, tokenizer


def _inspect_ktransformers_logits(model_path: str, model_config_path: str, gguf_path: str, optimize_config_path: str, prompt: str, device: str, seed: int):
    model, tokenizer = _build_ktransformers_model(
        model_path=model_path,
        model_config_path=model_config_path,
        gguf_path=gguf_path,
        optimize_config_path=optimize_config_path,
        device=device,
    )
    configure_deterministic_smoke_generation(model, deterministic_smoke=True, seed=seed)
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        return_tensors="pt",
    )
    result = inspect_generation_logits(
        model,
        tokenizer,
        inputs,
        max_new_tokens=2,
        use_cuda_graph=False,
        top_k=5,
    )
    del model
    synchronize_runtime_device(device)
    gc.collect()
    return result


def _inspect_transformers_logits(model_path: str, prompt: str, device: str):
    runtime_device = resolve_runtime_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if runtime_device == "mps" else None,
        trust_remote_code=True,
    ).to(runtime_device).eval()
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(runtime_device)
    with torch.no_grad():
        logits = model(input_ids=inputs).logits[:, -1:, :]
        generated = model.generate(inputs, max_new_tokens=16, do_sample=False)
    result = {
        "prefill_logits": logits.detach().cpu(),
        "prefill_topk_values": torch.topk(logits[:, -1, :], k=5, dim=-1).values[0].detach().cpu(),
        "prefill_topk_ids": torch.topk(logits[:, -1, :], k=5, dim=-1).indices[0].tolist(),
        "response": tokenizer.decode(generated[0], skip_special_tokens=True),
    }
    del model
    synchronize_runtime_device(device)
    gc.collect()
    return result


def _print_step(label: str, result: dict):
    prefill_finite = torch.isfinite(result["prefill_logits"]).all().item()
    print(f"[{label}] prefill next token: {result['prefill_next_token_id']} {result['prefill_next_token']!r}")
    print(f"[{label}] prefill finite: {prefill_finite}")
    print(f"[{label}] prefill top-k ids: {result['prefill_topk']['token_ids']}")
    print(f"[{label}] prefill top-k tokens: {result['prefill_topk']['tokens']}")
    if "decode_next_token_id" in result:
        decode_finite = torch.isfinite(result["decode_logits"]).all().item()
        print(f"[{label}] decode next token: {result['decode_next_token_id']} {result['decode_next_token']!r}")
        print(f"[{label}] decode finite: {decode_finite}")
        print(f"[{label}] decode top-k ids: {result['decode_topk']['token_ids']}")
        print(f"[{label}] decode top-k tokens: {result['decode_topk']['tokens']}")


def main():
    parser = argparse.ArgumentParser(description="Compare TinyLlama Apple/Torch logits on the same GGUF")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-config-path")
    parser.add_argument("--gguf-path", required=True)
    parser.add_argument("--prompt", default="hello")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--optimize-config-path", required=True)
    parser.add_argument("--compare-rule-path")
    parser.add_argument("--compare-transformers", action="store_true")
    args = parser.parse_args()

    primary = _inspect_ktransformers_logits(
        model_path=args.model_path,
        model_config_path=args.model_config_path or args.model_path,
        gguf_path=args.gguf_path,
        optimize_config_path=args.optimize_config_path,
        prompt=args.prompt,
        device=args.device,
        seed=args.seed,
    )
    _print_step("ktransformers-primary", primary)

    if args.compare_rule_path:
        compare = _inspect_ktransformers_logits(
            model_path=args.model_path,
            model_config_path=args.model_config_path or args.model_path,
            gguf_path=args.gguf_path,
            optimize_config_path=args.compare_rule_path,
            prompt=args.prompt,
            device=args.device,
            seed=args.seed,
        )
        _print_step("ktransformers-compare", compare)
        diff = (primary["prefill_logits"] - compare["prefill_logits"]).abs()
        print(f"[compare] max_abs_diff={diff.max().item():.6f}")
        print(f"[compare] mean_abs_diff={diff.mean().item():.6f}")
        print(
            f"[compare] first_token_equal={primary['prefill_next_token_id'] == compare['prefill_next_token_id']}"
        )
        if (not torch.isfinite(primary["prefill_logits"]).all()) and (
            not torch.isfinite(compare["prefill_logits"]).all()
        ):
            print(
                "[diagnosis] Both GGUF runs produced non-finite logits. "
                "This points away from KLinearApple-specific math and toward shared "
                "GGUF loading/dequant/mapping or model execution."
            )
        elif primary["prefill_next_token_id"] != compare["prefill_next_token_id"]:
            print("[diagnosis] First-token divergence suggests a KLinearApple-specific backend issue.")
        else:
            print(
                "[diagnosis] Early-step Apple/Torch parity is good and GGUF math looks healthy. "
                "Investigate chat-loop or streamer polish next."
            )

    if args.compare_transformers:
        baseline = _inspect_transformers_logits(args.model_path, args.prompt, args.device)
        print(f"[transformers] prefill top-k ids: {baseline['prefill_topk_ids']}")
        print(f"[transformers] response: {baseline['response']}")


if __name__ == "__main__":
    main()
