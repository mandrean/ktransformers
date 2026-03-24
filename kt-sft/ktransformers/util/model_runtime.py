import os

import torch

from ktransformers.models.modeling_deepseek import DeepseekV2ForCausalLM
from ktransformers.models.modeling_deepseek_v3 import DeepseekV3ForCausalLM
from ktransformers.models.modeling_llama import LlamaForCausalLM
from ktransformers.models.modeling_mixtral import MixtralForCausalLM
from ktransformers.models.modeling_qwen2_moe import Qwen2MoeForCausalLM
from ktransformers.util.runtime import get_device_type, resolve_runtime_device


custom_models = {
    "DeepseekV2ForCausalLM": DeepseekV2ForCausalLM,
    "DeepseekV3ForCausalLM": DeepseekV3ForCausalLM,
    "Qwen2MoeForCausalLM": Qwen2MoeForCausalLM,
    "LlamaForCausalLM": LlamaForCausalLM,
    "MixtralForCausalLM": MixtralForCausalLM,
}


ktransformer_rules_dir = (
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    + "/optimize/optimize_rules/"
)


default_optimize_rules = {
    "DeepseekV2ForCausalLM": ktransformer_rules_dir + "DeepSeek-V2-Chat.yaml",
    "DeepseekV3ForCausalLM": ktransformer_rules_dir + "DeepSeek-V3-Chat.yaml",
    "Qwen2MoeForCausalLM": ktransformer_rules_dir + "Qwen2-57B-A14B-Instruct.yaml",
    "LlamaForCausalLM": ktransformer_rules_dir + "Internlm2_5-7b-Chat-1m.yaml",
    "MixtralForCausalLM": ktransformer_rules_dir + "Mixtral.yaml",
}

default_serve_optimize_rules = {
    "DeepseekV2ForCausalLM": ktransformer_rules_dir + "DeepSeek-V2-Chat-serve.yaml",
    "DeepseekV3ForCausalLM": ktransformer_rules_dir + "DeepSeek-V3-Chat-serve.yaml",
    "Qwen2MoeForCausalLM": ktransformer_rules_dir + "Qwen2-serve.yaml",
    "Qwen3MoeForCausalLM": ktransformer_rules_dir + "Qwen3Moe-serve.yaml",
}


xpu_optimize_rules = {
    "DeepseekV2ForCausalLM": ktransformer_rules_dir + "xpu/DeepSeek-V2-Chat.yaml",
    "DeepseekV3ForCausalLM": ktransformer_rules_dir + "xpu/DeepSeek-V3-Chat.yaml",
}


mps_optimize_rules = {
    "DeepseekV2ForCausalLM": ktransformer_rules_dir + "mps/DeepSeek-V2-Chat.yaml",
    "DeepseekV3ForCausalLM": ktransformer_rules_dir + "mps/DeepSeek-V3-Chat.yaml",
    "Qwen2MoeForCausalLM": ktransformer_rules_dir + "mps/Qwen2-57B-A14B-Instruct.yaml",
    "LlamaForCausalLM": ktransformer_rules_dir + "mps/Internlm2_5-7b-Chat-1m.yaml",
    "MixtralForCausalLM": ktransformer_rules_dir + "mps/Mixtral.yaml",
}

mps_serve_optimize_rules = {
    "DeepseekV2ForCausalLM": ktransformer_rules_dir + "mps/DeepSeek-V2-Chat-serve.yaml",
    "DeepseekV3ForCausalLM": ktransformer_rules_dir + "mps/DeepSeek-V3-Chat-serve.yaml",
    "Qwen2MoeForCausalLM": ktransformer_rules_dir + "mps/Qwen2-serve.yaml",
    "Qwen3MoeForCausalLM": ktransformer_rules_dir + "mps/Qwen3Moe-serve.yaml",
}


backend_optimize_rules = {
    "xpu": xpu_optimize_rules,
    "mps": mps_optimize_rules,
}

backend_serve_optimize_rules = {
    "mps": mps_serve_optimize_rules,
}


def resolve_default_optimize_rule(architecture: str, device: str | None) -> str | None:
    resolved_device = resolve_runtime_device(device)
    backend_rules = backend_optimize_rules.get(get_device_type(resolved_device), {})
    if architecture in backend_rules:
        return backend_rules[architecture]
    return default_optimize_rules.get(architecture)


def resolve_default_serve_optimize_rule(architecture: str, device: str | None) -> str | None:
    resolved_device = resolve_runtime_device(device)
    backend_rules = backend_serve_optimize_rules.get(get_device_type(resolved_device), {})
    if architecture in backend_rules:
        return backend_rules[architecture]
    return default_serve_optimize_rules.get(architecture)


def xpu_fp16_model(config) -> bool:
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        return False
    if config.architectures[0] == "DeepseekV3ForCausalLM":
        return True
    if config.architectures[0] == "Qwen3MoeForCausalLM" and config.hidden_size == 4096:
        return True
    return False


def resolve_runtime_dtype(config, device: str | None, mode: str = "normal"):
    resolved_device = resolve_runtime_device(device)
    device_type = get_device_type(resolved_device)
    if mode == "long_context" or device_type == "mps":
        return torch.float16
    if device_type == "xpu" and xpu_fp16_model(config):
        return torch.float16
    return config.torch_dtype


def configure_attention_implementation(config, device: str | None) -> None:
    if not getattr(config, "architectures", None):
        return

    architecture = config.architectures[0]
    device_type = get_device_type(resolve_runtime_device(device))
    prefer_eager = device_type in {"xpu", "mps"}

    if architecture == "Qwen2MoeForCausalLM":
        config._attn_implementation = "eager" if prefer_eager else "flash_attention_2"
    elif architecture == "MixtralForCausalLM":
        config._attn_implementation = "eager" if prefer_eager else "flash_attention_2"
    elif architecture == "LlamaForCausalLM":
        config._attn_implementation = "eager"
    elif prefer_eager:
        config._attn_implementation = "eager"


def prepare_model_runtime(config, device: str | None, mode: str = "normal"):
    configure_attention_implementation(config, device)
    return resolve_runtime_dtype(config, device, mode=mode)
