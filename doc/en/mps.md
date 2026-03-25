# Apple Silicon / MPS Support for KTransformers (Experimental)

## Introduction

### Overview
KTransformers now has a practical **Apple Silicon / MPS** path for local inference on macOS. This guide is for **Apple Silicon Macs** (`arm64`) using **PyTorch MPS**, with optional **MLX** acceleration for selected load-time paths.

The current Apple path is designed around:

- **`local_chat` inference on MPS**
- **MPS-specific optimize rules** for supported model families
- **Torch MPS execution** for runtime hot paths
- **optional MLX acceleration** for selected Apple-only optimizations

This support is still **Experimental**. It is intended to make Apple-native local inference usable and reproducible, not to claim CUDA feature parity.

## What Works Today

- `local_chat` on Apple Silicon with `device="auto"` or `device="mps"`
- a validated TinyLlama GGUF smoke path on MPS using `TinyLlama-smoke.yaml`
- MPS optimize rules for:
  - `DeepseekV2ForCausalLM`
  - `DeepseekV3ForCausalLM`
  - `Qwen2MoeForCausalLM`
  - `LlamaForCausalLM`
  - `MixtralForCausalLM`
- Apple-native embedding lookup on MPS
- Apple-safe FP8 safetensor fallback paths
- correct rotary runtime-buffer materialization after GGUF/meta injection, so the Apple GGUF path no longer leaves RoPE state on `meta`
- an experimental native Apple `sched_ext` module for `balance_serve` when built with `USE_BALANCE_SERVE=1`
- optional `apple-mlx` extra for Apple-specific acceleration work

## Known Limitations

- Apple support is **Experimental**
- CUDA-only features such as CUDA graphs, Marlin, and FlashInfer are not available on MPS
- Apple `balance_serve` now has an experimental native `sched_ext` path, but the restored archived `csrc/balance_serve` backend is still not a validated full-featured MPS-native implementation
- for **fine-tuning on a Mac**, the practical path today is still plain **LLaMA-Factory on MPS** rather than `USE_KT=1`
- TinyLlama is the recommended first validation target; larger models still depend heavily on unified memory size, GGUF choice, and overall quantization footprint

## Installation Guide

### 1. Prerequisites

- Apple Silicon Mac (`arm64`)
- macOS 14 or newer recommended
- Xcode Command Line Tools
- Miniconda or Anaconda

Install Xcode Command Line Tools if needed:

```bash
xcode-select --install
```

### 2. Create a Conda Environment

```bash
conda create -n ktransformers-mps python=3.12
conda activate ktransformers-mps
```

### 3. Install PyTorch with MPS Support

Install the standard macOS PyTorch wheels:

```bash
pip install --upgrade pip setuptools wheel
pip install torch torchvision torchaudio numpy safetensors
```

Verify MPS is available:

```bash
python - <<'PY'
import torch
print("torch =", torch.__version__)
print("mps available =", torch.backends.mps.is_available())
PY
```

### 4. Clone the Repository

```bash
git clone https://github.com/kvcache-ai/ktransformers.git
cd ktransformers
git submodule update --init --recursive
```

### 5. Install `kt-sft` for Apple

The Apple path lives in `kt-sft`. Build from source so the Apple-native extension selection is resolved locally.

```bash
cd kt-sft
KTRANSFORMERS_FORCE_BUILD=TRUE pip install -e ".[apple-mlx]" --no-build-isolation
```

If you do not want the optional MLX extra:

```bash
KTRANSFORMERS_FORCE_BUILD=TRUE pip install -e . --no-build-isolation
```

If you also want the experimental native Apple `sched_ext` for `balance_serve`, add `USE_BALANCE_SERVE=1` during install:

```bash
USE_BALANCE_SERVE=1 KTRANSFORMERS_FORCE_BUILD=TRUE pip install -e ".[apple-mlx]" --no-build-isolation
```

### 6. Verify the Install

```bash
python - <<'PY'
import torch
from ktransformers.local_chat import local_chat

print("mps available =", torch.backends.mps.is_available())
print("local_chat import ok")
PY
```

## Quick Smoke Test on Apple

Use a very small Llama-family model first so you can validate the MPS path before trying larger models.

### 1. Download TinyLlama and a GGUF

```bash
pip install "huggingface_hub[cli]"

cd /path/to/ktransformers
mkdir -p models/TinyLlama models/TinyLlama-GGUF

huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --local-dir ./models/TinyLlama

huggingface-cli download TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF \
  tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
  --local-dir ./models/TinyLlama-GGUF
```

### 2. Run `local_chat` on MPS

At the moment, the most reliable Apple entrypoint is to call `local_chat()` directly from Python.

```bash
cd /path/to/ktransformers

PYTHONPATH=kt-sft python -c '
from ktransformers.local_chat import local_chat

local_chat(
    model_path="./models/TinyLlama",
    model_config_path="./models/TinyLlama",
    gguf_path="./models/TinyLlama-GGUF",
    optimize_config_path="./kt-sft/ktransformers/optimize/optimize_rules/mps/TinyLlama-smoke.yaml",
    device="mps",
    cpu_infer=1,
    max_new_tokens=64,
    use_cuda_graph=False,
    deterministic_smoke=True,
    seed=0,
)
'
```

You should see weights load to `mps`, then get a `Chat:` prompt. Deterministic smoke mode is recommended for Apple validation because it keeps the first response repeatable while you are checking the MPS path.

### 3. Run a One-Shot Piped Smoke Test

For quick verification, use a single prompt over stdin:

```bash
cd /path/to/ktransformers

printf 'hello\n' | PYTHONPATH=kt-sft python -c '
from ktransformers.local_chat import local_chat

local_chat(
    model_path="./models/TinyLlama",
    model_config_path="./models/TinyLlama",
    gguf_path="./models/TinyLlama-GGUF",
    optimize_config_path="./kt-sft/ktransformers/optimize/optimize_rules/mps/TinyLlama-smoke.yaml",
    device="mps",
    cpu_infer=1,
    max_new_tokens=16,
    use_cuda_graph=False,
    deterministic_smoke=True,
    seed=0,
)
'
```

This one-shot path now exits cleanly after the prompt instead of raising `EOFError`.

## Verifying the Apple GGUF Path

If you want to confirm the Apple path is healthy beyond visible text output, use the TinyLlama debug utilities.

### 1. Check for Finite Prefill and Decode Logits

```bash
cd /path/to/ktransformers

python kt-sft/scripts/compare_tinyllama_logits.py \
  --model-path ./models/TinyLlama \
  --model-config-path ./models/TinyLlama \
  --gguf-path ./models/TinyLlama-GGUF \
  --prompt hello \
  --device mps \
  --optimize-config-path ./kt-sft/ktransformers/optimize/optimize_rules/mps/TinyLlama-smoke.yaml \
  --compare-rule-path ./kt-sft/ktransformers/optimize/optimize_rules/mps/TinyLlama-smoke-torch.yaml \
  --compare-transformers
```

Healthy output should show:

- `prefill finite: True`
- `decode finite: True`
- `first_token_equal=True`

### 2. Check That RoPE and Prefill Stay Finite

```bash
cd /path/to/ktransformers

python kt-sft/scripts/trace_tinyllama_prefill.py \
  --model-path ./models/TinyLlama \
  --model-config-path ./models/TinyLlama \
  --gguf-path ./models/TinyLlama-GGUF \
  --prompt hello \
  --device mps \
  --optimize-config-path ./kt-sft/ktransformers/optimize/optimize_rules/mps/TinyLlama-smoke.yaml \
  --compare-rule-path ./kt-sft/ktransformers/optimize/optimize_rules/mps/TinyLlama-smoke-torch.yaml \
  --compare-transformers
```

Healthy output should show:

- `first non-finite module: none`
- `first non-finite attention stage: none`
- finite `query_states_post_rope`

If these checks pass and the smoke reply is sane text instead of `<unk>` garbage, the current Apple GGUF path is in a good state.

## Running DeepSeek-V2-Lite on Apple

After the TinyLlama smoke test passes, move to a real supported model such as **DeepSeek-V2-Lite**.

### 1. Download the Model Config and GGUF

```bash
cd /path/to/ktransformers
mkdir -p DeepSeek-V2-Lite-Chat DeepSeek-V2-Lite-Chat-GGUF

huggingface-cli download deepseek-ai/DeepSeek-V2-Lite-Chat \
  --local-dir ./DeepSeek-V2-Lite-Chat

huggingface-cli download mradermacher/DeepSeek-V2-Lite-GGUF \
  DeepSeek-V2-Lite.Q4_K_M.gguf \
  --local-dir ./DeepSeek-V2-Lite-Chat-GGUF
```

### 2. Start `local_chat`

For supported architectures, Apple optimize rules are auto-selected when the device resolves to MPS.

```bash
cd /path/to/ktransformers

PYTHONPATH=kt-sft python -c '
from ktransformers.local_chat import local_chat

local_chat(
    model_path="./DeepSeek-V2-Lite-Chat",
    model_config_path="./DeepSeek-V2-Lite-Chat",
    gguf_path="./DeepSeek-V2-Lite-Chat-GGUF",
    device="auto",
    cpu_infer=4,
    max_new_tokens=128,
    use_cuda_graph=False,
)
'
```

On Apple Silicon, `device="auto"` resolves to `mps` when MPS is available. TinyLlama is still the recommended first check before trying this larger GGUF path.

## Recommended Settings on Apple

- Prefer **Q4_K_M** or similarly compact GGUFs first
- Start with **smaller `max_new_tokens`** such as `64` or `128`
- Keep `cpu_infer` conservative; a good first guess is **performance cores minus 2**
- Prefer **FP16** runtime behavior on MPS
- Use a dedicated environment for KTransformers rather than mixing it with a separate LLaMA-Factory environment
- Use `deterministic_smoke=True` when validating the Apple path, even if you later switch back to normal interactive behavior

## Troubleshooting

### 1. `torch.backends.mps.is_available()` is `False`

- Make sure you are on an **Apple Silicon** Mac
- Reinstall the standard macOS PyTorch wheels
- Confirm Xcode Command Line Tools are installed

### 2. Import errors during startup

Use a clean environment and reinstall:

```bash
cd /path/to/ktransformers/kt-sft
KTRANSFORMERS_FORCE_BUILD=TRUE pip install -e ".[apple-mlx]" --no-build-isolation
```

### 3. Model starts but runs out of memory

- Use a smaller GGUF
- Reduce `max_new_tokens`
- Try a smaller model first
- Avoid starting with DeepSeek-V3-class models on low-memory Macs

### 4. Model config and GGUF do not match

KTransformers needs:

- a Hugging Face model directory for **config/tokenizer**
- a GGUF directory containing weights for the **same model family**

Do not point `model_path` and `gguf_path` at unrelated models.

### 5. The model responds with broken text or `<unk>` tokens

Start with the TinyLlama deterministic smoke path in this guide before debugging a larger model. If TinyLlama is broken:

- run `compare_tinyllama_logits.py` and confirm prefill/decode are finite
- run `trace_tinyllama_prefill.py` and confirm there is no non-finite attention stage
- make sure you are using the MPS TinyLlama smoke rule from this guide

## Fine-Tuning on Apple

If your goal is **LoRA fine-tuning on a Mac**, the practical path today is:

- run **LLaMA-Factory on MPS**
- keep `use_kt: false`
- use KTransformers on Apple primarily for **inference/testing**

This keeps the Apple experience stable while KTransformers-native fine-tuning on MPS continues to mature.
