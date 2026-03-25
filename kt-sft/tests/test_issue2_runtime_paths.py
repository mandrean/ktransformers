import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ktransformers.operators import attention as attention_mod
from ktransformers.operators import experts as experts_mod
from ktransformers.server.backend.interfaces import balance_serve as balance_mod
from ktransformers.util.model_runtime import resolve_default_serve_optimize_rule


class FakeExpertsBackend:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.device = kwargs["device"]
        FakeExpertsBackend.instances.append(self)

    def load(self, *args, **kwargs):
        return None

    def unload(self):
        return None


def test_ktransformers_experts_uses_keyword_wiring(monkeypatch):
    FakeExpertsBackend.instances.clear()
    monkeypatch.setitem(experts_mod.EXPERTS_MAP, "KExpertsMPS", FakeExpertsBackend)

    orig_module = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])
    experts_mod.KTransformersExperts(
        key="model.layers.0.mlp.experts",
        gguf_loader=object(),
        config=SimpleNamespace(),
        orig_module=orig_module,
        prefill_device="mps",
        prefill_op="KExpertsMPS",
        generate_device="mps",
        generate_op="KExpertsMPS",
        out_device="mps",
    )

    generate_backend, prefill_backend = FakeExpertsBackend.instances
    assert generate_backend.kwargs["n_routed_experts"] == 2
    assert generate_backend.kwargs["orig_module"] is orig_module
    assert generate_backend.kwargs["device"] == "mps"
    assert generate_backend.kwargs["out_device"] == "mps"
    assert prefill_backend.kwargs["n_routed_experts"] == 2
    assert prefill_backend.kwargs["orig_module"] is orig_module


def test_ktransformers_experts_v2_uses_keyword_wiring(monkeypatch):
    FakeExpertsBackend.instances.clear()
    monkeypatch.setitem(experts_mod.EXPERTS_MAP, "KExpertsMPS", FakeExpertsBackend)

    orig_module = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])
    experts_mod.KTransformersExpertsV2(
        key="model.layers.0.mlp.experts",
        gguf_loader=object(),
        config=SimpleNamespace(),
        orig_module=orig_module,
        prefill_device="mps",
        prefill_op="KExpertsMPS",
        generate_device="mps",
        generate_op="KExpertsMPS",
        out_device="mps",
    )

    generate_backend, prefill_backend = FakeExpertsBackend.instances
    assert generate_backend.kwargs["n_routed_experts"] == 2
    assert prefill_backend.kwargs["n_routed_experts"] == 2
    assert generate_backend.kwargs["orig_module"] is orig_module
    assert prefill_backend.kwargs["orig_module"] is orig_module


def test_attention_forward_uses_active_tensor_device(monkeypatch):
    attn = object.__new__(attention_mod.KDeepseekV2Attention)
    attn.forward_xpu = lambda *args, **kwargs: "xpu"
    attn.forward_windows = lambda *args, **kwargs: "fallback"
    attn.forward_linux_triton = lambda *args, **kwargs: "triton"
    attn.forward_linux_flashinfer = lambda *args, **kwargs: "flashinfer"

    monkeypatch.setattr(attention_mod, "get_compute_capability", lambda: 9)
    monkeypatch.setattr(attention_mod, "flashinfer_enabled", False)
    monkeypatch.setattr(attention_mod.device_manager, "gpu_vendor", attention_mod.GPUVendor.NVIDIA)

    mps_hidden_states = SimpleNamespace(device=SimpleNamespace(type="mps"))
    xpu_hidden_states = SimpleNamespace(device=SimpleNamespace(type="xpu"))
    cuda_hidden_states = SimpleNamespace(device=SimpleNamespace(type="cuda"))

    assert attn.forward(mps_hidden_states) == "fallback"
    assert attn.forward(xpu_hidden_states) == "xpu"
    assert attn.forward(cuda_hidden_states) == "triton"


def test_balance_serve_resolves_mps_serve_rules():
    assert resolve_default_serve_optimize_rule("DeepseekV2ForCausalLM", "mps").endswith(
        "optimize_rules/mps/DeepSeek-V2-Chat-serve.yaml"
    )
    assert resolve_default_serve_optimize_rule("DeepseekV3ForCausalLM", "mps").endswith(
        "optimize_rules/mps/DeepSeek-V3-Chat-serve.yaml"
    )
    assert resolve_default_serve_optimize_rule("Qwen2MoeForCausalLM", "mps").endswith(
        "optimize_rules/mps/Qwen2-serve.yaml"
    )
    assert resolve_default_serve_optimize_rule("Qwen3MoeForCausalLM", "mps").endswith(
        "optimize_rules/mps/Qwen3Moe-serve.yaml"
    )


class _FakeTokenizer:
    pass


class _FakeSchedulerClient:
    def __init__(self, port: int):
        self.port = port
        self.closed = False

    def close(self):
        self.closed = True


class _FakeQueue:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class _FakeEvent:
    def __init__(self):
        self.wait_calls = 0

    def wait(self, timeout=None):
        self.wait_calls += 1
        return True

    def set(self):
        return None


class _FakeProcess:
    def __init__(self, *args, **kwargs):
        self.started = False
        self.terminated = False
        self.join_calls = 0
        self.kill_calls = 0
        self.pid = 4242

    def start(self):
        self.started = True

    def is_alive(self):
        return self.started and not self.terminated and self.kill_calls == 0

    def terminate(self):
        self.terminated = True

    def join(self, timeout=None):
        self.join_calls += 1

    def kill(self):
        self.kill_calls += 1
        self.terminated = True


class _FakeContext:
    def __init__(self):
        self.processes = []
        self.queue_obj = _FakeQueue()
        self.events = []

    def Queue(self, maxsize=0):
        return self.queue_obj

    def Event(self):
        event = _FakeEvent()
        self.events.append(event)
        return event

    def Process(self, *args, **kwargs):
        process = _FakeProcess(*args, **kwargs)
        self.processes.append(process)
        return process


class _FakeSchedProcessHandle:
    def __init__(self):
        self.process = SimpleNamespace(pid=5151)
        self.terminate_calls = 0

    def terminate(self):
        self.terminate_calls += 1


def _make_balance_args(tmp_path):
    return SimpleNamespace(
        model_dir=str(tmp_path),
        device="mps",
        use_cuda_graph=False,
        sched_port=12345,
        log_dir=str(tmp_path),
        max_new_tokens=16,
        temperature=1.0,
        top_p=1.0,
    )


def _build_balance_interface(monkeypatch, tmp_path):
    fake_ctx = _FakeContext()
    fake_sched_handle = _FakeSchedProcessHandle()
    fake_launch_calls = []
    fake_atexit = []
    fake_signals = []

    monkeypatch.setattr(
        balance_mod.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: _FakeTokenizer(),
    )
    monkeypatch.setattr(balance_mod, "SchedulerClient", _FakeSchedulerClient)
    monkeypatch.setattr(balance_mod.mp, "get_context", lambda _: fake_ctx)
    monkeypatch.setattr(balance_mod.atexit, "register", lambda fn: fake_atexit.append(fn))
    monkeypatch.setattr(
        balance_mod.signal,
        "signal",
        lambda sig, handler: fake_signals.append((sig, handler)),
    )

    def _fake_launch_scheduler_process(**kwargs):
        fake_launch_calls.append(kwargs)
        return fake_sched_handle

    monkeypatch.setattr(balance_mod, "launch_scheduler_process", _fake_launch_scheduler_process)
    monkeypatch.setenv("KTRANSFORMERS_EXPECT_NATIVE_SCHED_EXT", "1")

    interface = balance_mod.BalanceServeInterface(_make_balance_args(tmp_path))
    return SimpleNamespace(
        interface=interface,
        fake_ctx=fake_ctx,
        fake_sched_handle=fake_sched_handle,
        fake_launch_calls=fake_launch_calls,
        fake_atexit=fake_atexit,
        fake_signals=fake_signals,
    )


def test_balance_serve_interface_close_is_idempotent(monkeypatch, tmp_path):
    state = _build_balance_interface(monkeypatch, tmp_path)
    interface = state.interface

    assert state.fake_launch_calls[0]["main_args"] is interface.args
    assert state.fake_launch_calls[0]["require_native_extension"] is True
    assert Path(interface.broadcast_endpoint).exists()

    interface.close()
    interface.close()

    assert state.fake_ctx.processes[0].started is True
    assert state.fake_ctx.processes[0].terminated is True
    assert state.fake_ctx.processes[0].join_calls >= 1
    assert state.fake_sched_handle.terminate_calls == 1
    assert interface.sched_client.closed is True
    assert state.fake_ctx.queue_obj.closed is True
    assert not Path(interface.broadcast_endpoint).exists()


def test_balance_serve_interface_lifespan_closes_runtime(monkeypatch, tmp_path):
    state = _build_balance_interface(monkeypatch, tmp_path)
    interface = state.interface
    cancellation = {"seen": False}

    async def fake_queue_proxy():
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancellation["seen"] = True
            raise

    interface.queue_proxy = fake_queue_proxy

    async def exercise():
        async with interface.lifespan(None):
            await asyncio.sleep(0)

    asyncio.run(exercise())

    assert cancellation["seen"] is True
    assert state.fake_sched_handle.terminate_calls == 1
    assert interface.sched_client.closed is True
