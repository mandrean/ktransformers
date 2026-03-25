from __future__ import annotations

import importlib
import os
from pathlib import Path
import socket
import subprocess
import sys
import textwrap
import time

import pytest
import torch
import zmq

import sched_ext
from ktransformers.server.balance_serve.inference.model_runner import ModelRunner


def _test_backend() -> str:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _kt_sft_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _free_tcp_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start_native_sched_rpc_server(port: int, cache_root: Path) -> subprocess.Popen[str]:
    server_code = textwrap.dedent(
        f"""
        import argparse
        import sched_ext
        from ktransformers.server.balance_serve.sched_rpc import start_server

        settings = sched_ext.Settings()
        settings.model_name = "test-model"
        settings.quant_type = "BF16"
        settings.page_size = 4
        settings.gpu_device_id = [0]
        settings.gpu_memory_size = 1_000_000
        settings.memory_utilization_percentage = 1.0
        settings.max_batch_size = 4
        settings.recommended_chunk_prefill_token_count = 2
        settings.k_cache_on = True
        settings.v_cache_on = True
        settings.accelerator_backend = "mps"
        settings.kvc2_root_path = {str(cache_root)!r}
        settings.model_settings.layer_count = 2
        settings.model_settings.num_k_heads = 2
        settings.model_settings.k_head_dim = 4
        settings.model_settings.bytes_per_kv_cache_element = 2
        settings.total_kvcache_pages = 2
        settings.auto_derive()

        start_server(settings, argparse.Namespace(sched_port={port}))
        """
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_kt_sft_root())] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["PYTHONUNBUFFERED"] = "1"
    return subprocess.Popen(
        [sys.executable, "-c", server_code],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )


def _make_settings(tmp_path, backend: str | None = None, *, load_from_disk: bool = False, save_to_disk: bool = False):
    backend = backend or _test_backend()
    settings = sched_ext.Settings()
    settings.model_name = "test-model"
    settings.quant_type = "BF16"
    settings.page_size = 4
    settings.gpu_device_id = [0]
    settings.gpu_memory_size = 1_000_000
    settings.memory_utilization_percentage = 1.0
    settings.max_batch_size = 4
    settings.recommended_chunk_prefill_token_count = 2
    settings.k_cache_on = True
    settings.v_cache_on = True
    settings.accelerator_backend = backend
    settings.kvc2_root_path = str(tmp_path)
    settings.load_from_disk = load_from_disk
    settings.save_to_disk = save_to_disk

    settings.model_settings.layer_count = 2
    settings.model_settings.num_k_heads = 2
    settings.model_settings.k_head_dim = 4
    settings.model_settings.bytes_per_kv_cache_element = 2
    settings.total_kvcache_pages = 2
    return settings


def test_sched_ext_auto_derive_supports_mps_and_cpu(tmp_path):
    backend = _test_backend()
    settings = _make_settings(tmp_path, backend=backend)

    settings.auto_derive()

    assert settings.gpu_device_count == 1
    assert settings.devices == [backend]
    assert settings.total_kvcache_pages == 2


def test_sched_ext_scheduler_lifecycle_and_decode_transition(tmp_path):
    scheduler = sched_ext.create_scheduler(_make_settings(tmp_path))

    query = sched_ext.QueryAdd()
    query.query_token = [11, 12, 13]
    query.query_length = 3
    query.estimated_length = 6
    query.stop_criteria = [[99]]

    query_id = scheduler.add_query(query)

    first_batch = scheduler.update_last_batch([])
    assert first_batch.query_ids == [query_id]
    assert first_batch.prefill_mini_batches == [(query_id, 0, 2)]
    assert first_batch.decode_mini_batches == []

    prefill_update = sched_ext.QueryUpdate()
    prefill_update.id = query_id
    prefill_update.is_prefill = True
    prefill_update.active_position = 3
    prefill_update.generated_token = 42

    second_batch = scheduler.update_last_batch([prefill_update])
    assert second_batch.decode_mini_batches == [[query_id]]

    decode_update = sched_ext.QueryUpdate()
    decode_update.id = query_id
    decode_update.is_prefill = False
    decode_update.active_position = 4
    decode_update.generated_token = 99
    decode_update.decode_done = True

    final_batch = scheduler.update_last_batch([decode_update])
    assert final_batch.empty()


def test_sched_ext_persists_kvcache_payloads(tmp_path):
    backend = _test_backend()

    writer = sched_ext.create_scheduler(
        _make_settings(tmp_path, backend=backend, save_to_disk=True)
    )
    writer_context = writer.get_inference_context()
    writer_context.k_cache[0].fill_(1)
    writer_context.v_cache[0].fill_(2)
    writer.stop()

    reader = sched_ext.create_scheduler(
        _make_settings(tmp_path, backend=backend, load_from_disk=True)
    )
    reader_context = reader.get_inference_context()

    assert torch.all(reader_context.k_cache[0].cpu() == 1)
    assert torch.all(reader_context.v_cache[0].cpu() == 2)


def test_model_runner_disables_cuda_graphs_on_non_cuda_devices():
    backend = _test_backend()
    runner = ModelRunner(model=None, device=backend, use_cuda_graph=True)

    assert runner.use_cuda_graph is False
    assert runner.stream is None
    assert runner.cuda_graphs == [1]


def test_balance_serve_scheduler_rpc_module_imports_without_native_sched_ext():
    module = importlib.import_module("ktransformers.server.balance_serve.sched_rpc")

    assert hasattr(module, "SchedulerClient")


def test_sched_ext_native_import_survives_cold_process_when_built():
    module_path = Path(sched_ext.__file__)
    if module_path.suffix not in {".so", ".pyd"}:
        pytest.skip("sched_ext python fallback is active in this environment")

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_kt_sft_root())] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sched_ext; print(sched_ext.__file__)",
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.strip().endswith((".so", ".pyd"))


def test_sched_ext_native_extension_when_expected():
    if os.environ.get("KTRANSFORMERS_EXPECT_NATIVE_SCHED_EXT") != "1":
        pytest.skip("native sched_ext import is not required for this test run")

    assert Path(sched_ext.__file__).suffix in {".so", ".pyd"}


def test_sched_rpc_roundtrip_uses_native_apple_sched_ext(tmp_path):
    if Path(sched_ext.__file__).suffix not in {".so", ".pyd"}:
        pytest.skip("sched_ext python fallback is active in this environment")
    if _test_backend() != "mps":
        pytest.skip("Apple-native sched_ext roundtrip only runs on MPS")

    port = _free_tcp_port()
    server = _start_native_sched_rpc_server(port, tmp_path)
    try:
        time.sleep(1)
        from ktransformers.server.balance_serve.sched_rpc import SchedulerClient

        client = SchedulerClient(port)
        client.socket.setsockopt(zmq.RCVTIMEO, 2_000)
        client.socket.setsockopt(zmq.SNDTIMEO, 2_000)
        client.socket.setsockopt(zmq.LINGER, 0)

        query = sched_ext.QueryAdd()
        query.query_token = [11, 12, 13]
        query.query_length = 3
        query.estimated_length = 6

        query_id = client.add_query(query)
        batch = client.update_last_batch([])
        raw_context = client.get_inference_context_raw()
        rebuilt_context = client.rebuild_inferece_context(raw_context)

        assert batch.query_ids == [query_id]
        assert batch.prefill_mini_batches == [(query_id, 0, 2)]
        assert raw_context["status"] == "ok"
        assert len(rebuilt_context.k_cache) == 1
        assert len(rebuilt_context.v_cache) == 1
        assert rebuilt_context.k_cache[0].device.type == "mps"
        assert rebuilt_context.v_cache[0].device.type == "mps"
        assert tuple(rebuilt_context.k_cache[0].shape) == (2, 2, 4, 2, 4)
    finally:
        server.kill()
        server.wait()
