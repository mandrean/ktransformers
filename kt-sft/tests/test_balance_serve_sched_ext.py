from __future__ import annotations

import importlib
import os
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace
import time

import pytest
import torch
import zmq

import sched_ext
from ktransformers.server.balance_serve.inference.model_runner import ModelRunner
from ktransformers.server.balance_serve.scheduler_process import (
    NATIVE_SCHED_EXT_SUFFIXES,
    launch_scheduler_process,
)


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


def _close_client(client) -> None:
    client.socket.close()
    client.context.term()


def _configure_client_timeouts(client) -> None:
    client.socket.setsockopt(zmq.RCVTIMEO, 2_000)
    client.socket.setsockopt(zmq.SNDTIMEO, 2_000)
    client.socket.setsockopt(zmq.LINGER, 0)


def _wait_for_scheduler_client(port: int, timeout: float = 5.0):
    from ktransformers.server.balance_serve.sched_rpc import SchedulerClient

    deadline = time.time() + timeout
    last_error = None
    while time.time() < deadline:
        client = SchedulerClient(port)
        _configure_client_timeouts(client)
        try:
            client.get_inference_context_raw()
            return client
        except Exception as exc:  # pragma: no cover - timing-dependent
            last_error = exc
            _close_client(client)
            time.sleep(0.1)
    raise AssertionError(f"scheduler RPC server did not become ready: {last_error}")


def _wait_for_import_report(handle, timeout: float = 5.0) -> str:
    deadline = time.time() + timeout
    while time.time() < deadline:
        report = handle.read_import_report()
        if report:
            return report
        time.sleep(0.1)
    raise AssertionError("scheduler subprocess did not write a sched_ext import report")


def _launch_scheduler_server(
    tmp_path,
    *,
    load_from_disk: bool = False,
    save_to_disk: bool = False,
    require_native_extension: bool = False,
    total_kvcache_pages: int = 2,
):
    settings = _make_settings(
        tmp_path,
        load_from_disk=load_from_disk,
        save_to_disk=save_to_disk,
        total_kvcache_pages=total_kvcache_pages,
    )
    port = _free_tcp_port()
    handle = launch_scheduler_process(
        settings=settings,
        sched_port=port,
        require_native_extension=require_native_extension,
    )
    client = _wait_for_scheduler_client(port)
    return SimpleNamespace(handle=handle, client=client, port=port)


def _make_query(
    tokens: tuple[int, ...] = (11, 12, 13),
    *,
    estimated_length: int = 6,
) -> sched_ext.QueryAdd:
    query = sched_ext.QueryAdd()
    query.query_token = list(tokens)
    query.query_length = len(tokens)
    query.estimated_length = estimated_length
    return query


def _make_settings(
    tmp_path,
    backend: str | None = None,
    *,
    load_from_disk: bool = False,
    save_to_disk: bool = False,
    total_kvcache_pages: int = 2,
):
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
    settings.total_kvcache_pages = total_kvcache_pages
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
    if Path(sched_ext.__file__).suffix not in NATIVE_SCHED_EXT_SUFFIXES:
        pytest.skip("sched_ext python fallback is active in this environment")
    if _test_backend() != "mps":
        pytest.skip("Apple-native sched_ext roundtrip only runs on MPS")

    server = _launch_scheduler_server(tmp_path, require_native_extension=True)
    try:
        child_sched_ext_path = Path(_wait_for_import_report(server.handle))
        assert child_sched_ext_path.suffix in NATIVE_SCHED_EXT_SUFFIXES
        assert Path(server.handle.argv[0]).resolve() == Path(sys.executable).resolve()

        query_id = server.client.add_query(_make_query())
        batch = server.client.update_last_batch([])
        raw_context = server.client.get_inference_context_raw()
        rebuilt_context = server.client.rebuild_inferece_context(raw_context)

        assert batch.query_ids == [query_id]
        assert batch.prefill_mini_batches == [(query_id, 0, 2)]
        assert raw_context["status"] == "ok"
        assert len(rebuilt_context.k_cache) == 1
        assert len(rebuilt_context.v_cache) == 1
        assert rebuilt_context.k_cache[0].device.type == "mps"
        assert rebuilt_context.v_cache[0].device.type == "mps"
        assert tuple(rebuilt_context.k_cache[0].shape) == (2, 2, 4, 2, 4)
    finally:
        _close_client(server.client)
        server.handle.terminate()


def test_sched_rpc_cancel_query_handles_multiple_queued_queries(tmp_path):
    if Path(sched_ext.__file__).suffix not in NATIVE_SCHED_EXT_SUFFIXES:
        pytest.skip("sched_ext python fallback is active in this environment")
    if _test_backend() != "mps":
        pytest.skip("Apple-native sched_ext cancellation only runs on MPS")

    server = _launch_scheduler_server(
        tmp_path,
        require_native_extension=True,
        total_kvcache_pages=4,
    )
    try:
        query_id = server.client.add_query(_make_query((11, 12, 13), estimated_length=6))
        cancelled_query_id = server.client.add_query(
            _make_query((21, 22, 23), estimated_length=7)
        )
        server.client.cancel_query(cancelled_query_id)

        batch = server.client.update_last_batch([])

        assert batch.query_ids == [query_id]
        assert batch.prefill_mini_batches == [(query_id, 0, 2)]
        assert cancelled_query_id not in batch.query_ids
    finally:
        _close_client(server.client)
        server.handle.terminate()


def test_sched_rpc_persists_kvcache_payloads_across_process_restart(tmp_path):
    if Path(sched_ext.__file__).suffix not in NATIVE_SCHED_EXT_SUFFIXES:
        pytest.skip("sched_ext python fallback is active in this environment")
    if _test_backend() != "mps":
        pytest.skip("Apple-native sched_ext restart only runs on MPS")

    writer = _launch_scheduler_server(
        tmp_path,
        save_to_disk=True,
        require_native_extension=True,
    )
    try:
        writer.client.send_request(
            "debug_fill_inference_context",
            {"k_fill": 1, "v_fill": 2},
        )
        writer.client.send_request("stop_scheduler")
    finally:
        _close_client(writer.client)
        writer.handle.terminate()

    reader = _launch_scheduler_server(
        tmp_path,
        load_from_disk=True,
        require_native_extension=True,
    )
    try:
        child_sched_ext_path = Path(_wait_for_import_report(reader.handle))
        assert child_sched_ext_path.suffix in NATIVE_SCHED_EXT_SUFFIXES

        rebuilt_context = reader.client.rebuild_inferece_context(
            reader.client.get_inference_context_raw()
        )
        assert torch.all(rebuilt_context.k_cache[0].cpu() == 1)
        assert torch.all(rebuilt_context.v_cache[0].cpu() == 2)
    finally:
        _close_client(reader.client)
        reader.handle.terminate()
