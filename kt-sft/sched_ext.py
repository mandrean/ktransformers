from __future__ import annotations

import os
import pickle
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import torch


Token = int
QueryID = int
TokenLength = int
PrefillTask = tuple[QueryID, TokenLength, TokenLength]


def _device_count_for_backend(backend: str) -> int:
    if backend == "cpu":
        return 1
    if backend == "mps":
        return 1 if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else 0
    if backend == "cuda":
        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    return 0


def _device_for_backend(backend: str, index: int) -> str:
    if backend == "mps":
        return "mps"
    if backend == "cpu":
        return "cpu"
    return f"{backend}:{index}"


class ModelSettings:
    def __init__(self) -> None:
        self.model_path = ""
        self.params_count = 0
        self.layer_count = 0
        self.num_k_heads = 0
        self.k_head_dim = 0
        self.bytes_per_params = 0.0
        self.bytes_per_kv_cache_element = 0.0

    def params_size(self) -> int:
        return int(self.params_count * self.bytes_per_params)

    def bytes_per_token_kv_cache(self) -> int:
        return int(
            self.bytes_per_kv_cache_element * self.num_k_heads * self.k_head_dim
        )


class SampleOptions:
    def __init__(self) -> None:
        self.temperature = 1.0
        self.top_p = 1.0


class Settings:
    def __init__(self) -> None:
        self.model_name = ""
        self.quant_type = ""
        self.model_settings = ModelSettings()
        self.page_size = 256
        self.gpu_device_id: list[int] = [0]
        self.gpu_memory_size = 0
        self.memory_utilization_percentage = 1.0
        self.max_batch_size = 1
        self.recommended_chunk_prefill_token_count = 1
        self.sample_options = SampleOptions()
        self.sched_metrics_port = 0
        self.gpu_only = False
        self.use_self_defined_head_dim = False
        self.self_defined_head_dim = 0
        self.full_kv_cache_on_each_gpu = False
        self.k_cache_on = True
        self.v_cache_on = True
        self.kvc2_config_path = ""
        self.kvc2_root_path = ""
        self.memory_pool_size_GB = 0.0
        self.evict_count = 0
        self.strategy_name = ""
        self.kvc2_metrics_port = 0
        self.load_from_disk = False
        self.save_to_disk = False
        self.accelerator_backend = "cuda"

        self.gpu_device_count = 0
        self.total_kvcache_pages: Optional[int] = None
        self.devices: list[str] = []

    def auto_derive(self) -> None:
        backend = self.accelerator_backend or "cuda"
        self.gpu_device_count = len(self.gpu_device_id) or 1
        if backend == "mps":
            self.gpu_device_id = [0]
            self.gpu_device_count = 1
        available = _device_count_for_backend(backend)
        if available < self.gpu_device_count:
            raise RuntimeError(
                f"Not enough {backend} devices available: need {self.gpu_device_count}, have {available}"
            )
        self.devices = [
            _device_for_backend(backend, idx) for idx in range(self.gpu_device_count)
        ]

        head_per_device = self.model_settings.num_k_heads
        if not self.full_kv_cache_on_each_gpu and self.gpu_device_count > 0:
            if self.model_settings.num_k_heads % self.gpu_device_count != 0:
                raise RuntimeError(
                    f"num_k_heads {self.model_settings.num_k_heads} is not divisible by gpu_device_count {self.gpu_device_count}"
                )
            head_per_device = self.model_settings.num_k_heads // self.gpu_device_count

        gpu_memory_available = int(
            self.gpu_memory_size * self.memory_utilization_percentage
        )
        kv_cache_on_count = int(bool(self.k_cache_on)) + int(bool(self.v_cache_on))
        if kv_cache_on_count == 0:
            kv_cache_on_count = 1

        bytes_per_page = (
            kv_cache_on_count
            * head_per_device
            * (
                self.self_defined_head_dim
                if self.use_self_defined_head_dim
                else self.model_settings.k_head_dim
            )
            * self.model_settings.bytes_per_kv_cache_element
            * self.page_size
            * self.model_settings.layer_count
        )
        if bytes_per_page <= 0:
            raise RuntimeError("Unable to derive total_kvcache_pages from zero-sized model settings")

        max_pages = max(1, gpu_memory_available // int(bytes_per_page))
        if self.total_kvcache_pages is None:
            self.total_kvcache_pages = max_pages
        elif self.total_kvcache_pages > max_pages:
            raise RuntimeError(
                f"total_kvcache_pages {self.total_kvcache_pages} exceeds max supported {max_pages}"
            )


class BatchQueryTodo:
    def __init__(self) -> None:
        self.query_ids: list[QueryID] = []
        self.query_tokens: list[torch.Tensor] = []
        self.query_lengths: list[TokenLength] = []
        self.block_indexes: list[torch.Tensor] = []
        self.attn_masks: Optional[torch.Tensor] = None
        self.rope_ranges: Optional[torch.Tensor] = None
        self.sample_options: list[SampleOptions] = []
        self.prefill_mini_batches: list[PrefillTask] = []
        self.decode_mini_batches: list[list[QueryID]] = []
        self.stop_criteria: list[list[list[int]]] = []

    def debug(self) -> str:
        return f"BatchQueryTodo(query_ids={self.query_ids})"

    def empty(self) -> bool:
        return not self.prefill_mini_batches and not self.decode_mini_batches


class QueryUpdate:
    def __init__(self) -> None:
        self.id = 0
        self.ok = True
        self.is_prefill = True
        self.decode_done = False
        self.active_position = 0
        self.generated_token = 0

    def debug(self) -> str:
        return (
            "QueryUpdate("
            f"id={self.id}, ok={self.ok}, is_prefill={self.is_prefill}, "
            f"decode_done={self.decode_done}, active_position={self.active_position}, "
            f"generated_token={self.generated_token})"
        )


class InferenceContext:
    def __init__(self) -> None:
        self.k_cache: list[torch.Tensor] = []
        self.v_cache: list[torch.Tensor] = []


class QueryAdd:
    def __init__(self) -> None:
        self.query_token: list[Token] = []
        self.query_length = 0
        self.estimated_length = 0
        self.sample_options = SampleOptions()
        self.user_id = -1
        self.SLO_TTFT_ms = int(1e9)
        self.SLO_TBT_ms = int(1e9)
        self.stop_criteria: list[list[int]] = []

    def serialize(self) -> bytes:
        return pickle.dumps(self)

    @staticmethod
    def deserialize(input_bytes: bytes) -> "QueryAdd":
        return pickle.loads(input_bytes)


@dataclass
class _ActiveQuery:
    id: QueryID
    query_tensor: torch.Tensor
    query_length: int
    estimated_length: int
    block_index: torch.Tensor
    sample_options: SampleOptions
    stop_criteria: list[list[int]]
    active_position: int = 0
    status: str = "prefill"
    arrival_order: int = 0


class Scheduler:
    def __init__(self) -> None:
        self.settings = Settings()
        self._queries: dict[int, _ActiveQuery] = {}
        self._next_query_id: int = 1
        self._arrival_order: int = 0
        self._free_blocks: list[int] = []
        self._context = InferenceContext()
        self._lock = threading.RLock()
        self._stop_event = threading.Event()

    def init(self, settings: Settings) -> None:
        with self._lock:
            self.settings = settings
            self.settings.auto_derive()
            total_pages = int(self.settings.total_kvcache_pages or 1)
            self._free_blocks = list(range(total_pages))
            self._queries.clear()
            self._next_query_id = 1
            self._arrival_order = 0
            self._context = self._create_inference_context()
            if self.settings.load_from_disk:
                self._load_caches()

    def run(self) -> None:
        while not self._stop_event.wait(0.1):
            pass

    def stop(self) -> None:
        with self._lock:
            if self.settings.save_to_disk:
                self._save_caches()
        self._stop_event.set()

    def add_query(self, query: QueryAdd) -> QueryID:
        with self._lock:
            query_id = self._next_query_id
            self._next_query_id += 1
            self._arrival_order += 1

            estimated_length = max(int(query.estimated_length), int(query.query_length), 1)
            query_tensor = torch.zeros((estimated_length,), dtype=torch.int32)
            if query.query_token:
                query_tensor[: len(query.query_token)] = torch.tensor(
                    query.query_token, dtype=torch.int32
                )

            block_count = max(
                1,
                (estimated_length + int(self.settings.page_size) - 1)
                // int(self.settings.page_size),
            )
            if len(self._free_blocks) < block_count:
                raise RuntimeError(
                    f"Not enough KV-cache blocks available for query {query_id}: need {block_count}, have {len(self._free_blocks)}"
                )

            block_values = [self._free_blocks.pop(0) for _ in range(block_count)]
            block_index = torch.tensor(block_values, dtype=torch.int32)
            status = "decode" if query.query_length == 0 else "prefill"
            self._queries[query_id] = _ActiveQuery(
                id=query_id,
                query_tensor=query_tensor,
                query_length=int(query.query_length),
                estimated_length=estimated_length,
                block_index=block_index,
                sample_options=query.sample_options,
                stop_criteria=query.stop_criteria,
                status=status,
                arrival_order=self._arrival_order,
            )
            return query_id

    def cancel_query(self, query_id: QueryID) -> None:
        with self._lock:
            query = self._queries.pop(query_id, None)
            if query is not None:
                self._release_blocks(query.block_index)

    # Keep compatibility with the archived native extension API used by sched_rpc.
    def cancel(self, query_id: QueryID) -> None:
        self.cancel_query(query_id)

    def update_last_batch(self, updates: list[QueryUpdate]) -> BatchQueryTodo:
        with self._lock:
            for update in updates:
                query = self._queries.get(update.id)
                if query is None:
                    continue
                query.active_position = int(update.active_position)
                if 0 <= query.active_position < query.estimated_length:
                    query.query_tensor[query.active_position] = int(update.generated_token)

                if update.decode_done or query.active_position >= query.estimated_length - 1:
                    query.status = "done"
                    self._release_blocks(query.block_index)
                    del self._queries[query.id]
                    continue

                if update.is_prefill and query.active_position < query.query_length:
                    query.status = "prefill"
                else:
                    query.status = "decode"

            return self._build_batch()

    def get_inference_context(self) -> InferenceContext:
        return self._context

    def _build_batch(self) -> BatchQueryTodo:
        batch = BatchQueryTodo()
        active_queries = sorted(
            self._queries.values(), key=lambda query: (query.arrival_order, query.id)
        )

        max_prefill_tasks = 2
        chunk_size = max(int(self.settings.recommended_chunk_prefill_token_count or 1), 1)
        prefill_queries: list[_ActiveQuery] = []
        decode_queries: list[_ActiveQuery] = []

        for query in active_queries:
            if query.status == "prefill" and len(prefill_queries) < max_prefill_tasks:
                prefill_queries.append(query)
                continue
            if query.status == "decode":
                decode_queries.append(query)

        remaining_decode_slots = max(int(self.settings.max_batch_size) - len(prefill_queries), 0)
        decode_queries = decode_queries[:remaining_decode_slots]

        selected: list[_ActiveQuery] = prefill_queries + decode_queries
        if not selected:
            return batch

        selected_decode_ids: list[int] = []
        for query in selected:
            batch.query_ids.append(query.id)
            batch.query_tokens.append(query.query_tensor.clone())
            batch.query_lengths.append(query.query_length)
            batch.block_indexes.append(query.block_index.clone())
            batch.sample_options.append(query.sample_options)
            batch.stop_criteria.append(query.stop_criteria)

        for query in prefill_queries:
            remaining_prompt = max(query.query_length - query.active_position, 0)
            if remaining_prompt <= 0:
                query.status = "decode"
                continue
            length = min(remaining_prompt, chunk_size)
            batch.prefill_mini_batches.append((query.id, query.active_position, length))

        for query in decode_queries:
            selected_decode_ids.append(query.id)

        if selected_decode_ids:
            batch.decode_mini_batches.append(selected_decode_ids)

        return batch

    def _create_inference_context(self) -> InferenceContext:
        context = InferenceContext()
        backend = self.settings.accelerator_backend or "cuda"
        dtype = torch.float16 if backend == "mps" else torch.bfloat16
        page_count = int(self.settings.total_kvcache_pages or 1)
        layer_count = int(self.settings.model_settings.layer_count)
        num_heads = int(self.settings.model_settings.num_k_heads)
        head_dim = int(
            self.settings.self_defined_head_dim
            if self.settings.use_self_defined_head_dim
            else self.settings.model_settings.k_head_dim
        )
        device_count = max(int(self.settings.gpu_device_count), 1)

        for device_idx in range(device_count):
            device = _device_for_backend(backend, device_idx)
            if self.settings.k_cache_on:
                context.k_cache.append(
                    torch.zeros(
                        (layer_count, page_count, int(self.settings.page_size), num_heads, head_dim),
                        dtype=dtype,
                        device=device,
                    )
                )
            if self.settings.v_cache_on:
                context.v_cache.append(
                    torch.zeros(
                        (layer_count, page_count, int(self.settings.page_size), num_heads, head_dim),
                        dtype=dtype,
                        device=device,
                    )
                )
        return context

    def _cache_file(self, cache_name: str, index: int) -> str:
        root = self.settings.kvc2_root_path or "."
        os.makedirs(root, exist_ok=True)
        return os.path.join(root, f"sched_ext_{cache_name}_{index}.pt")

    def _save_caches(self) -> None:
        for index, tensor in enumerate(self._context.k_cache):
            torch.save(tensor.detach().cpu(), self._cache_file("k_cache", index))
        for index, tensor in enumerate(self._context.v_cache):
            torch.save(tensor.detach().cpu(), self._cache_file("v_cache", index))

    def _load_caches(self) -> None:
        for index, tensor in enumerate(self._context.k_cache):
            path = self._cache_file("k_cache", index)
            if os.path.exists(path):
                loaded = torch.load(path, map_location="cpu")
                tensor.copy_(loaded.to(device=tensor.device, dtype=tensor.dtype))
        for index, tensor in enumerate(self._context.v_cache):
            path = self._cache_file("v_cache", index)
            if os.path.exists(path):
                loaded = torch.load(path, map_location="cpu")
                tensor.copy_(loaded.to(device=tensor.device, dtype=tensor.dtype))

    def _release_blocks(self, block_index: torch.Tensor) -> None:
        for block in block_index.tolist():
            if block not in self._free_blocks:
                self._free_blocks.append(int(block))
        self._free_blocks.sort()


def create_scheduler(settings: Settings) -> Scheduler:
    scheduler = Scheduler()
    scheduler.init(settings)
    return scheduler
