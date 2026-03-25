from __future__ import annotations

from dataclasses import dataclass
import os
import pickle
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Mapping

import sched_ext


NATIVE_SCHED_EXT_SUFFIXES = {".so", ".pyd"}
_NATIVE_IMPORT_ENV = "KTRANSFORMERS_EXPECT_NATIVE_SCHED_EXT"
_IMPORT_REPORT_ENV = "KTRANSFORMERS_SCHED_EXT_IMPORT_REPORT"
_SETTINGS_FIELDS = (
    "model_name",
    "quant_type",
    "page_size",
    "gpu_device_id",
    "gpu_memory_size",
    "memory_utilization_percentage",
    "max_batch_size",
    "recommended_chunk_prefill_token_count",
    "sched_metrics_port",
    "gpu_only",
    "use_self_defined_head_dim",
    "self_defined_head_dim",
    "full_kv_cache_on_each_gpu",
    "k_cache_on",
    "v_cache_on",
    "kvc2_config_path",
    "kvc2_root_path",
    "memory_pool_size_GB",
    "evict_count",
    "strategy_name",
    "kvc2_metrics_port",
    "load_from_disk",
    "save_to_disk",
    "accelerator_backend",
    "total_kvcache_pages",
)
_MODEL_SETTINGS_FIELDS = (
    "model_path",
    "params_count",
    "layer_count",
    "num_k_heads",
    "k_head_dim",
    "bytes_per_params",
    "bytes_per_kv_cache_element",
)
_SAMPLE_OPTIONS_FIELDS = ("temperature", "top_p")


def sched_ext_is_native_import() -> bool:
    return Path(sched_ext.__file__).suffix in NATIVE_SCHED_EXT_SUFFIXES


def maybe_enforce_native_sched_ext() -> None:
    if os.environ.get(_NATIVE_IMPORT_ENV) != "1":
        return
    if not sched_ext_is_native_import():
        raise RuntimeError(
            f"{_NATIVE_IMPORT_ENV}=1 requires compiled sched_ext, got {sched_ext.__file__}"
        )


def maybe_write_sched_ext_import_report() -> None:
    report_path = os.environ.get(_IMPORT_REPORT_ENV)
    if not report_path:
        return
    Path(report_path).write_text(str(Path(sched_ext.__file__).resolve()), encoding="utf-8")


def serialize_sched_settings(settings: Any) -> dict[str, Any]:
    return {
        "settings": {field: getattr(settings, field) for field in _SETTINGS_FIELDS},
        "model_settings": {
            field: getattr(settings.model_settings, field)
            for field in _MODEL_SETTINGS_FIELDS
        },
        "sample_options": {
            field: getattr(settings.sample_options, field)
            for field in _SAMPLE_OPTIONS_FIELDS
        },
    }


def deserialize_sched_settings(payload: Mapping[str, Any]) -> Any:
    settings = sched_ext.Settings()
    for field, value in payload["settings"].items():
        setattr(settings, field, value)
    for field, value in payload["model_settings"].items():
        setattr(settings.model_settings, field, value)
    for field, value in payload["sample_options"].items():
        setattr(settings.sample_options, field, value)
    settings.auto_derive()
    return settings


def load_bootstrap_request(path: str | os.PathLike[str]) -> tuple[Any, Any]:
    with open(path, "rb") as handle:
        request = pickle.load(handle)

    kind = request["kind"]
    if kind == "main_args":
        return request["settings"], request["main_args"]
    if kind == "settings":
        settings = deserialize_sched_settings(request["settings"])
        main_args = type("SchedulerArgs", (), {"sched_port": request["sched_port"]})()
        return settings, main_args
    raise ValueError(f"Unsupported scheduler bootstrap request kind: {kind}")


def _kt_sft_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _sched_rpc_entrypoint() -> Path:
    return Path(__file__).resolve().with_name("sched_rpc.py")


def _bootstrap_payload(
    *, settings: Any | None, main_args: Any | None, sched_port: int | None
) -> dict[str, Any]:
    if (settings is None) == (main_args is None):
        raise ValueError("Provide exactly one of settings or main_args")
    if settings is not None:
        settings.auto_derive()
        if sched_port is None:
            raise ValueError("sched_port is required when launching from settings")
        return {
            "kind": "settings",
            "settings": serialize_sched_settings(settings),
            "sched_port": int(sched_port),
        }
    return {"kind": "main_args", "settings": None, "main_args": main_args}


def _child_env(
    *, require_native_extension: bool, import_report_path: Path | None
) -> dict[str, str]:
    env = os.environ.copy()
    python_path_parts = [str(_kt_sft_root())]
    existing = env.get("PYTHONPATH")
    if existing:
        python_path_parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(python_path_parts)
    env["PYTHONUNBUFFERED"] = "1"
    if require_native_extension:
        env[_NATIVE_IMPORT_ENV] = "1"
    if import_report_path is not None:
        env[_IMPORT_REPORT_ENV] = os.fspath(import_report_path)
    return env


@dataclass
class SchedulerProcessHandle:
    process: subprocess.Popen[str]
    argv: tuple[str, ...]
    bootstrap_path: Path
    log_path: Path | None
    import_report_path: Path | None
    log_handle: Any | None = None

    def terminate(self, timeout: float = 5.0) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.log_handle is not None and not self.log_handle.closed:
            self.log_handle.close()
        if self.bootstrap_path.exists():
            self.bootstrap_path.unlink()
        if self.import_report_path is not None and self.import_report_path.exists():
            self.import_report_path.unlink()

    def read_import_report(self) -> str | None:
        if self.import_report_path is None or not self.import_report_path.exists():
            return None
        return self.import_report_path.read_text(encoding="utf-8").strip()


def launch_scheduler_process(
    *,
    settings: Any | None = None,
    main_args: Any | None = None,
    sched_port: int | None = None,
    log_path: str | os.PathLike[str] | None = None,
    require_native_extension: bool = False,
) -> SchedulerProcessHandle:
    bootstrap_fd, bootstrap_name = tempfile.mkstemp(prefix="kt_sched_", suffix=".pkl")
    bootstrap_path = Path(bootstrap_name)
    import_report_path: Path | None = None
    log_handle = None
    try:
        with os.fdopen(bootstrap_fd, "wb") as handle:
            pickle.dump(
                _bootstrap_payload(
                    settings=settings,
                    main_args=main_args,
                    sched_port=sched_port,
                ),
                handle,
            )

        if require_native_extension:
            report_fd, report_name = tempfile.mkstemp(
                prefix="kt_sched_ext_", suffix=".txt"
            )
            os.close(report_fd)
            import_report_path = Path(report_name)

        child_env = _child_env(
            require_native_extension=require_native_extension,
            import_report_path=import_report_path,
        )
        argv = (
            sys.executable,
            os.fspath(_sched_rpc_entrypoint()),
            "--bootstrap-config",
            os.fspath(bootstrap_path),
        )
        stdout = subprocess.DEVNULL
        stderr = subprocess.DEVNULL
        resolved_log_path: Path | None = None
        if log_path is not None:
            resolved_log_path = Path(log_path)
            resolved_log_path.parent.mkdir(parents=True, exist_ok=True)
            log_handle = resolved_log_path.open("a", encoding="utf-8")
            stdout = log_handle
            stderr = log_handle

        process = subprocess.Popen(
            argv,
            env=child_env,
            stdout=stdout,
            stderr=stderr,
            text=True,
        )
        return SchedulerProcessHandle(
            process=process,
            argv=argv,
            bootstrap_path=bootstrap_path,
            log_path=resolved_log_path,
            import_report_path=import_report_path,
            log_handle=log_handle,
        )
    except Exception:
        if log_handle is not None and not log_handle.closed:
            log_handle.close()
        if bootstrap_path.exists():
            bootstrap_path.unlink()
        if import_report_path is not None and import_report_path.exists():
            import_report_path.unlink()
        raise
