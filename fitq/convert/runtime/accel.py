# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unified accelerator abstraction across CUDA, ROCm/HIP, Intel XPU, MPS, and CPU.

Centralizes zero-init-safe backend detection and the mechanical ``torch.cuda`` / ``torch.xpu``
wrapper surface (empty_cache, Stream, Event, mem_get_info, OOM_ERRORS, ...). Parent
orchestration can inspect the build/visibility without initializing Level Zero.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
else:
    class _TorchProxy:
        """Resolve ``torch`` from ``sys.modules`` on every access (no stale fake-module cache)."""

        def __getattr__(self, name: str) -> Any:
            import importlib
            import sys

            mod = sys.modules.get("torch")
            if mod is None:
                mod = importlib.import_module("torch")
            return getattr(mod, name)

    torch: Any = _TorchProxy()

_XPU_LIBS = ("libtorch_xpu.so", "libc10_xpu.so", "torch_xpu.dll", "c10_xpu.dll")


def _xpu_runtime_present() -> bool:
    """True when the installed PyTorch carries the XPU runtime libraries (no Level Zero init)."""
    try:
        lib_dir = Path(torch.__file__).resolve().parent / "lib"
        return any((lib_dir / name).is_file() for name in _XPU_LIBS)
    except Exception:
        return False


def is_xpu_build() -> bool:
    """True on a PyTorch XPU build without initializing Level Zero."""
    try:
        if not hasattr(torch, "xpu"):
            return False
        if getattr(torch.version, "cuda", None) or getattr(torch.version, "hip", None):
            return False
        if getattr(getattr(torch, "version", None), "xpu", None):
            return True
        return _xpu_runtime_present()
    except Exception:
        return False


def _selector_hides_gpus(selector: str) -> bool:
    """True when ONEAPI_DEVICE_SELECTOR explicitly hides every Intel GPU."""
    toks = [
        t.strip().lower()
        for clause in str(selector or "").split(";")
        if clause.strip()
        for t in clause.split(",")
        if t.strip()
    ]
    if not toks:
        return False
    has_positive_gpu = any(
        not t.startswith("!") and ("level_zero" in t or "opencl:gpu" in t or ":gpu" in t)
        for t in toks
    )
    if has_positive_gpu:
        return False
    if any(
        t.startswith("!") and "level_zero" in t and ("*" in t or t.endswith("level_zero"))
        for t in toks
    ):
        return True
    if any(t.startswith("!") and ("level_zero" in t or "opencl:gpu" in t or ":gpu" in t) for t in toks):
        return False
    return True


def is_xpu_available() -> bool:
    """True when an Intel XPU device is visible; respects ONEAPI_DEVICE_SELECTOR=opencl:cpu."""
    if not is_xpu_build():
        return False
    if _selector_hides_gpus(os.environ.get("ONEAPI_DEVICE_SELECTOR", "")):
        return False
    try:
        return bool(torch.xpu.is_available())
    except Exception:
        return False


def is_gpu_available() -> bool:
    try:
        return bool(torch.cuda.is_available() or is_xpu_available())
    except Exception:
        return False


def gpu_device_type() -> str:
    """Default accelerator type: ``cuda`` (CUDA/HIP), ``xpu``, or ``cpu``."""
    try:
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    if is_xpu_available():
        return "xpu"
    return "cpu"


def is_gpu_tensor(t: Any) -> bool:
    return bool(getattr(t, "is_cuda", False) or getattr(t, "is_xpu", False))


def is_gpu_device(dev: Any) -> bool:
    try:
        return torch.device(dev).type in ("cuda", "xpu")
    except Exception:
        return str(dev).split(":", 1)[0].strip().lower() in ("cuda", "xpu")


def _device_type(dev: Any) -> str:
    if dev is None or isinstance(dev, int):
        return gpu_device_type()
    if isinstance(dev, torch.device):
        return dev.type
    try:
        return torch.device(dev).type
    except Exception:
        return str(dev).split(":", 1)[0].strip().lower()


def gpu_mod(dev: Any = None) -> Any:
    """Return ``torch.xpu`` for XPU devices (or an XPU default backend), else ``torch.cuda``."""
    t = _device_type(dev)
    if t == "xpu":
        return torch.xpu
    if t == "cuda":
        return torch.cuda
    return torch.xpu if gpu_device_type() == "xpu" else torch.cuda


def _dedup_oom_errors() -> tuple[type[BaseException], ...]:
    try:
        import torch as _t
    except Exception:
        return ()
    out: list[type[BaseException]] = []
    for mod in (_t, getattr(_t, "cuda", None), getattr(_t, "xpu", None)):
        if mod is None:
            continue
        exc = getattr(mod, "OutOfMemoryError", None)
        if isinstance(exc, type) and issubclass(exc, BaseException) and exc not in out:
            out.append(exc)
    return tuple(out)


def __getattr__(name: str) -> Any:
    if name == "OOM_ERRORS":
        val = _dedup_oom_errors()
        globals()["OOM_ERRORS"] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def device_count(dev: Any = None) -> int:
    return int(gpu_mod(dev).device_count())


def current_device(dev: Any = None) -> int:
    return int(gpu_mod(dev).current_device())


def set_device(dev: Any) -> None:
    gpu_mod(dev).set_device(dev)


def device_ctx(dev: Any) -> Any:
    return gpu_mod(dev).device(dev)


def empty_cache(dev: Any = None) -> None:
    gpu_mod(dev).empty_cache()


def synchronize(dev: Any = None) -> None:
    mod = gpu_mod(dev)
    if dev is None:
        mod.synchronize()
    else:
        mod.synchronize(dev)


def mem_get_info(dev: Any = None) -> tuple[int, int]:
    mod = gpu_mod(dev)
    if dev is None:
        return mod.mem_get_info()
    return mod.mem_get_info(dev)


def get_device_properties(dev: Any = None) -> Any:
    mod = gpu_mod(dev)
    if dev is None:
        return mod.get_device_properties()
    return mod.get_device_properties(dev)


def get_device_name(dev: Any = None) -> str:
    mod = gpu_mod(dev)
    if dev is None:
        return mod.get_device_name()
    return mod.get_device_name(dev)


def sm_count(dev: Any = None) -> int:
    """Stream-sizing parallelism count: CUDA SM count, or XPU compute-unit / EU count."""
    props = get_device_properties(dev)
    for name in ("multi_processor_count", "max_compute_units", "gpu_eu_count"):
        v = getattr(props, name, None)
        if v:
            return max(1, int(v))
    return 1


def memory_allocated(dev: Any = None) -> int:
    mod = gpu_mod(dev)
    return int(mod.memory_allocated() if dev is None else mod.memory_allocated(dev))


def memory_reserved(dev: Any = None) -> int:
    mod = gpu_mod(dev)
    return int(mod.memory_reserved() if dev is None else mod.memory_reserved(dev))


def max_memory_allocated(dev: Any = None) -> int:
    mod = gpu_mod(dev)
    return int(mod.max_memory_allocated() if dev is None else mod.max_memory_allocated(dev))


def reset_peak_memory_stats(dev: Any = None) -> None:
    mod = gpu_mod(dev)
    if dev is None:
        mod.reset_peak_memory_stats()
    else:
        mod.reset_peak_memory_stats(dev)


def is_initialized(dev: Any = None) -> bool:
    return bool(gpu_mod(dev).is_initialized())


def set_per_process_memory_fraction(frac: float, dev: Any = None) -> None:
    mod = gpu_mod(dev)
    if dev is None:
        mod.set_per_process_memory_fraction(frac)
    else:
        mod.set_per_process_memory_fraction(frac, dev)


def get_per_process_memory_fraction(dev: Any = None) -> float:
    mod = gpu_mod(dev)
    return float(mod.get_per_process_memory_fraction() if dev is None else mod.get_per_process_memory_fraction(dev))


def Stream(device: Any = None, priority: int = 0, **kwargs: Any) -> Any:
    mod = gpu_mod(device)
    try:
        return mod.Stream(device=device, priority=priority, **kwargs)
    except TypeError:
        if priority:
            return mod.Stream(device, priority, **kwargs)
        return mod.Stream(device, **kwargs)


def stream(s: Any) -> Any:
    dev = getattr(s, "device", None)
    return gpu_mod(dev).stream(s)


def current_stream(device: Any = None) -> Any:
    mod = gpu_mod(device)
    if device is None:
        return mod.current_stream()
    return mod.current_stream(device)


def Event(enable_timing: bool = False, **kwargs: Any) -> Any:
    mod = gpu_mod()
    try:
        return mod.Event(enable_timing=enable_timing, **kwargs)
    except TypeError:
        return mod.Event(enable_timing, **kwargs) if enable_timing else mod.Event(**kwargs)


def make_device(index: int = 0) -> torch.device:
    return torch.device(gpu_device_type(), int(index))


def autocast_device_type(dev: Any = None) -> str:
    t = _device_type(dev)
    return t if t in ("cuda", "xpu", "cpu") else "cpu"
