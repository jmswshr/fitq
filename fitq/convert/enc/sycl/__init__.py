# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Intel XPU (SYCL / DPC++) trellis encoder backend for FITQ 2.0 (PyTorch XPU).

Provides the unified XPU FITQ 2.0 reference encoder/decoder (``fitq2_enc``) and compact
(<= 48 KiB SLM) fused persistent-WG Wave32 DP4A Viterbi + LDLQ encoders
(``fitq2_v16_fused``, ``fitq2_v8_fused``, ``fitq2_v4_fused``) covering all FITQ 2.0 ``fq``
codes. Extensions are compiled on demand with ``icpx -fsycl`` through
``torch.utils.cpp_extension`` into a writable cache directory keyed by the SHA-256 of the
SYCL sources and build flags, or prebuilt ahead of time with::

    python -m fitq.convert.enc.sycl.build
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fitq._lazy import lazy_torch

if TYPE_CHECKING:
    import torch
else:
    torch: Any = lazy_torch()

HERE = Path(__file__).resolve().parent
STAMP = "BUILT.json"
# Exact IEEE-754 build flags required for bit-exact tie-breaking and NaN/Inf refusal.
SYCL_CFLAGS = [
    "-std=c++20", "-O3", "-fno-fast-math", "-ffp-model=precise", "-ffp-contract=off",
    "-fsycl-device-code-split=per_kernel",
    "-Wno-overriding-option",
]

# logical encoder name -> (pybind11 module name, .sycl source, tuple of extra shaders/headers)
SYCL_KERNELS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "fitq2_enc": ("fitq2_enc_xpu", "fitq2_viterbi_xpu.sycl", ()),
    "fitq2_v16_fused": ("fitq2_v16_fused_xpu", "fitq2_v16_fused_xpu.sycl", ("fitq2_common_xpu.hpp",)),
    "fitq2_v8_fused": ("fitq2_v8_fused_xpu", "fitq2_v8_fused_xpu.sycl", ("fitq2_common_xpu.hpp",)),
    "fitq2_v4_fused": ("fitq2_v4_fused_xpu", "fitq2_v4_fused_xpu.sycl", ("fitq2_common_xpu.hpp",)),
}

ALL_SYCL_KERNELS: dict[str, tuple[str, str, tuple[str, ...]]] = SYCL_KERNELS

_LOADED: dict[str, object] = {}
_LOAD_LOCK = threading.Lock()


def is_xpu_available() -> bool:
    """True when PyTorch is built with XPU support and an XPU device is visible."""
    xpu = getattr(torch, "xpu", None)
    return bool(xpu is not None and xpu.is_available())


def max_smem_bytes(dev: torch.device | int | None = None) -> int:
    """Return the XPU device's workgroup local memory (SLM) limit per block in bytes."""
    if dev is None:
        idx = int(torch.xpu.current_device())
    elif isinstance(dev, int):
        idx = int(dev)
    else:
        d = torch.device(dev)
        idx = int(torch.xpu.current_device()) if d.index is None else int(d.index)
    props = torch.xpu.get_device_properties(idx)
    return int(getattr(props, "local_mem_size", 0))


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sycl_sources() -> dict[str, str]:
    """Return ``{filename: sha256}`` for every SYCL source in this backend."""
    out: dict[str, str] = {}
    for _, sycl_name, shaders in SYCL_KERNELS.values():
        for fname in (sycl_name, *shaders):
            if fname not in out:
                out[fname] = _sha_file(HERE / fname)
    return dict(sorted(out.items()))


def kernel_hash(name: str) -> str:
    """Combined SHA-256 of the SYCL source and any extra shaders for ``name``."""
    if name not in SYCL_KERNELS:
        raise ValueError(f"unknown SYCL encoder kernel {name!r}; expected one of {sorted(SYCL_KERNELS)}")
    _, sycl_name, shaders = SYCL_KERNELS[name]
    h = hashlib.sha256()
    for fname in (sycl_name, *shaders):
        h.update(fname.encode("utf-8"))
        h.update(b"\0")
        h.update((HERE / fname).read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _icpx_path() -> str | None:
    found = shutil.which("icpx")
    if found:
        return found
    fallback = Path("/opt/intel/oneapi/compiler/latest/bin/icpx")
    return str(fallback) if fallback.is_file() else None


def _icpx_version() -> str:
    icpx = _icpx_path()
    if icpx is None:
        return ""
    try:
        res = subprocess.run([icpx, "--version"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return ""
    return (res.stdout or res.stderr or "").strip()


def stamp() -> dict:
    """Environment metadata invalidated when PyTorch, Python, icpx, or target machine ABI changes."""
    return {
        "torch": torch.__version__,
        "python": list(sys.version_info[:2]),
        "machine": platform.machine(),
        "icpx": hashlib.sha256(_icpx_version().encode("utf-8")).hexdigest(),
    }


def _recipe() -> str:
    return hashlib.sha256(json.dumps(SYCL_CFLAGS).encode("utf-8")).hexdigest()[:12]


def cache_root() -> Path:
    """Writable cache directory for compiled SYCL extensions (under FITQ's cache root)."""
    from fitq.convert.runtime.build import cache_root as _fitq_cache_root

    return _fitq_cache_root() / "sycl"


def build_dir(name: str) -> Path:
    """Per-kernel build directory keyed by source SHA-256 and compile flag recipe."""
    mod, _, _ = SYCL_KERNELS[name]
    return cache_root() / f"{mod}-{kernel_hash(name)[:12]}-{_recipe()}"


def _stamp_matches(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")) == stamp()
    except (OSError, json.JSONDecodeError, ValueError):
        return False


def _compile_extension(name: str, output_path: Path):
    if not is_xpu_available():
        raise RuntimeError(f"SYCL encoder {name} requires an available Intel XPU device")
    mod, sycl_name, _ = SYCL_KERNELS[name]
    source = HERE / sycl_name
    if not source.is_file():
        raise RuntimeError(f"SYCL encoder source missing for {name}: {source}")
    if output_path.exists():
        output_path.unlink()
    from torch.utils import cpp_extension

    icpx = _icpx_path()
    old_path = os.environ.get("PATH")
    added_path = False
    if icpx:
        icpx_dir = str(Path(icpx).resolve().parent)
        parts = (old_path or "").split(os.pathsep) if old_path else []
        if icpx_dir not in parts:
            os.environ["PATH"] = icpx_dir + (os.pathsep + old_path if old_path else "")
            added_path = True
    # Default to universal spir64 SPIR-V JIT unless the caller explicitly requests AOT targets via
    # TORCH_XPU_ARCH_LIST; otherwise PyTorch invokes ocloc AOT for 9+ unrelated Intel GPU gens.
    had_arch_env = "TORCH_XPU_ARCH_LIST" in os.environ
    old_arch_env = os.environ.get("TORCH_XPU_ARCH_LIST")
    if not had_arch_env:
        os.environ["TORCH_XPU_ARCH_LIST"] = ""
    dlink_flags = getattr(cpp_extension, "_SYCL_DLINK_FLAGS", None)
    added_split_dlink = False
    if isinstance(dlink_flags, list) and "-fsycl-device-code-split=per_kernel" not in dlink_flags:
        dlink_flags.append("-fsycl-device-code-split=per_kernel")
        added_split_dlink = True
    try:
        return cpp_extension.load(
            name=mod,
            sources=[str(source)],
            extra_sycl_cflags=list(SYCL_CFLAGS),
            with_sycl=True,
            build_directory=str(output_path.parent),
            verbose=False,
        )
    except Exception as exc:
        raise RuntimeError(f"SYCL encoder {name} ({sycl_name}) compile failed:\n{exc}") from exc
    finally:
        if added_split_dlink:
            try:
                dlink_flags.remove("-fsycl-device-code-split=per_kernel")
            except ValueError:
                pass
        if not had_arch_env:
            if old_arch_env is None:
                os.environ.pop("TORCH_XPU_ARCH_LIST", None)
            else:
                os.environ["TORCH_XPU_ARCH_LIST"] = old_arch_env
        if added_path:
            if old_path is None:
                os.environ.pop("PATH", None)
            else:
                os.environ["PATH"] = old_path


def _import_so(mod: str, so_path: Path):
    spec = importlib.util.spec_from_file_location(mod, so_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to create import spec for SYCL extension {mod} at {so_path}")
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    return ext


def load_sycl(name: str):
    """Load (and JIT-compile on first use) the SYCL encoder extension ``name``."""
    if name not in SYCL_KERNELS:
        raise ValueError(f"unknown SYCL encoder kernel {name!r}; expected one of {sorted(SYCL_KERNELS)}")
    if name in _LOADED:
        return _LOADED[name]
    with _LOAD_LOCK:
        if name in _LOADED:
            return _LOADED[name]
        if not is_xpu_available():
            raise RuntimeError(f"SYCL encoder {name} requires an available Intel XPU device")
        mod, sycl_name, _ = SYCL_KERNELS[name]
        if not (HERE / sycl_name).is_file():
            raise RuntimeError(f"SYCL source missing for {name}: {HERE / sycl_name}")

        bdir = build_dir(name)
        so_path = bdir / f"{mod}.so"
        st_path = bdir / STAMP
        if so_path.is_file() and _stamp_matches(st_path):
            ext = _import_so(mod, so_path)
            _LOADED[name] = ext
            return ext

        bdir.mkdir(parents=True, exist_ok=True)
        import fcntl

        lock_path = bdir / ".build.lock"
        with open(lock_path, "a+") as lock_fp:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
            try:
                if so_path.is_file() and _stamp_matches(st_path):
                    ext = _import_so(mod, so_path)
                else:
                    ext = _compile_extension(name, so_path)
                    tmp_st = st_path.with_name(f"{STAMP}.{os.getpid()}.tmp")
                    tmp_st.write_text(json.dumps(stamp()) + "\n", encoding="utf-8")
                    os.replace(tmp_st, st_path)
                _LOADED[name] = ext
                return ext
            finally:
                fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)


def clear_workspaces() -> int:
    """Release cached XPU workspace buffers on any already-loaded extensions (never builds/imports)."""
    with _LOAD_LOCK:
        loaded = list(_LOADED.values())
    cleared = 0
    for ext in loaded:
        fn = getattr(ext, "clear_workspace", None)
        if fn is not None:
            fn()
            cleared += 1
    return cleared
