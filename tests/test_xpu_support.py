# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Intel XPU (torch.xpu) accelerator-layer support tests.

CPU-only tests cover the accel shim, ONEAPI_DEVICE_SELECTOR pinning / opencl:cpu hiding,
zero-init parent detection and probe, compat helpers, cholesky routing decisions, build
delegation, and streamio device detection. GPU tests are skipped when no XPU is visible.
"""
from __future__ import annotations

import os
import types

import pytest
import torch

from fitq import probe
from fitq.convert import cholesky
from fitq.convert.runtime import accel, compat, streamio
from fitq.convert.runtime import build as cuda_build
from fitq.convert.runtime import subprocess_orch as orch

XPU_AVAILABLE = accel.is_xpu_available()


def _fake_xpu_build(monkeypatch, *, available: bool = True):
    monkeypatch.setattr(torch.version, "xpu", "2.16.0+xpu", raising=False)
    monkeypatch.setattr(torch.version, "cuda", None, raising=False)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: available)
    monkeypatch.delenv("ONEAPI_DEVICE_SELECTOR", raising=False)
    monkeypatch.delenv("ZE_AFFINITY_MASK", raising=False)


def test_accel_detection_wrappers_and_oom_errors(monkeypatch):
    assert accel.is_xpu_build() is False
    assert accel.is_xpu_available() is False
    assert accel.gpu_device_type() == "cpu"
    assert accel.is_gpu_available() is False

    _fake_xpu_build(monkeypatch, available=True)
    assert accel.is_xpu_build() is True
    assert accel.is_xpu_available() is True
    assert accel.gpu_device_type() == "xpu"
    assert accel.is_gpu_available() is True
    assert accel.gpu_mod(torch.device("xpu", 0)) is torch.xpu
    assert accel.gpu_mod(torch.device("cuda", 0)) is torch.cuda
    assert accel.gpu_mod(None) is torch.xpu
    assert accel.make_device(2) == torch.device("xpu", 2)
    assert accel.autocast_device_type(torch.device("xpu", 1)) == "xpu"
    assert accel.autocast_device_type(torch.device("cuda", 0)) == "cuda"
    assert accel.autocast_device_type("cpu") == "cpu"
    assert accel.is_gpu_device("xpu:0") is True
    assert accel.is_gpu_device("cuda:0") is True
    assert accel.is_gpu_device("cpu") is False
    assert accel.is_gpu_tensor(types.SimpleNamespace(is_cuda=False, is_xpu=True)) is True
    assert accel.is_gpu_tensor(types.SimpleNamespace(is_cuda=True, is_xpu=False)) is True
    assert accel.is_gpu_tensor(types.SimpleNamespace(is_cuda=False, is_xpu=False)) is False

    oom = accel.OOM_ERRORS
    assert isinstance(oom, tuple) and torch.OutOfMemoryError in oom
    assert len(oom) == len(set(oom))

    calls: list = []
    monkeypatch.setattr(torch.xpu, "empty_cache", lambda: calls.append("empty"))
    monkeypatch.setattr(torch.xpu, "mem_get_info", lambda d=None: (11, 22))
    monkeypatch.setattr(torch.xpu, "current_device", lambda: 3)
    monkeypatch.setattr(torch.xpu, "is_initialized", lambda: False)
    accel.empty_cache(torch.device("xpu", 0))
    assert calls == ["empty"]
    assert accel.mem_get_info(torch.device("xpu", 0)) == (11, 22)
    assert accel.current_device(torch.device("xpu", 0)) == 3
    assert accel.is_initialized(torch.device("xpu", 0)) is False


def test_accel_is_xpu_available_respects_opencl_cpu_selector(monkeypatch):
    _fake_xpu_build(monkeypatch, available=True)
    calls: list = []
    monkeypatch.setattr(torch.xpu, "is_available", lambda: calls.append(1) or True)
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "opencl:cpu")
    assert accel.is_xpu_available() is False
    assert calls == [], "opencl:cpu must hide XPUs without touching torch.xpu.is_available"
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "!level_zero:*")
    assert accel.is_xpu_available() is False
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:0")
    assert accel.is_xpu_available() is True
    assert calls == [1]


def test_xpu_env_pinning_hiding_and_parse_gpus(monkeypatch):
    _fake_xpu_build(monkeypatch, available=True)
    monkeypatch.setattr(torch.xpu, "is_initialized", lambda: False)
    monkeypatch.delenv("ZE_AFFINITY_MASK", raising=False)
    monkeypatch.delenv("ONEAPI_DEVICE_SELECTOR", raising=False)
    assert orch._on_xpu() is True
    assert orch.visible_devices_var() == "ONEAPI_DEVICE_SELECTOR"
    monkeypatch.setenv("ZE_AFFINITY_MASK", "1,2")
    assert orch.visible_devices_var() == "ZE_AFFINITY_MASK"
    monkeypatch.delenv("ZE_AFFINITY_MASK")

    assert orch.gpu_env(2) == {"ONEAPI_DEVICE_SELECTOR": "level_zero:2", "ZE_AFFINITY_MASK": ""}
    monkeypatch.setenv("ZE_AFFINITY_MASK", "1,3")
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:0,1,2,3")
    env = orch.subprocess_env(orch.gpu_env(2))
    assert env["ONEAPI_DEVICE_SELECTOR"] == "level_zero:2"
    assert "ZE_AFFINITY_MASK" not in env

    assert orch.hide_gpus_env() == {
        "CUDA_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
        "ONEAPI_DEVICE_SELECTOR": "opencl:cpu",
    }
    hidden = orch.subprocess_env(orch.hide_gpus_env())
    assert hidden["ONEAPI_DEVICE_SELECTOR"] == "opencl:cpu"
    assert hidden["CUDA_VISIBLE_DEVICES"] == "" and hidden["HIP_VISIBLE_DEVICES"] == ""
    assert "ZE_AFFINITY_MASK" not in hidden

    monkeypatch.setattr(torch.xpu, "is_available", lambda: os.environ.get("ONEAPI_DEVICE_SELECTOR") != "opencl:cpu")
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "opencl:cpu")
    assert accel.is_xpu_available() is False
    monkeypatch.delenv("ZE_AFFINITY_MASK", raising=False)
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:1,2")
    assert orch.detect_visible_gpus() == ["1", "2"]
    assert orch.parse_gpus("auto") == ["1", "2"]
    assert orch.parse_gpus("1") == ["2"]
    assert orch.parse_gpus("0,1") == ["1", "2"]
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "opencl:cpu")
    assert orch.detect_visible_gpus() == []
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "!level_zero:*")
    assert orch.detect_visible_gpus() == []


def test_detect_visible_gpus_xpu_zero_init_and_ze_affinity(monkeypatch):
    _fake_xpu_build(monkeypatch, available=True)
    monkeypatch.delenv("ONEAPI_DEVICE_SELECTOR", raising=False)
    monkeypatch.delenv("ZE_AFFINITY_MASK", raising=False)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: (_ for _ in ()).throw(AssertionError("XPU init forbidden")))
    monkeypatch.setattr(torch.xpu, "is_initialized", lambda: False)
    monkeypatch.setenv("ZE_AFFINITY_MASK", "1,2")
    assert orch.detect_visible_gpus() == ["1", "2"]
    assert torch.xpu.is_initialized() is False

    monkeypatch.delenv("ZE_AFFINITY_MASK")
    sycl_ls = (
        "[opencl:cpu:0] Intel(R) OpenCL, AMD EPYC [3.0]\n"
        "[level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified Runtime, Intel(R) Arc(TM) Pro B70 Graphics\n"
        "[level_zero:gpu][level_zero:1] Intel(R) oneAPI Unified Runtime, Intel(R) Arc(TM) Pro B70 Graphics\n"
        "[level_zero:gpu][level_zero:2] Intel(R) oneAPI Unified Runtime, Intel(R) Arc(TM) Pro B70 Graphics\n"
        "[level_zero:gpu][level_zero:3] Intel(R) oneAPI Unified Runtime, Intel(R) Arc(TM) Pro B70 Graphics\n"
    )
    seen: list = []

    def _fake_run(cmd, **kwargs):
        seen.append(list(cmd))
        assert cmd[0] == "sycl-ls"
        return types.SimpleNamespace(returncode=0, stdout=sycl_ls, stderr="")

    monkeypatch.setattr(orch.subprocess, "run", _fake_run)
    assert orch.detect_visible_gpus() == ["0", "1", "2", "3"]
    assert seen == [["sycl-ls"]]
    assert torch.xpu.is_initialized() is False


def test_xpu_oneapi_selector_semicolon_clauses(monkeypatch):
    _fake_xpu_build(monkeypatch, available=True)
    calls: list = []
    monkeypatch.setattr(torch.xpu, "is_available", lambda: calls.append(1) or True)
    sel = "level_zero:0,1;opencl:cpu"
    assert orch._parse_oneapi_selector(sel) == ["0", "1"]
    assert orch._parse_oneapi_selector("opencl:cpu;level_zero:0,1") == ["0", "1"]
    assert orch._parse_oneapi_selector("opencl:cpu") == []
    assert orch._parse_oneapi_selector("level_zero:0,1;opencl:cpu") != []
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", sel)
    assert orch.detect_visible_gpus() == ["0", "1"]
    assert accel._selector_hides_gpus(sel) is False
    assert accel.is_xpu_available() is True
    assert calls == [1]


def test_query_gpu_total_vram_bytes_xpu_child_zero_init(monkeypatch):
    _fake_xpu_build(monkeypatch, available=True)
    monkeypatch.delenv("ONEAPI_DEVICE_SELECTOR", raising=False)
    monkeypatch.delenv("ZE_AFFINITY_MASK", raising=False)
    monkeypatch.setattr(orch, "detect_visible_gpus", lambda: ["0", "1"])
    monkeypatch.setattr(torch.xpu, "device_count", lambda: (_ for _ in ()).throw(AssertionError("parent XPU init")))
    monkeypatch.setattr(torch.xpu, "get_device_properties", lambda *a: (_ for _ in ()).throw(AssertionError("parent XPU init")))
    script_out = "[34242297856, 34242297856]"
    seen: list = []

    def _fake_run(cmd, **kwargs):
        seen.append(list(cmd))
        return types.SimpleNamespace(returncode=0, stdout=script_out, stderr="")

    monkeypatch.setattr(orch.subprocess, "run", _fake_run)
    got = orch.query_gpu_total_vram_bytes(["0", "1"])
    assert got == [34242297856, 34242297856]
    assert len(seen) == 1 and seen[0][0] == orch.sys.executable and seen[0][1] == "-c"


def test_probe_xpu_fields_compiler_and_zero_init(monkeypatch):
    _fake_xpu_build(monkeypatch, available=True)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: (_ for _ in ()).throw(AssertionError("XPU init forbidden")))
    monkeypatch.setattr(torch.xpu, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.xpu, "device_count", lambda: (_ for _ in ()).throw(AssertionError("parent XPU init")))
    monkeypatch.setattr(torch.xpu, "get_device_properties", lambda *a: (_ for _ in ()).throw(AssertionError("parent XPU init")))
    monkeypatch.setattr(torch.xpu, "mem_get_info", lambda *a: (_ for _ in ()).throw(AssertionError("parent XPU init")))
    monkeypatch.setattr(probe, "_query_rocm_gpus", lambda: [])
    monkeypatch.setattr(probe, "_query_nvidia_smi_detailed", lambda: [])
    monkeypatch.setattr(probe, "_detect_apple_mps", lambda: None)
    fake_child = [
        {
            "id": str(i),
            "name": "Intel(R) Arc(TM) Pro B70 Graphics",
            "vram_total_bytes": 34242297856,
            "vram_free_bytes": 34242297856,
            "local_mem_size": 131072,
            "sub_group_sizes": [16, 32],
            "gpu_eu_count": 256,
            "is_integrated_gpu": False,
        }
        for i in range(4)
    ]
    monkeypatch.setattr(probe, "_run_xpu_probe_child", lambda: fake_child)
    monkeypatch.setattr(
        probe.shutil, "which",
        lambda name: "/opt/intel/oneapi/compiler/2026.1.1/bin/icpx" if name == "icpx" else None,
    )
    info = probe.probe_hardware()
    assert info["backend"] == "xpu"
    assert info["recommended_device"] == "xpu"
    assert probe.detect_best_device(probe=info) == "xpu"
    assert info["gpu_count"] == 4
    assert info["fp64_tier"] == "cpu_prefetch"
    assert info["compilers"]["sycl_compiler"].endswith("/icpx")
    for g in info["gpus"]:
        assert g["name"] == "Intel(R) Arc(TM) Pro B70 Graphics"
        assert g["vram_total_gib"] == round(34242297856 / float(1 << 30), 2) == 31.89
        assert g["vram_free_gib"] == 31.89
        assert g["local_mem_size"] == 128.0
        assert g["local_mem_size_bytes"] == 131072
        assert g["sub_group_sizes"] == [16, 32]
        assert g["gpu_eu_count"] == 256
        assert g["fp64_tier"] == "cpu_prefetch"
        assert g["is_low_fp64"] is True
        assert g["unified_memory"] is False
    assert torch.xpu.is_initialized() is False
    tbl = probe.format_probe_table(info)
    assert "XPU" in tbl
    assert "sycl_compiler=yes" in tbl
    assert "CPU-BLAS" in tbl


def test_compat_xpu_smem_fp32_noop_triton_mm_and_mem_get_info(monkeypatch):
    _fake_xpu_build(monkeypatch, available=True)
    monkeypatch.setattr(
        torch.xpu, "get_device_properties",
        lambda idx=0: types.SimpleNamespace(local_mem_size=131072, total_memory=34242297856),
    )
    assert compat.max_smem_optin(torch.device("xpu", 0)) == 131072
    assert compat.max_smem_optin(0) == 131072

    orig_allow = bool(torch.backends.cuda.matmul.allow_tf32)
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        saved = compat.save_fp32_state()
        assert saved == {"_api": "noop"}
        rec = compat.set_ieee_fp32(set_=True)
        assert rec == {"cuda.matmul": "ieee", "cudnn.conv": "ieee", "cudnn.rnn": "ieee"}
        assert bool(torch.backends.cuda.matmul.allow_tf32) is True
        assert compat.set_tf32_fp32() == saved
        compat.restore_fp32_state(saved)
        assert bool(torch.backends.cuda.matmul.allow_tf32) is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_allow

    monkeypatch.setattr(compat, "_triton_intel_backend_ok", lambda: True)
    assert compat.triton_cuda_arch_ok(torch.device("xpu", 0)) is True
    monkeypatch.setattr(compat, "_triton_intel_backend_ok", lambda: False)
    assert compat.triton_cuda_arch_ok(torch.device("xpu", 0)) is False

    a = torch.randn(4, 8, dtype=torch.bfloat16)
    b = torch.randn(8, 4, dtype=torch.bfloat16)
    assert torch.equal(compat.mm_f32(a, b), torch.mm(a.float(), b.float()))
    aa = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    bb = torch.randn(2, 8, 4, dtype=torch.bfloat16)
    assert torch.equal(compat.bmm_f32(aa, bb), torch.bmm(aa.float(), bb.float()))

    monkeypatch.setattr(torch.xpu, "mem_get_info", lambda d=None: (10, 20))
    monkeypatch.setattr(torch.xpu, "get_per_process_memory_fraction", lambda d=None: 0.5)
    monkeypatch.setattr(torch.xpu, "memory_reserved", lambda d=None: 2)
    assert compat.mem_get_info(torch.device("xpu", 0)) == (8, 10)


def test_cholesky_xpu_routing_threshold_and_normalize(monkeypatch):
    _fake_xpu_build(monkeypatch, available=True)
    monkeypatch.setattr(accel, "is_xpu_available", lambda: True)
    monkeypatch.setattr(torch.xpu, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability",
        lambda *a: (_ for _ in ()).throw(AssertionError("CUDA capability check forbidden on XPU")),
    )
    dev = torch.device("xpu", 0)
    assert cholesky._normalize_gpu_device("xpu") == dev
    assert cholesky._normalize_gpu_device(dev) == dev
    assert cholesky._normalize_gpu_device("xpu:2") == torch.device("xpu", 2)
    assert cholesky._AUTO_CPU_MIN_DIM_XPU == 1024
    assert cholesky.is_low_fp64_gpu(dev) is True
    assert cholesky.should_use_cpu_cholesky(dev, 1023) is False
    assert cholesky.should_use_cpu_cholesky(dev, 1024) is True
    assert cholesky.should_use_cpu_cholesky(dev, 2048) is True
    assert cholesky.should_use_cpu_cholesky(dev, 1024, for_async_prefetch=True) is True
    assert cholesky.should_use_cpu_cholesky(dev, 1024, cholesky_device="gpu") is False
    assert cholesky.should_use_cpu_cholesky(dev, 1024, cholesky_device="cpu") is True


def test_build_xpu_backend_delegates_to_sycl(monkeypatch, tmp_path):
    _fake_xpu_build(monkeypatch, available=True)
    assert cuda_build.is_xpu() is True
    assert cuda_build.runtime_kernels() == ["fitq2_enc"]
    srcs = cuda_build.sources()
    assert "fitq2_viterbi_xpu.sycl" in srcs and len(srcs["fitq2_viterbi_xpu.sycl"]) == 64

    from fitq.convert.enc import sycl
    from fitq.convert.enc.sycl import build as sycl_build

    built: list = []
    monkeypatch.setattr(sycl, "load_sycl", lambda name: built.append(name))
    monkeypatch.setattr(cuda_build, "missing_kernels", lambda names=None, arch=None: ["fitq2_enc"])
    assert cuda_build.prebuild_missing() == ["fitq2_enc"]
    assert built == ["fitq2_enc"]

    argv_seen: list = []
    monkeypatch.setattr(sycl_build, "main", lambda argv=None: argv_seen.append(list(argv or [])) or 0)
    assert cuda_build.main([]) == 0
    assert argv_seen == [["--kernel", "fitq2_enc"]]


def test_build_prebuild_child_env_hides_gpus(monkeypatch):
    monkeypatch.setattr(torch.version, "xpu", None, raising=False)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cuda_build, "is_built", lambda name, arch: False)
    monkeypatch.setenv("ZE_AFFINITY_MASK", "1")
    seen: dict = {}

    def _fake_run(cmd, env=None, capture_output=False, text=False):
        seen.update(env or {})
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cuda_build.subprocess, "run", _fake_run)
    built = cuda_build.prebuild_missing(["fitq2_v4_fused"], arch=(8, 0), max_workers=1)
    assert built == ["fitq2_v4_fused"]
    assert seen["CUDA_VISIBLE_DEVICES"] == ""
    assert seen["ONEAPI_DEVICE_SELECTOR"] == "opencl:cpu"
    assert "ZE_AFFINITY_MASK" not in seen


def test_streamio_xpu_device_detection_and_copy_stream_cache(monkeypatch):
    _fake_xpu_build(monkeypatch, available=True)
    assert streamio._cuda(torch.device("xpu", 0)) is True
    assert streamio._cuda(torch.device("cpu")) is False
    streamio._STREAMS.clear()
    created: list = []
    monkeypatch.setattr(accel, "gpu_mod", lambda dev=None: types.SimpleNamespace(current_device=lambda: 0))
    monkeypatch.setattr(accel, "Stream", lambda device=None, **kw: created.append(str(device)) or ("stream", str(device)))
    s1 = streamio._copy_stream(torch.device("xpu", 0))
    s2 = streamio._copy_stream(torch.device("xpu", 0))
    assert s1 is s2 == ("stream", "xpu:0")
    assert created == ["xpu:0"]
    cache = streamio.DeviceCallCache(torch.device("xpu", 0))
    assert cache.enabled is True


@pytest.mark.skipif(not XPU_AVAILABLE, reason="requires an Intel XPU device")
def test_xpu_cholesky_cpu_blas_routing_exact_parity():
    from fitq.convert.cholesky import hinv_chol_cpu_single, hinv_onepass_fp64, trtri_lower_fp64

    dev = torch.device("xpu", 1) if torch.xpu.device_count() > 1 else torch.device("xpu", 0)
    n = 1024
    g = torch.Generator().manual_seed(1234)
    A = torch.randn(n, n, generator=g, dtype=torch.float64)
    H = (A.T @ A) / n + 0.5 * torch.eye(n, dtype=torch.float64)
    H_xpu = H.to(dev)
    assert cholesky.is_low_fp64_gpu(dev) is True
    assert cholesky.should_use_cpu_cholesky(dev, n) is True
    got = hinv_chol_cpu_single(H_xpu, "fp64", out_dtype=torch.float64).cpu()
    ref = hinv_onepass_fp64(H, out_dtype=torch.float64)
    max_err = float((got - ref).abs().max().item())
    assert max_err <= 1e-12, f"XPU CPU-BLAS Cholesky parity max_err={max_err:.3e}"

    L = torch.linalg.cholesky(H).to(dev)
    got_t = trtri_lower_fp64(L, inplace=False).cpu()
    ref_t = torch.linalg.inv(L.cpu())
    assert float((got_t - ref_t).abs().max().item()) <= 1e-10


@pytest.mark.skipif(not XPU_AVAILABLE, reason="requires an Intel XPU device")
def test_xpu_streamio_row_roundtrip(tmp_path):
    if torch.xpu.device_count() < 2:
        pytest.skip("requires >= 2 visible Intel XPU devices")
    from fitq.convert.runtime.streamio import RowReader, RowWriter

    dev = torch.device("xpu", 1)
    shape = (8, 4, 16)
    p = tmp_path / "stream.bin"
    p.write_bytes(b"\0" * (shape[0] * shape[1] * shape[2] * 4))
    data = torch.randn(shape, generator=torch.Generator().manual_seed(77), dtype=torch.float32)
    with RowWriter(p, shape, torch.float32, bs=2, dev=dev) as w:
        for i0 in range(0, shape[0], 2):
            w.put(i0, data[i0:i0 + 2].to(dev))
    seen = []
    with RowReader(p, shape, torch.float32, bs=2, dev=dev, drop=False) as r:
        for i0, i1, x, h in r:
            assert x.device == dev
            assert torch.equal(x.cpu(), data[i0:i1])
            assert torch.equal(h, data[i0:i1])
            seen.append((i0, i1))
    assert seen == [(0, 2), (2, 4), (4, 6), (6, 8)]
