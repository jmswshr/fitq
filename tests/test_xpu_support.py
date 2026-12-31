# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Intel XPU (torch.xpu) accelerator-layer support tests.

CPU-only tests cover the accel shim, ONEAPI_DEVICE_SELECTOR pinning / opencl:cpu hiding,
zero-init parent detection and probe, compat helpers, cholesky routing decisions, build
delegation, and streamio device detection. GPU tests are skipped when no XPU is visible.
"""
from __future__ import annotations

import json
import os
import sys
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


def _fake_non_xpu_build(monkeypatch, *, cuda: str | None = None, hip: str | None = None):
    monkeypatch.setattr(torch.version, "xpu", None, raising=False)
    monkeypatch.setattr(torch.version, "cuda", cuda, raising=False)
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    monkeypatch.setattr(accel, "_xpu_runtime_present", lambda: False)
    monkeypatch.setattr(orch, "_xpu_runtime_present", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_accel_detection_wrappers_and_oom_errors(monkeypatch):
    _fake_non_xpu_build(monkeypatch)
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


def test_gpu0_device_zero_init_helper(monkeypatch):
    _fake_non_xpu_build(monkeypatch, cuda="12.4")
    assert orch.gpu0_device() == "cuda:0"
    _fake_xpu_build(monkeypatch, available=True)
    assert orch.gpu0_device() == "xpu:0"


def test_hout_gmm_falls_back_to_per_expert_matmul_on_non_cuda():
    from fitq.convert.hout import _gmm

    a = torch.randn(4, 8, dtype=torch.bfloat16)
    b = torch.randn(2, 8, 16, dtype=torch.bfloat16)
    offs = torch.tensor([2, 4], dtype=torch.int32)
    out = _gmm(a, b, offs)
    expected = torch.cat([a[:2] @ b[0], a[2:4] @ b[1]])
    assert torch.equal(out, expected)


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
    expected = ["fitq2_enc", "fitq2_v16_fused", "fitq2_v8_fused", "fitq2_v4_fused"]
    assert cuda_build.runtime_kernels() == expected
    srcs = cuda_build.sources()
    for fname in ("fitq2_viterbi_xpu.sycl", "fitq2_v16_fused_xpu.sycl",
                  "fitq2_v8_fused_xpu.sycl", "fitq2_v4_fused_xpu.sycl", "fitq2_common_xpu.hpp"):
        assert fname in srcs and len(srcs[fname]) == 64

    from fitq.convert.enc import sycl
    from fitq.convert.enc.sycl import build as sycl_build

    built: list = []
    monkeypatch.setattr(sycl, "load_sycl", lambda name: built.append(name))
    monkeypatch.setattr(cuda_build, "missing_kernels", lambda names=None, arch=None: list(expected))
    assert cuda_build.prebuild_missing() == expected
    assert built == expected

    argv_seen: list = []
    monkeypatch.setattr(sycl_build, "main", lambda argv=None: argv_seen.append(list(argv or [])) or 0)
    assert cuda_build.main([]) == 0
    assert argv_seen == [[
        "--kernel", "fitq2_enc",
        "--kernel", "fitq2_v16_fused",
        "--kernel", "fitq2_v8_fused",
        "--kernel", "fitq2_v4_fused",
    ]]


def test_build_prebuild_child_env_hides_gpus(monkeypatch):
    _fake_non_xpu_build(monkeypatch, cuda="12.4")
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


def test_accel_sm_count_uses_xpu_compute_units(monkeypatch):
    _fake_xpu_build(monkeypatch, available=True)
    props = types.SimpleNamespace(max_compute_units=32, gpu_eu_count=256)
    monkeypatch.setattr(torch.xpu, "get_device_properties", lambda dev=None: props)
    assert accel.sm_count(torch.device("xpu", 0)) == 32


def test_maths_device_maps_cuda_and_auto_to_xpu(monkeypatch):
    from fitq.convert.runner import maths_device

    _fake_xpu_build(monkeypatch, available=True)
    assert maths_device("auto") == "xpu:0"
    assert maths_device("cuda") == "xpu:0"
    assert maths_device("cuda:1") == "xpu:1"
    assert maths_device("xpu:2") == "xpu:2"
    assert maths_device("cpu") == "cpu"


def test_plan_resolve_hw_honors_oneapi_and_ze_selectors(monkeypatch):
    from fitq import plan as fq_plan

    fake_gpus = [
        {"id": "0", "vram_total_gib": 31.9, "vram_free_gib": 30.0},
        {"id": "1", "vram_total_gib": 31.9, "vram_free_gib": 28.0},
        {"id": "2", "vram_total_gib": 31.9, "vram_free_gib": 27.0},
    ]
    monkeypatch.setattr(probe, "probe_hardware", lambda target_path=".": {
        "gpus": fake_gpus, "unified_memory": False,
    })
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:1,2")
    monkeypatch.delenv("ZE_AFFINITY_MASK", raising=False)
    n, free_b, uni = fq_plan._resolve_plan_hw(None)
    assert n == 2 and free_b == int(27.0 * (1 << 30)) and uni is False

    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "opencl:cpu")
    n, free_b, uni = fq_plan._resolve_plan_hw(None)
    assert (n, free_b, uni) == (1, None, False)

    monkeypatch.delenv("ONEAPI_DEVICE_SELECTOR")
    monkeypatch.setenv("ZE_AFFINITY_MASK", "0,2")
    n, free_b, uni = fq_plan._resolve_plan_hw(None)
    assert n == 2 and free_b == int(27.0 * (1 << 30))


def test_gdn_scoped_matmul_ieee_skips_cuda_backend_on_xpu(monkeypatch):
    from fitq.convert.runtime import gdn_fast

    _fake_xpu_build(monkeypatch, available=True)

    class _Boom:
        @property
        def allow_tf32(self):
            raise AssertionError("CUDA TF32 flag read on XPU")

    monkeypatch.setattr(torch.backends, "cuda", types.SimpleNamespace(matmul=_Boom()))
    with gdn_fast._ScopedMatmulIEEE():
        pass


def test_xpu_preflight_uses_icpx_and_sycl_cache(monkeypatch, tmp_path):
    from fitq.convert.enc import sycl
    from fitq.convert.runtime import preflight as fq_preflight

    _fake_xpu_build(monkeypatch, available=True)
    icpx = tmp_path / "icpx"
    icpx.write_text(
        "#!/bin/sh\necho 'Intel(R) oneAPI DPC++/C++ Compiler 2026.1.1 (release 2026.1.1)'\n",
        encoding="utf-8",
    )
    icpx.chmod(0o755)
    monkeypatch.setattr(sycl, "_icpx_path", lambda: str(icpx))
    monkeypatch.setattr(
        cuda_build, "cuda_home",
        lambda: (_ for _ in ()).throw(AssertionError("CUDA_HOME must not be queried on XPU")),
    )
    bdir = tmp_path / "sycl_build"
    bdir.mkdir()
    monkeypatch.setattr(sycl, "build_dir", lambda name: bdir)

    expected_xpu = ["fitq2_enc", "fitq2_v16_fused", "fitq2_v8_fused", "fitq2_v4_fused"]
    assert fq_preflight.needed_cuda_extensions({"fitq_format": "2.0"}, (8, 0)) == expected_xpu
    assert fq_preflight.extensions_cached({"fitq_format": "2.0"}, (8, 0)) is False
    meta = fq_preflight.check_cuda_preflight(
        plan={"fitq_format": "2.0"}, selected_arch=None, run_nvcc_probe=True,
    )
    assert meta["torch_xpu"] == "2.16.0+xpu"
    assert meta["nvcc"] is None
    assert meta["sycl_cached"] is False
    assert "2026.1.1" in (meta["icpx"] or "")

    for kname in expected_xpu:
        mod = sycl.SYCL_KERNELS[kname][0]
        (bdir / f"{mod}.so").write_bytes(b"fake")
    (bdir / sycl.STAMP).write_text(json.dumps(sycl.stamp()), encoding="utf-8")
    assert fq_preflight.extensions_cached({"fitq_format": "2.0"}, (8, 0)) is True
    meta2 = fq_preflight.check_cuda_preflight(plan={"fitq_format": "2.0"}, selected_arch=None)
    assert meta2["sycl_cached"] is True

    meta3 = fq_preflight.collect_toolchain_metadata()
    assert meta3["torch_xpu"] == "2.16.0+xpu"
    assert meta3["nvcc"] is None
    assert meta3["icpx"]

    monkeypatch.setattr(sycl, "_icpx_path", lambda: None)
    with pytest.raises(RuntimeError, match="icpx"):
        fq_preflight.check_cuda_preflight(plan={"fitq_format": "2.0"}, selected_arch=None)


def test_eval_ref_cache_xpu_compute_tag_handles_dict_capability(monkeypatch):
    from fitq.eval_ref_cache import compute_ref_cache_key, device_compute_tag

    monkeypatch.setattr(
        torch.xpu, "get_device_capability",
        lambda dev=None: {"architecture": 57891, "device_id": 0, "local_mem_size": 131072},
    )
    tag = device_compute_tag(torch.device("xpu:0"))
    assert tag == "xpu:arch57891"

    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda dev=None: {"device_id": 1})
    assert device_compute_tag(torch.device("xpu:0")) == "xpu"
    monkeypatch.setattr(torch.xpu, "get_device_capability", lambda dev=None: (_ for _ in ()).throw(RuntimeError("no cap")))
    assert device_compute_tag(torch.device("xpu:0")) == "xpu"

    ids = torch.tensor([[1, 2, 3]], dtype=torch.int64)
    mask = torch.tensor([[True, True, True]], dtype=torch.bool)
    kw = dict(
        model_fp="fp", dtype="bf16", trust_remote_code=False, ids=ids, score_mask=mask,
        row_lens=[3], eff_bs=1, score_tokens_mode="all", scored_tokens=3,
    )
    k1, fp1 = compute_ref_cache_key(device_tag="xpu:arch57891", **kw)
    k2, fp2 = compute_ref_cache_key(device_tag="xpu:arch12345", **kw)
    assert k1 != k2
    assert fp1["device_tag"] == "xpu:arch57891" and fp2["device_tag"] == "xpu:arch12345"


def test_eval_shards_xpu_env_and_device_mapping(monkeypatch):
    from fitq.eval_shards import (
        _default_worker_device_and_env,
        parse_eval_gpus,
        resolve_single_gpu_device,
    )
    from fitq.eval_text import EvalError

    _fake_xpu_build(monkeypatch, available=True)
    assert resolve_single_gpu_device("2") == "xpu:2"
    assert _default_worker_device_and_env("3") == (
        "xpu:0",
        {"ONEAPI_DEVICE_SELECTOR": "level_zero:3", "ZE_AFFINITY_MASK": ""},
    )

    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:1,2")
    assert resolve_single_gpu_device("1") == "xpu:0"
    assert resolve_single_gpu_device("2") == "xpu:1"
    assert parse_eval_gpus("auto") == ["1", "2"]
    assert parse_eval_gpus("1") == ["2"]
    assert parse_eval_gpus("1", device="xpu:1") == ["2"]
    with pytest.raises(EvalError, match="Conflicting"):
        parse_eval_gpus("1", device="xpu:0")

    monkeypatch.delenv("ONEAPI_DEVICE_SELECTOR")
    monkeypatch.setenv("ZE_AFFINITY_MASK", "2,3")
    assert resolve_single_gpu_device("2") == "xpu:0"
    assert resolve_single_gpu_device("3") == "xpu:1"
    assert parse_eval_gpus("auto") == ["2", "3"]

    monkeypatch.delenv("ZE_AFFINITY_MASK")
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "opencl:cpu")
    with pytest.raises(EvalError, match="is empty"):
        parse_eval_gpus("auto")


def test_heal_multi_gpu_worker_env_xpu_and_cuda(monkeypatch):
    from fitq.heal import multi_gpu as mg

    _fake_non_xpu_build(monkeypatch, cuda="12.4")
    assert mg._worker_gpu_env("2") == {
        "CUDA_VISIBLE_DEVICES": "2",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }

    _fake_xpu_build(monkeypatch, available=True)
    env = mg._worker_gpu_env("2")
    assert env == {"ONEAPI_DEVICE_SELECTOR": "level_zero:2", "ZE_AFFINITY_MASK": None}
    assert "CUDA_VISIBLE_DEVICES" not in env

    monkeypatch.setenv("ZE_AFFINITY_MASK", "1")
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:0")
    mg._apply_worker_gpu_env(env)
    assert os.environ["ONEAPI_DEVICE_SELECTOR"] == "level_zero:2"
    assert "ZE_AFFINITY_MASK" not in os.environ

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "9")
    mg._apply_worker_gpu_env({"CUDA_VISIBLE_DEVICES": "4"})
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "4"
    mg._apply_worker_gpu_env({"CUDA_VISIBLE_DEVICES": None})
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_heal_kernels_libdevice_selection_prefers_backend_agnostic(monkeypatch):
    from fitq.heal import kernels

    assert kernels._LIBDEVICE_CANDIDATES == (
        "triton.language.extra.libdevice",
        "triton.language.extra.intel.libdevice",
        "triton.language.extra.cuda.libdevice",
    )
    monkeypatch.setattr(kernels, "HAS_TRITON", True)

    def _fake(name, *, with_rint=True):
        mod = types.ModuleType(name)
        if with_rint:
            mod.rint = lambda x: x
        return mod

    agnostic, intel, cuda = kernels._LIBDEVICE_CANDIDATES
    monkeypatch.setitem(sys.modules, agnostic, _fake(agnostic))
    monkeypatch.setitem(sys.modules, intel, _fake(intel))
    monkeypatch.setitem(sys.modules, cuda, _fake(cuda))
    assert kernels._select_tl_libdevice() is sys.modules[agnostic]

    monkeypatch.setitem(sys.modules, agnostic, _fake(agnostic, with_rint=False))
    assert kernels._select_tl_libdevice() is sys.modules[intel]

    monkeypatch.setitem(sys.modules, agnostic, None)
    monkeypatch.setitem(sys.modules, intel, None)
    assert kernels._select_tl_libdevice() is sys.modules[cuda]

    monkeypatch.setitem(sys.modules, cuda, None)
    assert kernels._select_tl_libdevice() is None

    monkeypatch.setattr(kernels, "HAS_TRITON", False)
    assert kernels._select_tl_libdevice() is None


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
