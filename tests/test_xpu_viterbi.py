# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Intel XPU (SYCL) FITQ 2.0 encoder/decoder bit-exact parity tests.

GPU parity tests mirror tests/test_metal_viterbi.py and are skipped when no Intel XPU
device is visible. CPU-only tests cover the coarse table bounds, SYCL registry/flags,
source static audit, SMEM guard, and pmvit dispatch routing.
"""
import numpy as np
import pytest
import torch

from fitq.convert.enc import pmvit, sycl
from fitq.convert.enc.pmvit import KernelStatusError, qbytes_ref
from fitq.format.codes import CODES_20, CodeChoice

XPU_AVAILABLE = sycl.is_xpu_available()


@pytest.mark.parametrize("name", CODES_20)
def test_coarse_table_bounds_and_low_bytes(name):
    pm = CodeChoice(name, snapshot="2.0").pm
    assert pm.fitq2["max_c"] < 256 // pm.V
    if pm.kS_c < 8:
        return  # No low-byte pruning for these codes.
    # Hold the low byte fixed while changing the parent and higher symbol bits.
    high = torch.tensor([0, 1, 255, 1234567, 0xFFFFFF]) << 8
    states = (high[:, None] | torch.arange(256)) & ((1 << pm.L) - 1)
    for phase in range(4):
        low = qbytes_ref(states, phase, pm)[..., ::4]
        assert torch.equal(low, low[:1].expand_as(low))


def test_sycl_backend_registry_flags_and_source_audit():
    expected_kernels = {
        "fitq2_enc": ("fitq2_enc_xpu", "fitq2_viterbi_xpu.sycl", ()),
        "fitq2_v16_fused": ("fitq2_v16_fused_xpu", "fitq2_v16_fused_xpu.sycl", ("fitq2_common_xpu.hpp",)),
        "fitq2_v8_fused": ("fitq2_v8_fused_xpu", "fitq2_v8_fused_xpu.sycl", ("fitq2_common_xpu.hpp",)),
        "fitq2_v4_fused": ("fitq2_v4_fused_xpu", "fitq2_v4_fused_xpu.sycl", ("fitq2_common_xpu.hpp",)),
    }
    assert list(sycl.SYCL_KERNELS.keys()) == list(expected_kernels.keys())
    for kname, expected in expected_kernels.items():
        assert sycl.SYCL_KERNELS[kname] == expected
        assert len(sycl.kernel_hash(kname)) == 64
    assert set(sycl.sycl_sources()) == {
        "fitq2_common_xpu.hpp",
        "fitq2_viterbi_xpu.sycl",
        "fitq2_v16_fused_xpu.sycl",
        "fitq2_v8_fused_xpu.sycl",
        "fitq2_v4_fused_xpu.sycl",
    }
    assert set(sycl.stamp()) >= {"torch", "python", "machine", "icpx"}
    assert sycl.cache_root().name == "sycl"
    assert sycl.SYCL_CFLAGS == [
        "-std=c++20", "-O3", "-fno-fast-math", "-ffp-model=precise", "-ffp-contract=off",
        "-fsycl-device-code-split=per_kernel",
        "-Wno-overriding-option",
    ]

    for fname in sycl.sycl_sources():
        src = (sycl.HERE / fname).read_text(encoding="utf-8")
        for token in ("__syncthreads", "__shared__", "__fadd_rn", "__float_as_uint",
                      "cudaStream_t", "CUDAGuard", "<<<", "XPUGuard"):
            assert token not in src, f"CUDA-only/invalid symbol {token!r} left in SYCL file {fname}"

    ref_src = (sycl.HERE / "fitq2_viterbi_xpu.sycl").read_text(encoding="utf-8")
    for token in ("struct Fitq2ViterbiPassKernel", "struct Fitq2MergeBestKernel",
                  "struct Fitq2DecodeKernel", "sycl::group_barrier", "sycl::local_accessor",
                  "sycl::bit_cast", "PYBIND11_MODULE", "fitq2_enc_xpu.encode_tiles",
                  "fitq2_enc_xpu.decode", "0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u",
                  "0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u",
                  "c10/core/DeviceGuard.h", "c10::DeviceGuard",
                  "sycl::address_space_cast<sycl::access::address_space::local_space,",
                  "template <bool UseFP64>", "Fitq2ViterbiPassKernel<UseFP64>"):
        assert token in ref_src, f"missing expected SYCL source token {token!r}"

    for kname, (mod, fname, _) in expected_kernels.items():
        if kname == "fitq2_enc":
            continue
        fsrc = (sycl.HERE / fname).read_text(encoding="utf-8")
        for token in ("fitq2_common_xpu.hpp", "encode_tiles_ldlq", "PYBIND11_MODULE",
                      "[[sycl::reqd_sub_group_size(32)]]", "c10::DeviceGuard"):
            assert token in fsrc, f"missing expected token {token!r} in {fname}"


def test_xpu_smem_limit_guard_refuses_before_launch(monkeypatch):
    monkeypatch.setattr(sycl, "max_smem_bytes", lambda dev=None: 65536)
    with pytest.raises(RuntimeError, match="93248.*65536"):
        pmvit._check_fitq2_ref_smem(torch.device("xpu", 0), "fq4")

    loaded: list = []
    monkeypatch.setattr(pmvit, "_load_enc", lambda name, dev=None: loaded.append((name, dev)))

    class _FakeXpuTensor:
        is_cuda = False
        is_mps = False
        is_xpu = True
        shape = (4, 64, 4)
        device = torch.device("xpu", 0)
        dtype = torch.float32

        def float(self):
            return self

        def contiguous(self):
            return self

    pm_ref = CodeChoice("fq4", effort="keep256", kernel="generic", snapshot="2.0-dev").pm
    with pytest.raises(RuntimeError, match="93248.*65536"):
        pm_ref._encode(_FakeXpuTensor(), keep=256, info=None)
    assert loaded == [], f"load must not run when SMEM guard refuses; got {loaded}"

    # On 64 KiB SLM, compact fused (<= 48 KiB) skips 93 KB ref spot-checks cleanly.
    pm_auto = CodeChoice("fq4", effort="keep256", kernel="auto", snapshot="2.0-dev").pm
    assert pm_auto._spot_check_indices(_FakeXpuTensor(), 0) is None

    # On 32 KiB SLM (< 48 KiB compact fused), kernel='auto' refuses before loading.
    monkeypatch.setattr(sycl, "max_smem_bytes", lambda dev=None: 32768)
    pm_low = CodeChoice("fq4", effort="keep256", kernel="auto", snapshot="2.0-dev").pm
    with pytest.raises(RuntimeError, match="49152.*32768"):
        pm_low._encode(_FakeXpuTensor(), keep=256, info=None)
    assert loaded == []


def test_xpu_fitq2_dispatch_routing_all_15_codes(monkeypatch):
    monkeypatch.setattr(sycl, "max_smem_bytes", lambda dev=None: 131072)
    calls: list = []

    class _FakeXpuExt:
        def __init__(self, ext_name: str):
            self.ext_name = ext_name

        def encode_tiles(self, x, K, starts, mode_id, V, L, kS_c, f_bits, sc, delta, max_c, centre, unit):
            calls.append(("encode", self.ext_name, x.code_name, mode_id, V))
            return (torch.zeros((x.shape[0], x.shape[1]), dtype=torch.int64),
                    torch.zeros((x.shape[0],), dtype=torch.int32))

        def encode_tiles_ldlq(self, x_raw, s_row, K, starts, mode_id, V, L, kS_c, f_bits, sc, delta, max_c,
                              centre, unit, out_dec, diff_out, acc):
            calls.append(("ldlq", self.ext_name, x_raw.code_name, mode_id, V))
            B = x_raw.shape[0] // 16
            return (torch.zeros((B, 256 // V), dtype=torch.int64),
                    torch.zeros((B,), dtype=torch.int32))

        def decode(self, st, par0, mode_id, V, f_bits, sc, delta):
            calls.append(("decode", self.ext_name, st.code_name, mode_id, V))
            return torch.zeros((*st.shape, V), dtype=torch.uint8)

    monkeypatch.setattr(pmvit, "_load_enc", lambda name, dev=None: _FakeXpuExt(name))

    class _FakeXpuTensor:
        is_cuda = False
        is_mps = False
        is_xpu = True
        device = torch.device("xpu", 0)
        dtype = torch.float32

        def __init__(self, shape, code_name: str):
            self.shape = shape
            self.code_name = code_name

        def dim(self):
            return len(self.shape)

        def float(self):
            return self

        def contiguous(self):
            return self

    expected_by_v = {16: "fitq2_v16_fused", 8: "fitq2_v8_fused", 4: "fitq2_v4_fused"}
    for cname in CODES_20:
        cc = CodeChoice(cname, effort="1x", snapshot="2.0-dev", starts=2)
        pm = cc.pm
        assert pm.pass_kernel(device=torch.device("xpu", 0)) == "fitq2_xpu_fused"
        assert pm._reference().pass_kernel(device=torch.device("xpu", 0)) == "fitq2_xpu_ref"
        nsteps = 256 // cc.V
        x_xpu = _FakeXpuTensor((2, nsteps, cc.V), cname)
        st = pm._encode(x_xpu, keep=None, info=None)
        assert st.shape == (2, nsteps)
        assert calls[-1] == ("encode", expected_by_v[cc.V], cname, int(pm.fitq2["mode_id"]), cc.V)

        x_raw = _FakeXpuTensor((32, 16), cname)
        assert pm.ldlq_fused_ok(x_raw) is True
        assert pm._reference().ldlq_fused_ok(x_raw) is False
        st_ldlq = pm.encode_ldlq_fused(x_raw, _FakeXpuTensor((32,), cname))
        assert st_ldlq.shape == (2, nsteps)
        assert calls[-1] == ("ldlq", expected_by_v[cc.V], cname, int(pm.fitq2["mode_id"]), cc.V)

        st_ref = pm._reference()._encode(x_xpu, keep=None, info=None)
        assert st_ref.shape == (2, nsteps)
        assert calls[-1] == ("encode", "fitq2_enc", cname, int(pm.fitq2["mode_id"]), cc.V)

        st_xpu = _FakeXpuTensor((2, nsteps), cname)
        qb = pm.qbytes(st_xpu)
        assert qb.shape == (2, nsteps, cc.V)
        assert calls[-1] == ("decode", "fitq2_enc", cname, int(pm.fitq2["mode_id"]), cc.V)

    # 32 KiB SLM disables ldlq_fused_ok
    monkeypatch.setattr(sycl, "max_smem_bytes", lambda dev=None: 32768)
    assert CodeChoice("fq4", effort="1x", snapshot="2.0-dev").pm.ldlq_fused_ok(_FakeXpuTensor((32, 16), "fq4")) is False

    pm_cpu = CodeChoice("fq4", effort="fast", snapshot="2.0-dev").pm
    with pytest.raises(RuntimeError, match="CUDA, ROCm, or Apple Silicon MPS"):
        pm_cpu._encode(torch.zeros(2, 64, 4, dtype=torch.float32), keep=None, info=None)


def _reference_pass(pm, x, keep, roll, end=None):
    """Enumerate every allowed symbol. Rank before and after group deduplication."""
    groups = torch.tensor([0 if end is None else end])
    costs = torch.zeros(1)
    history = []
    for t in range(len(x)):
        tx = (t + roll) % len(x)
        remaining = (len(x) - t - 1) * pm.kS_c
        forced = 0 if end is None else min(pm.kS_c, max(0, pm.LG - remaining))
        lo = (end >> remaining) & ((1 << forced) - 1) if forced else 0
        symbols = torch.arange(lo, 1 << pm.kS_c, 1 << forced)
        states = ((groups[:, None] << pm.kS_c) | symbols).flatten()
        coarse = qbytes_ref(states, tx, pm)
        q = coarse[..., None] + pm.delta * torch.arange(1 << pm.f_bits)
        values = (q.float() - pm.centre) * pm.unit
        error, fine = (x[tx, :, None] - values).square().min(-1)
        # Accumulate the V coordinates in order before adding the parent.
        step = error[:, 0]
        for col in range(1, pm.V):
            step = step + error[:, col]
        total = step + costs.repeat_interleave(len(symbols))

        raw = np.lexsort((states.numpy(), total.numpy()))[:4096]
        _, first = np.unique(states.numpy()[raw] & pm.maskG, return_index=True)
        winners = raw[first]
        chosen = winners[np.argsort(total.numpy()[winners], kind="stable")[:keep]]
        groups = states[chosen] & pm.maskG
        costs = total[chosen]
        packed = states[chosen]
        if pm.f_bits:
            for v in range(pm.V):
                packed |= fine[chosen, v] << (32 + 4 * v)
        history.append((packed, chosen // len(symbols)))

    result = torch.empty(len(x), dtype=torch.int64)
    slot = 0
    for t in reversed(range(len(x))):
        states, parents = history[t]
        result[t] = states[slot]
        slot = parents[slot]
    return result


@pytest.mark.skipif(not XPU_AVAILABLE, reason="requires the Intel XPU encoder")
@pytest.mark.parametrize("name", CODES_20)
def test_xpu_beam_matches_exhaustive_search(name):
    pm = CodeChoice(name, snapshot="2.0", starts=1).pm
    # Cross the 4096-candidate cap and exercise both small and full beams.
    keep = 1024 if name == "fq3p5" else (4096 >> pm.kS_c) + 3
    # Eight steps leave a partial final checkpoint for 10-bit symbols.
    steps = 8 if pm.kS_c == 10 else 12
    x = torch.randn(3, steps, pm.V, generator=torch.Generator().manual_seed(17))
    x[1].zero_()
    x[2, 0, 0] = 1e18  # Exercise the exact cutoff tie path.
    result = pm.encode(x.to("xpu"), keep=keep).cpu()
    for tile, actual in zip(x, result):
        mid = len(tile) // 2
        first = _reference_pass(pm, tile, keep, mid)
        end = int(first[mid - 1]) & pm.maskG
        expected = _reference_pass(pm, tile, keep, 0, end)
        assert torch.equal(actual, expected)
    assert pm.check_tailbiting(result)
    assert torch.equal(pm.qbytes(result.to("xpu")).cpu(), pm.qbytes(result))
    # A single corrupt symbol must break the overlap with its successor.
    result[0, 0] ^= 1
    assert not pm.check_tailbiting(result)


@pytest.mark.skipif(not XPU_AVAILABLE, reason="requires the Intel XPU encoder")
def test_xpu_best_cyclic_start():
    pm = CodeChoice("fq3", snapshot="2.0", starts=4).pm
    keep = 33
    x = torch.randn(16, pm.V, generator=torch.Generator().manual_seed(41))
    paths = []
    mid = len(x) // 2
    for roll in range(0, len(x), 4):
        first = _reference_pass(pm, x, keep, roll + mid)
        end = int(first[mid - 1]) & pm.maskG
        second = _reference_pass(pm, x, keep, roll, end)
        paths.append(torch.roll(second, roll))
    paths = torch.stack(paths)
    mse = (x - pm.decode(paths)).square().double().mean((1, 2)).float()
    result = pm.encode(x[None].to("xpu"), keep=keep).cpu()
    assert torch.equal(result[0], paths[mse.argmin()])


@pytest.mark.skipif(not XPU_AVAILABLE, reason="requires the Intel XPU encoder")
def test_xpu_nonfinite_status_across_starts():
    pm = CodeChoice("fq3", snapshot="2.0", starts=4).pm
    x = torch.zeros(4, 16, 4)
    x[1:, -1, -1] = torch.tensor([float("nan"), float("inf"), -float("inf")])
    with pytest.raises(KernelStatusError, match=r"non-finite targets .* in 3 sequence"):
        pm.encode(x.to("xpu"), keep=32)


@pytest.mark.skipif(not XPU_AVAILABLE, reason="requires the Intel XPU encoder")
@pytest.mark.parametrize("name", CODES_20)
def test_xpu_decode_matches_reference(name):
    pm = CodeChoice(name, snapshot="2.0", starts=1).pm
    nsteps = 256 // pm.V
    x = torch.randn(2, nsteps, pm.V, generator=torch.Generator().manual_seed(23))
    states = pm.encode(x.to("xpu"), keep=64).cpu()
    for par0 in (0, 1, 2, 3):
        q_xpu = pm.qbytes(states.to("xpu"), par0=par0).cpu()
        q_cpu = pm.qbytes(states, par0=par0)
        assert torch.equal(q_xpu, q_cpu)
        dec_xpu = pm.decode(states.to("xpu"), par0=par0).cpu()
        dec_cpu = pm.decode(states, par0=par0)
        assert torch.equal(dec_xpu, dec_cpu)


@pytest.mark.skipif(not XPU_AVAILABLE, reason="requires the Intel XPU encoder")
def test_xpu_multi_device_parity():
    n = torch.xpu.device_count()
    if n < 2:
        pytest.skip("requires >= 2 visible Intel XPU devices")
    pm = CodeChoice("fq3", snapshot="2.0", starts=2).pm
    x = torch.randn(4, 16, pm.V, generator=torch.Generator().manual_seed(53))
    outs = []
    for i in range(min(2, n)):
        st = pm.encode(x.to(f"xpu:{i}"), keep=32).cpu()
        q = pm.qbytes(st.to(f"xpu:{i}")).cpu()
        outs.append((st, q))
    assert torch.equal(outs[0][0], outs[1][0])
    assert torch.equal(outs[0][1], outs[1][1])


@pytest.mark.skipif(not XPU_AVAILABLE, reason="requires the Intel XPU encoder")
def test_xpu_extension_smem_constant():
    ext = sycl.load_sycl("fitq2_enc")
    assert int(ext.smem_bytes()) == pmvit.FITQ2_REF_SMEM_BYTES == 93248


@pytest.mark.skipif(not XPU_AVAILABLE, reason="requires the Intel XPU encoder")
@pytest.mark.parametrize("name", CODES_20)
def test_xpu_fused_matches_ref_all_15_codes(name):
    """0-bit exact parity between compact fused SYCL (kernel='auto') and reference SYCL (kernel='generic')."""
    for starts in (1, 4):
        pm_fused = CodeChoice(name, effort="1x", kernel="auto", starts=starts, snapshot="2.0").pm
        pm_ref = CodeChoice(name, effort="1x", kernel="generic", starts=starts, snapshot="2.0").pm
        nsteps = 256 // pm_fused.V
        x = torch.randn(4, nsteps, pm_fused.V, generator=torch.Generator().manual_seed(101 + starts)).to("xpu")
        st_fused = pm_fused.encode(x)
        st_ref = pm_ref.encode(x)
        assert torch.equal(st_fused, st_ref), f"{name} (starts={starts}): SYCL fused diverged from fitq2_enc!"


@pytest.mark.skipif(not XPU_AVAILABLE, reason="requires the Intel XPU encoder")
@pytest.mark.parametrize("name", CODES_20)
def test_xpu_ldlq_fused_matches_ref_all_15_codes(name):
    """0-bit exact parity of fused row-major 16x16 LDLQ path (including strided slice & deferred_status)."""
    pm = CodeChoice(name, effort="1x", kernel="auto", starts=2, snapshot="2.0").pm
    pm_ref = CodeChoice(name, effort="1x", kernel="generic", starts=2, snapshot="2.0").pm
    nsteps = 256 // pm.V
    B = 4
    g = torch.Generator().manual_seed(202)
    # Strided 16-col slice inside a wider 32-col matrix to exercise non-contiguous row stride
    W_full = torch.randn(B * 16, 32, generator=g, dtype=torch.float32).to("xpu")
    X_raw = W_full[:, :16]
    s_row = (torch.rand(B * 16, generator=g, dtype=torch.float32) * 0.5 + 0.1).to("xpu")
    assert pm.ldlq_fused_ok(X_raw)

    out_dec = torch.empty_like(X_raw)
    diff_out = torch.empty_like(X_raw)
    with pmvit.deferred_status():
        st_ldlq = pm.encode_ldlq_fused(X_raw, s_row, out_dec=out_dec, diff_out=diff_out)

    X_scaled = (X_raw.reshape(B, 16, 16) / s_row.reshape(B, 16, 1)).reshape(B, nsteps, pm.V)
    st_ref = pm_ref.encode(X_scaled)
    exp_dec = (pm_ref.decode(st_ref).reshape(B, 16, 16) * s_row.reshape(B, 16, 1)).reshape(B * 16, 16)
    exp_diff = X_raw - exp_dec
    assert torch.equal(st_ldlq, st_ref), f"{name}: SYCL encode_ldlq_fused states != fitq2_enc!"
    assert torch.equal(out_dec, exp_dec), f"{name}: SYCL encode_ldlq_fused out_dec mismatch!"
    assert torch.equal(diff_out, exp_diff), f"{name}: SYCL encode_ldlq_fused diff_out mismatch!"
