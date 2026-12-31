// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Morrowmake
//
// Shared Intel XPU (SYCL / DPC++) Wave32 sub-group primitives, exact IEEE
// directed-rounding helpers, SLM/global atomic wrappers, coarse evaluators,
// exact tail-biting Viterbi fallback pass, multi-start merge, fused LDLQ IO
// kernels, and host validation utilities for all FITQ 2.0 SYCL encoders.

#pragma once

#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <algorithm>
#include <vector>

namespace fitq2_xpu {

// ============================================================================
// Common Constants, Modes, Config & Frozen Hash Constants
// ============================================================================

static constexpr int FITQ2_NT_FB = 256;
static constexpr int FITQ2_MAX_K = 2048;
static constexpr int FITQ2_MAX_CAND = 4096;
static constexpr int FITQ2_MAX_NSTEPS = 64;
static constexpr int FITQ2_NBIN_SEL = 512;
static constexpr float FITQ2_X_LIMIT = 1e15f;
static constexpr int FITQ2_STATUS_NONFINITE = -999999;

static constexpr float FITQ2_INF = sycl::bit_cast<float>(0x7F800000u);

// Frozen FITQ shared hash constants (K_FITQ10).
static constexpr uint32_t D_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static constexpr uint32_t D_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

enum CoarseMode : int {
    MODE_Q2       = 1,   // V=4 or V=8, 0..30, centre=15.0
    MODE_Q3       = 2,   // V=4, 0..45, centre=22.5
    MODE_Q4       = 3,   // V=4, 0..60, centre=30.0
    MODE_U4_V8    = 16,  // V=8, 0..15, centre=7.5
    MODE_V16_TERN = 17,  // V=16, 0..2, centre=1.0
    MODE_V16_LIN  = 19,  // V=16, 0..3, centre=1.5
};

struct Fitq2Cfg {
    int mode;
    int V;         // 4, 8, or 16
    int L;         // state window bits (<= 32)
    int kS_c;      // coarse bits per step (1..12)
    int f_bits;    // fine planar bits per weight (0..4)
    int sc;        // coarse multiplier
    int delta;     // fine multiplier
    int max_c;     // max coarse byte value (<= 255)
    float centre;
    float unit;
};

struct alignas(8) uint2 {
    uint32_t x;
    uint32_t y;
};

struct alignas(16) uint4 {
    uint32_t x;
    uint32_t y;
    uint32_t z;
    uint32_t w;
};

inline uint2 make_uint2(uint32_t x, uint32_t y) { return uint2{x, y}; }
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return uint4{x, y, z, w}; }

inline bool fitq2_is_valid_mode_v(int64_t mode, int64_t V) {
    if (V == 4)  return mode == MODE_Q2 || mode == MODE_Q3 || mode == MODE_Q4;
    if (V == 8)  return mode == MODE_U4_V8 || mode == MODE_Q2;
    if (V == 16) return mode == MODE_V16_TERN || mode == MODE_V16_LIN;
    return false;
}

inline uint32_t fitq2_coarse_eval_q(uint32_t x, int ph, int mode, int q) {
    if (mode == MODE_Q2) {
        const uint32_t k = (q == 0) ? D_K0[ph] : D_K1[ph];
        const uint32_t A = x * k;
        return A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    } else if (mode == MODE_Q3) {
        const uint32_t A = x * D_K0[ph];
        const uint32_t B = x * D_K1[ph];
        return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    } else if (mode == MODE_Q4) {
        const uint32_t A = x * D_K0[ph];
        const uint32_t B = x * D_K1[ph];
        const uint32_t qA = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
        const uint32_t qB = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
        return qA + qB;
    } else if (mode == MODE_U4_V8) {
        const uint32_t A = x * D_K0[ph];
        return (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    } else if (mode == MODE_V16_TERN) {
        const uint32_t A = x * D_K0[ph];
        const uint32_t S = A - ((A >> 1) & 0x55555555u);
        return (S >> (2 * q)) & 0x03030303u;
    } else { // MODE_V16_LIN
        const uint32_t A = x * D_K0[ph];
        return (A >> (2 * q)) & 0x03030303u;
    }
}

// ============================================================================
// Scalar Bit, Exact IEEE Directed-Rounding & DP4A Primitives
// ============================================================================

inline uint32_t fitq2_float_as_uint(float x) { return sycl::bit_cast<uint32_t>(x); }
inline float fitq2_uint_as_float(uint32_t u) { return sycl::bit_cast<float>(u); }
inline float fitq2_int_as_float(int32_t i) { return sycl::bit_cast<float>(i); }

// Compiled with -fno-fast-math -ffp-model=precise -ffp-contract=off.
inline float fitq2_fadd_rn(float a, float b) { return a + b; }

inline float fitq2_fadd_rd(float a, float b) {
    const float s = a + b;
    if (!sycl::isfinite(s)) return s;
    const float v = s - a;
    const float e = (a - (s - v)) + (b - v);
    return (e < 0.0f) ? sycl::nextafter(s, -FITQ2_INF) : s;
}

inline float fitq2_fadd_ru(float a, float b) {
    const float s = a + b;
    if (!sycl::isfinite(s)) return s;
    const float v = s - a;
    const float e = (a - (s - v)) + (b - v);
    return (e > 0.0f) ? sycl::nextafter(s, FITQ2_INF) : s;
}

inline float fitq2_fsub_rd(float a, float b) { return fitq2_fadd_rd(a, -b); }
inline float fitq2_fsub_ru(float a, float b) { return fitq2_fadd_ru(a, -b); }

inline float fitq2_fmul_rd(float a, float b) {
    const float p = a * b;
    if (!sycl::isfinite(p)) return p;
    const float e = sycl::fma(a, b, -p);
    return (e < 0.0f) ? sycl::nextafter(p, -FITQ2_INF) : p;
}

inline float fitq2_fmul_ru(float a, float b) {
    const float p = a * b;
    if (!sycl::isfinite(p)) return p;
    const float e = sycl::fma(a, b, -p);
    return (e > 0.0f) ? sycl::nextafter(p, FITQ2_INF) : p;
}

inline float fitq2_fdiv_rd(float a, float b) {
    // Exact IEEE FP32 round-toward-minus-infinity for positive b without FP64 ops.
    float r = a / b;
    if (sycl::isfinite(r) && sycl::fma(-r, b, a) < 0.0f) {
        r = sycl::nextafter(r, -FITQ2_INF);
    }
    return r;
}

inline int fitq2_float2int_rd(float x) { return static_cast<int>(sycl::floor(x)); }
inline int fitq2_float2int_ru(float x) { return static_cast<int>(sycl::ceil(x)); }
inline int fitq2_float2int_rn(float x) { return static_cast<int>(sycl::rint(x)); }

inline int fitq2_clz(uint32_t x) { return static_cast<int>(sycl::clz(x)); }
inline int fitq2_ffs(uint32_t x) { return (x == 0u) ? 0 : (static_cast<int>(sycl::ctz(x)) + 1); }
inline int fitq2_popc(uint32_t x) { return static_cast<int>(sycl::popcount(x)); }
inline uint32_t fitq2_bfind_u32(uint32_t x) {
    return (x == 0u) ? 0xFFFFFFFFu : static_cast<uint32_t>(31 - static_cast<int>(sycl::clz(x)));
}
inline uint32_t fitq2_umulhi(uint32_t a, uint32_t b) { return sycl::mul_hi(a, b); }
inline uint32_t fitq2_funnelshift_l(uint32_t lo, uint32_t hi, uint32_t shift) {
    const uint64_t comb = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    return static_cast<uint32_t>((comb << (shift & 31u)) >> 32);
}

inline int fitq2_dp4a_s8(uint32_t a, uint32_t b, int c) {
    // Explicit signed int8x4 dot-accumulate (pattern-matched by Intel IGC to native Xe2 dp4a).
    const auto va = sycl::bit_cast<sycl::vec<int8_t, 4>>(a);
    const auto vb = sycl::bit_cast<sycl::vec<int8_t, 4>>(b);
    return static_cast<int>(va.s0()) * static_cast<int>(vb.s0())
         + static_cast<int>(va.s1()) * static_cast<int>(vb.s1())
         + static_cast<int>(va.s2()) * static_cast<int>(vb.s2())
         + static_cast<int>(va.s3()) * static_cast<int>(vb.s3())
         + c;
}

inline int fitq2_hist_shift_512(uint32_t span) {
    const int b = 32 - fitq2_clz(span);
    return (b > 9) ? (b - 9) : 0;
}

inline int fitq2_hist_shift_n(uint32_t span, int log2_bins) {
    const int b = 32 - fitq2_clz(span);
    return (b > log2_bins) ? (b - log2_bins) : 0;
}

// Compensated FP32-pair (TwoSum) exact accumulator for non-FP64 Intel GPUs (~48-bit precision).
struct Fitq2DF {
    float hi;
    float lo;
    inline void add(float x) {
        const float s = hi + x;
        const float v = s - hi;
        const float e = (hi - (s - v)) + (x - v);
        hi = s;
        lo = lo + e;
    }
    inline float to_float_div(int n) const {
        return (hi + lo) / static_cast<float>(n);
    }
};

// ============================================================================
// SLM & Global Address-Space-Safe Atomics & Memory Helpers
// ============================================================================

template <typename T>
inline auto slm_atomic(T* p) {
    auto lp = sycl::address_space_cast<
        sycl::access::address_space::local_space,
        sycl::access::decorated::no>(p);
    return sycl::atomic_ref<
        T, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
        sycl::access::address_space::local_space>(*lp);
}

template <typename T>
inline auto glb_atomic(T* p) {
    auto gp = sycl::address_space_cast<
        sycl::access::address_space::global_space,
        sycl::access::decorated::no>(p);
    return sycl::atomic_ref<
        T, sycl::memory_order::relaxed, sycl::memory_scope::device,
        sycl::access::address_space::global_space>(*gp);
}

inline uint32_t fitq2_smem_off(const void* p, const unsigned char* smem_base) {
    return static_cast<uint32_t>(reinterpret_cast<const unsigned char*>(p) - smem_base);
}

inline uint4 fitq2_ld_smem_u4(uint32_t off, const unsigned char* smem_base) {
    return *reinterpret_cast<const uint4*>(smem_base + off);
}

inline uint2 fitq2_ld_smem_u2(uint32_t off, const unsigned char* smem_base) {
    return *reinterpret_cast<const uint2*>(smem_base + off);
}

inline void fitq2_st_smem_u32(uint32_t off, uint32_t val, unsigned char* smem_base) {
    *reinterpret_cast<uint32_t*>(smem_base + off) = val;
}

inline uint32_t fitq2_smem_ld_relaxed_u32(const uint32_t* p) {
    return slm_atomic(const_cast<uint32_t*>(p)).load();
}

inline void fitq2_smem_red_or_u32(void* p, uint32_t v) {
    slm_atomic(reinterpret_cast<uint32_t*>(p)).fetch_or(v);
}

inline void fitq2_smem_red_add_s32(int* p, int v) {
    slm_atomic(p).fetch_add(v);
}

inline int fitq2_smem_atomic_add_s32(int* p, int v) {
    return slm_atomic(p).fetch_add(v);
}

// Sub-group-uniform SLM atomic-add + broadcast via a per-sub-group SLM slot.
// Avoids an Intel IGC (icpx 2026.1) miscompilation where
//   int b = 0; if (lane == 0) b = slm_atomic(p).fetch_add(n); b = select_from_group(sg, b, 0);
// drops lane 0's return value (broadcasting 0) when lane 0 does not directly consume b.
inline int fitq2_sg_atomic_add_s32(sycl::sub_group sg, int* counter, int delta, int* sg_bcast) {
    int* const slot = sg_bcast + static_cast<uint32_t>(sg.get_group_linear_id());
    if (sg.get_local_linear_id() == 0u) {
        const int prev = fitq2_smem_atomic_add_s32(counter, delta);
        slm_atomic(slot).store(prev);
    }
    sycl::group_barrier(sg);
    return slm_atomic(slot).load();
}

inline uint32_t fitq2_smem_atomic_add_u32(uint32_t* p, uint32_t v) {
    return slm_atomic(p).fetch_add(v);
}

inline uint32_t fitq2_smem_atomic_cas_u32(uint32_t* p, uint32_t cmp, uint32_t val) {
    uint32_t expected = cmp;
    slm_atomic(p).compare_exchange_strong(expected, val);
    return expected;
}

inline int fitq2_smem_atomic_exch_s32(int* p, int val) {
    return slm_atomic(p).exchange(val);
}

inline void fitq2_smem_red_min_u32(uint32_t* p, uint32_t v) {
    slm_atomic(p).fetch_min(v);
}

inline void fitq2_smem_red_max_u32(uint32_t* p, uint32_t v) {
    slm_atomic(p).fetch_max(v);
}

inline int fitq2_glb_atomic_add_s32(int* p, int v) {
    return glb_atomic(p).fetch_add(v);
}

inline int fitq2_glb_atomic_or_s32(int* p, int v) {
    return glb_atomic(p).fetch_or(v);
}

inline uint32_t fitq2_glb_atomic_min_u32(uint32_t* p, uint32_t v) {
    return glb_atomic(p).fetch_min(v);
}

inline unsigned long long fitq2_glb_atomic_min_u64(unsigned long long* p, unsigned long long v) {
    return static_cast<unsigned long long>(
        glb_atomic(reinterpret_cast<uint64_t*>(p)).fetch_min(static_cast<uint64_t>(v)));
}

// ============================================================================
// Wave32 Sub-Group Primitives (for [[sycl::reqd_sub_group_size(32)]] kernels)
// ============================================================================

inline uint32_t fitq2_lanemask_lt(sycl::sub_group sg) {
    return (1u << static_cast<uint32_t>(sg.get_local_linear_id())) - 1u;
}

inline bool fitq2_elect_one(sycl::sub_group sg) {
    return sg.get_local_linear_id() == 0u;
}

template <typename T>
inline T sg_shfl(sycl::sub_group sg, T val, int src_lane) {
    return sycl::select_from_group(sg, val, static_cast<uint32_t>(src_lane));
}

template <typename T>
inline T sg_shfl_xor(sycl::sub_group sg, T val, int xor_mask) {
    return sycl::permute_group_by_xor(sg, val, static_cast<uint32_t>(xor_mask));
}

template <typename T>
inline T sg_shfl_up(sycl::sub_group sg, T val, int delta) {
    const T r = sycl::shift_group_right(sg, val, static_cast<uint32_t>(delta));
    return (sg.get_local_linear_id() >= static_cast<uint32_t>(delta)) ? r : val;
}

inline uint32_t sg_ballot(sycl::sub_group sg, bool pred) {
    auto bv = sycl::ext::oneapi::group_ballot(sg, pred);
    uint32_t m = 0u;
    bv.extract_bits(m);
    return m;
}

inline bool sg_any(sycl::sub_group sg, bool pred) {
    return sycl::any_of_group(sg, pred);
}

inline int sg_reduce_add(sycl::sub_group sg, int val) {
    return sycl::reduce_over_group(sg, val, sycl::plus<int>());
}

inline uint32_t sg_reduce_min(sycl::sub_group sg, uint32_t val) {
    return sycl::reduce_over_group(sg, val, sycl::minimum<uint32_t>());
}

inline uint32_t sg_reduce_max(sycl::sub_group sg, uint32_t val) {
    return sycl::reduce_over_group(sg, val, sycl::maximum<uint32_t>());
}

template <typename T>
inline uint32_t sg_match_any(sycl::sub_group sg, T val) {
    const uint32_t lane = sg.get_local_linear_id();
    uint32_t active = 0xFFFFFFFFu;
    uint32_t my_mask = 0u;
    while (active != 0u) {
        const uint32_t leader = static_cast<uint32_t>(sycl::ctz(active));
        const T lval = sycl::select_from_group(sg, val, leader);
        const bool same = (val == lval);
        const uint32_t grp = sg_ballot(sg, same) & active;
        if (same) my_mask = grp;
        active &= ~grp;
    }
    return my_mask;
}

template <typename T>
inline void fitq2_warp_bitonic_step(sycl::sub_group sg, T& val, int lane, int j2, bool ascending) {
    const T other = sg_shfl_xor(sg, val, j2);
    const bool take_min = (((lane & j2) == 0) == ascending);
    val = take_min ? sycl::min(val, other) : sycl::max(val, other);
}

template <typename T>
inline void fitq2_warp_bitonic_sort32(sycl::sub_group sg, T& val, int lane, bool final_asc = true) {
    #pragma unroll
    for (int k2 = 2; k2 <= 32; k2 <<= 1) {
        const bool asc = (k2 == 32) ? final_asc : ((lane & k2) == 0);
        #pragma unroll
        for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
            fitq2_warp_bitonic_step(sg, val, lane, j2, asc);
        }
    }
}

template <typename T>
inline void fitq2_warp_bitonic_merge64(sycl::sub_group sg, T& ka, T& kb, int lane, bool asc) {
    const T lo = sycl::min(ka, kb);
    const T hi = sycl::max(ka, kb);
    ka = asc ? lo : hi;
    kb = asc ? hi : lo;
    #pragma unroll
    for (int j2 = 16; j2 > 0; j2 >>= 1) {
        fitq2_warp_bitonic_step(sg, ka, lane, j2, asc);
        fitq2_warp_bitonic_step(sg, kb, lane, j2, asc);
    }
}

template <typename T>
inline void fitq2_warp_bitonic_sort64(sycl::sub_group sg, T& ka, T& kb, int lane, bool asc = true) {
    #pragma unroll
    for (int k2 = 2; k2 <= 16; k2 <<= 1) {
        const bool a_dir = ((lane & k2) == 0);
        #pragma unroll
        for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
            fitq2_warp_bitonic_step(sg, ka, lane, j2, a_dir);
            fitq2_warp_bitonic_step(sg, kb, lane, j2, a_dir);
        }
    }
    #pragma unroll
    for (int j2 = 16; j2 > 0; j2 >>= 1) {
        fitq2_warp_bitonic_step(sg, ka, lane, j2, true);
        fitq2_warp_bitonic_step(sg, kb, lane, j2, false);
    }
    fitq2_warp_bitonic_merge64(sg, ka, kb, lane, asc);
}

template <int N_BINS = 256>
inline void fitq2_scan_hist_w0(
    sycl::sub_group sg,
    const int* h, int need, int lane, int& out_eb, int& out_prev, int& out_meb
) {
    int acc = 0, ebl = N_BINS - 1, prev = 0, meb = 0;
    for (int b0 = 0; b0 < N_BINS; b0 += 32) {
        const int hv = h[b0 + lane];
        int inc = hv;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int y = sg_shfl_up(sg, inc, off);
            if (lane >= off) inc += y;
        }
        const uint32_t hb = sg_ballot(sg, acc + inc >= need);
        if (hb) {
            const int lhit = fitq2_ffs(hb) - 1;
            ebl = b0 + lhit;
            prev = acc + sg_shfl(sg, inc - hv, lhit);
            meb = sg_shfl(sg, hv, lhit);
            break;
        }
        acc += sg_shfl(sg, inc, 31);
    }
    out_eb = ebl;
    out_prev = prev;
    out_meb = meb;
}

// ============================================================================
// Exact Reference / Fallback Tail-Biting Viterbi Pass (0-bit Canonical)
// ============================================================================

template <int NT = FITQ2_NT_FB>
inline void fitq2_bitonic_sort_u64(sycl::nd_item<1> item, uint64_t* keys, int m) {
    const int tid = static_cast<int>(item.get_local_id(0));
    int P2 = 1;
    while (P2 < m) P2 <<= 1;
    for (int i = m + tid; i < P2; i += NT) keys[i] = ~0ull;
    sycl::group_barrier(item.get_group());
    for (int k2 = 2; k2 <= P2; k2 <<= 1) {
        for (int j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
            for (int i = tid; i < P2; i += NT) {
                const int ix = i ^ j2;
                if (ix > i) {
                    const uint64_t a = keys[i], b = keys[ix];
                    if ((a > b) == ((i & k2) == 0)) {
                        keys[i] = b;
                        keys[ix] = a;
                    }
                }
            }
            sycl::group_barrier(item.get_group());
        }
    }
}

template <bool UseFP64>
inline float fitq2_exact_unroll_and_mse(
    const float* xb,
    const uint32_t* st_rev,
    int nsteps, int roll_steps,
    const Fitq2Cfg& cfg,
    int64_t* packed_out,
    uint32_t* states_out,
    uint32_t* fine_out
) {
    const int n_vals = nsteps * cfg.V;
    const int nF = 1 << cfg.f_bits;
    const int nq = cfg.V >> 2;
    double se_d = 0.0;
    Fitq2DF se_df{0.0f, 0.0f};
    for (int t = 0; t < nsteps; ++t) {
        const int tx = (t + roll_steps) % nsteps;
        const int ph = tx & 3;
        uint32_t fpack = 0u;
        for (int q = 0; q < nq; ++q) {
            const uint32_t cw = fitq2_coarse_eval_q(st_rev[t], ph, cfg.mode, q);
            for (int e = 0; e < 4; ++e) {
                const int v = 4 * q + e;
                const int cv = static_cast<int>((cw >> (8 * e)) & 0xFFu);
                const float xv = xb[cfg.V * tx + v];
                float best_e = FITQ2_INF;
                int best_f = 0;
                for (int f = 0; f < nF; ++f) {
                    const float qv = static_cast<float>(cfg.sc * cv + cfg.delta * f);
                    const float d = xv - (qv - cfg.centre) * cfg.unit;
                    const float err2 = d * d;
                    if (err2 < best_e) { best_e = err2; best_f = f; }
                }
                if (cfg.f_bits > 0 && v < 4) fpack |= (static_cast<uint32_t>(best_f) << (4 * v));
                if constexpr (UseFP64) se_d += static_cast<double>(best_e);
                else se_df.add(best_e);
            }
        }
        if (packed_out != nullptr) {
            packed_out[tx] = static_cast<int64_t>(
                static_cast<uint64_t>(st_rev[t]) | (static_cast<uint64_t>(fpack) << 32));
        }
        if (states_out != nullptr) states_out[tx] = st_rev[t];
        if (fine_out != nullptr) fine_out[tx] = fpack;
    }
    if constexpr (UseFP64) return static_cast<float>(se_d / static_cast<double>(n_vals));
    else return se_df.to_float_div(n_vals);
}

constexpr inline size_t fitq2_exact_smem_bytes(int tab_floats, bool cand_in_smem) {
    return (cand_in_smem
                ? (static_cast<size_t>(FITQ2_MAX_CAND) * sizeof(uint64_t) +
                   static_cast<size_t>(FITQ2_MAX_CAND) * sizeof(uint32_t) * 2)
                : static_cast<size_t>(0))
         + static_cast<size_t>(FITQ2_MAX_K) * sizeof(uint32_t) * 2
         + static_cast<size_t>(tab_floats) * sizeof(float)
         + static_cast<size_t>(256 + 2 * FITQ2_NT_FB + 16) * sizeof(uint32_t);
}

template <int TAB_FLOATS, int FIXED_V = 0, int FIXED_TAB_STRIDE = 0, int NT = FITQ2_NT_FB, bool UseFP64 = false>
inline int fitq2_exact_viterbi_pass(
    sycl::nd_item<1> item,
    const float* xb,
    uint32_t start_g, bool has_end, uint32_t end_g,
    int nsteps, int K, int roll_steps,
    const Fitq2Cfg& cfg,
    uint32_t* g_cost,
    uint32_t* g_tag,
    uint32_t* gl,
    uint16_t* gp,
    uint64_t* smem64,
    uint64_t* ext_cand64,
    bool check_finite,
    bool unroll_output,
    bool unroll_only_if_ok,
    int64_t* packed_out,
    uint32_t* states_out,
    uint32_t* fine_out,
    float* mse_out,
    uint32_t* overlap_out
) {
    const int tid = static_cast<int>(item.get_local_id(0));
    const int V = (FIXED_V > 0) ? FIXED_V : cfg.V;
    const int tab_stride = (FIXED_TAB_STRIDE > 0) ? FIXED_TAB_STRIDE : ((V == 16) ? 16 : 256);
    const int n_vals = nsteps * V;

    uint64_t* keys;
    uint32_t* cand_u;
    uint32_t* cand_tag;
    uint32_t* bG;
    if (ext_cand64 != nullptr) {
        keys     = ext_cand64;
        cand_u   = reinterpret_cast<uint32_t*>(keys + FITQ2_MAX_CAND);
        cand_tag = cand_u + FITQ2_MAX_CAND;
        bG       = reinterpret_cast<uint32_t*>(smem64);
    } else {
        keys     = smem64;
        cand_u   = reinterpret_cast<uint32_t*>(keys + FITQ2_MAX_CAND);
        cand_tag = cand_u + FITQ2_MAX_CAND;
        bG       = cand_tag + FITQ2_MAX_CAND;
    }
    float*    bM      = reinterpret_cast<float*>(bG + FITQ2_MAX_K);
    float*    tab_err = bM + FITQ2_MAX_K;
    uint32_t* hist    = reinterpret_cast<uint32_t*>(tab_err + TAB_FLOATS);
    uint32_t* s_red   = hist + 256;
    uint32_t* s_red2  = s_red + NT;
    uint32_t* s_meta  = s_red2 + NT;

    if (check_finite) {
        if (tid == 0) s_meta[10] = 0u;
        sycl::group_barrier(item.get_group());
        for (int i = tid; i < n_vals; i += NT) {
            if (!sycl::isfinite(xb[i])) fitq2_smem_red_or_u32(&s_meta[10], 1u);
        }
        sycl::group_barrier(item.get_group());
        if (s_meta[10] != 0u) {
            if (tid == 0 && mse_out != nullptr) *mse_out = FITQ2_INF;
            sycl::group_barrier(item.get_group());
            return FITQ2_STATUS_NONFINITE;
        }
    }

    const int LG = cfg.L - cfg.kS_c;
    const uint32_t maskL = (cfg.L == 32) ? 0xFFFFFFFFu : ((1u << cfg.L) - 1u);
    const uint32_t maskG = (LG == 32) ? 0xFFFFFFFFu : ((1u << LG) - 1u);
    const uint32_t g0 = start_g & maskG;
    const uint32_t ge = has_end ? (end_g & maskG) : 0u;
    const int nF = 1 << cfg.f_bits;

    if (tid == 0) {
        bG[0] = g0;
        bM[0] = 0.0f;
        s_meta[0] = 1;
    }
    sycl::group_barrier(item.get_group());

    for (int t = 0; t < nsteps; ++t) {
        const int tx = (t + roll_steps) % nsteps;
        const int ph = tx & 3;

        if (tid <= cfg.max_c) {
            const int base_q = cfg.sc * tid;
            for (int v = 0; v < V; ++v) {
                const float xv = xb[V * tx + v];
                float best_e = FITQ2_INF;
                for (int f = 0; f < nF; ++f) {
                    const float qv = static_cast<float>(base_q + cfg.delta * f);
                    const float d = xv - (qv - cfg.centre) * cfg.unit;
                    const float e = d * d;
                    if (e < best_e) best_e = e;
                }
                tab_err[v * tab_stride + tid] = best_e;
            }
        }
        sycl::group_barrier(item.get_group());

        const int Kcur = static_cast<int>(s_meta[0]);
        int c_bits = 0;
        uint32_t forced_low = 0u;
        if (has_end) {
            const int rem = (nsteps - 1) - t;
            const int rem_bits = rem * cfg.kS_c;
            if (rem_bits < LG) {
                c_bits = LG - rem_bits;
                if (c_bits > cfg.kS_c) c_bits = cfg.kS_c;
                forced_low = (ge >> rem_bits) & ((1u << c_bits) - 1u);
            }
        }
        const int ns_bits = cfg.kS_c - c_bits;
        const int ns = 1 << ns_bits;
        const int N_trans = Kcur * ns;

        uint32_t local_min = 0xFFFFFFFFu;
        uint32_t local_max = 0u;
        for (int i = tid; i < N_trans; i += NT) {
            const int slot = i >> ns_bits;
            const uint32_t si = static_cast<uint32_t>(i & (ns - 1));
            const uint32_t sym = (si << c_bits) | forced_low;
            const uint32_t s = ((bG[slot] << cfg.kS_c) | sym) & maskL;
            const uint32_t cw0 = fitq2_coarse_eval_q(s, ph, cfg.mode, 0);
            float step_e = tab_err[0 * tab_stride + (cw0 & 0xFFu)];
            step_e = fitq2_fadd_rn(step_e, tab_err[1 * tab_stride + ((cw0 >> 8) & 0xFFu)]);
            step_e = fitq2_fadd_rn(step_e, tab_err[2 * tab_stride + ((cw0 >> 16) & 0xFFu)]);
            step_e = fitq2_fadd_rn(step_e, tab_err[3 * tab_stride + ((cw0 >> 24) & 0xFFu)]);
            if (V >= 8) {
                const uint32_t cw1 = fitq2_coarse_eval_q(s, ph, cfg.mode, 1);
                step_e = fitq2_fadd_rn(step_e, tab_err[4 * tab_stride + (cw1 & 0xFFu)]);
                step_e = fitq2_fadd_rn(step_e, tab_err[5 * tab_stride + ((cw1 >> 8) & 0xFFu)]);
                step_e = fitq2_fadd_rn(step_e, tab_err[6 * tab_stride + ((cw1 >> 16) & 0xFFu)]);
                step_e = fitq2_fadd_rn(step_e, tab_err[7 * tab_stride + ((cw1 >> 24) & 0xFFu)]);
            }
            if (V == 16) {
                const uint32_t cw2 = fitq2_coarse_eval_q(s, ph, cfg.mode, 2);
                const uint32_t cw3 = fitq2_coarse_eval_q(s, ph, cfg.mode, 3);
                step_e = fitq2_fadd_rn(step_e, tab_err[8  * tab_stride + (cw2 & 0xFFu)]);
                step_e = fitq2_fadd_rn(step_e, tab_err[9  * tab_stride + ((cw2 >> 8) & 0xFFu)]);
                step_e = fitq2_fadd_rn(step_e, tab_err[10 * tab_stride + ((cw2 >> 16) & 0xFFu)]);
                step_e = fitq2_fadd_rn(step_e, tab_err[11 * tab_stride + ((cw2 >> 24) & 0xFFu)]);
                step_e = fitq2_fadd_rn(step_e, tab_err[12 * tab_stride + (cw3 & 0xFFu)]);
                step_e = fitq2_fadd_rn(step_e, tab_err[13 * tab_stride + ((cw3 >> 8) & 0xFFu)]);
                step_e = fitq2_fadd_rn(step_e, tab_err[14 * tab_stride + ((cw3 >> 16) & 0xFFu)]);
                step_e = fitq2_fadd_rn(step_e, tab_err[15 * tab_stride + ((cw3 >> 24) & 0xFFu)]);
            }
            const float cost = fitq2_fadd_rn(bM[slot], step_e);
            const uint32_t u = fitq2_float_as_uint(cost);
            g_cost[i] = u;
            g_tag[i] = (static_cast<uint32_t>(slot) << 12) | sym;
            if (u < local_min) local_min = u;
            if (u > local_max) local_max = u;
        }
        s_red[tid] = local_min;
        s_red2[tid] = local_max;
        sycl::group_barrier(item.get_group());
        for (int off = NT >> 1; off > 0; off >>= 1) {
            if (tid < off) {
                if (s_red[tid + off] < s_red[tid]) s_red[tid] = s_red[tid + off];
                if (s_red2[tid + off] > s_red2[tid]) s_red2[tid] = s_red2[tid + off];
            }
            sycl::group_barrier(item.get_group());
        }

        const int K_over = (N_trans < FITQ2_MAX_CAND) ? N_trans : FITQ2_MAX_CAND;
        if (N_trans <= K_over) {
            for (int i = tid; i < N_trans; i += NT) {
                cand_u[i] = g_cost[i];
                cand_tag[i] = g_tag[i];
            }
            if (tid == 0) s_meta[8] = static_cast<uint32_t>(N_trans);
            sycl::group_barrier(item.get_group());
        } else {
            if (tid == 0) {
                s_meta[3] = s_red[0];
                s_meta[4] = s_red2[0];
                s_meta[5] = static_cast<uint32_t>(K_over);
            }
            sycl::group_barrier(item.get_group());

            for (int pass = 0; pass < 4; ++pass) {
                const uint32_t lo = s_meta[3];
                const uint32_t hi = s_meta[4];
                if (lo >= hi) break;
                const uint32_t diff = hi - lo;
                const int hb = 31 - fitq2_clz(diff);
                const int sh = (hb > 7) ? (hb - 7) : 0;
                hist[tid] = 0;
                sycl::group_barrier(item.get_group());
                for (int i = tid; i < N_trans; i += NT) {
                    const uint32_t u = g_cost[i];
                    if (u >= lo && u <= hi) {
                        fitq2_smem_atomic_add_u32(&hist[(u - lo) >> sh], 1u);
                    }
                }
                sycl::group_barrier(item.get_group());
                if (tid == 0) {
                    uint32_t cum = 0;
                    const uint32_t need = s_meta[5];
                    int bstar = 255;
                    for (int bb = 0; bb < 256; ++bb) {
                        if (cum + hist[bb] >= need) { bstar = bb; break; }
                        cum += hist[bb];
                    }
                    const uint32_t new_lo = lo + (static_cast<uint32_t>(bstar) << sh);
                    const uint32_t span_m = (sh == 0) ? 0u : ((1u << sh) - 1u);
                    const uint64_t nh64 = static_cast<uint64_t>(new_lo) + static_cast<uint64_t>(span_m);
                    const uint32_t new_hi = (nh64 > static_cast<uint64_t>(hi)) ? hi : static_cast<uint32_t>(nh64);
                    s_meta[3] = new_lo;
                    s_meta[4] = new_hi;
                    s_meta[5] = need - cum;
                }
                sycl::group_barrier(item.get_group());
            }

            const uint32_t u_th = s_meta[3];
            if (tid == 0) { s_meta[6] = 0; s_meta[7] = 0; }
            sycl::group_barrier(item.get_group());

            for (int i = tid; i < N_trans; i += NT) {
                const uint32_t u = g_cost[i];
                if (u < u_th) {
                    const uint32_t pos = fitq2_smem_atomic_add_u32(&s_meta[6], 1u);
                    if (pos < static_cast<uint32_t>(K_over)) {
                        cand_u[pos] = u;
                        cand_tag[pos] = g_tag[i];
                    }
                }
            }
            sycl::group_barrier(item.get_group());
            const uint32_t n_lt = s_meta[6];
            if (n_lt < static_cast<uint32_t>(K_over)) {
                const uint32_t rem_tie = static_cast<uint32_t>(K_over) - n_lt;
                uint32_t s_lmin = 0xFFFFFFFFu;
                uint32_t s_lmax = 0u;
                for (int i = tid; i < N_trans; i += NT) {
                    if (g_cost[i] == u_th) {
                        const uint32_t tag = g_tag[i];
                        const uint32_t sv = ((bG[tag >> 12] << cfg.kS_c) | (tag & 0xFFFu)) & maskL;
                        if (sv < s_lmin) s_lmin = sv;
                        if (sv > s_lmax) s_lmax = sv;
                    }
                }
                s_red[tid] = s_lmin;
                s_red2[tid] = s_lmax;
                sycl::group_barrier(item.get_group());
                for (int off = NT >> 1; off > 0; off >>= 1) {
                    if (tid < off) {
                        if (s_red[tid + off] < s_red[tid]) s_red[tid] = s_red[tid + off];
                        if (s_red2[tid + off] > s_red2[tid]) s_red2[tid] = s_red2[tid + off];
                    }
                    sycl::group_barrier(item.get_group());
                }
                if (tid == 0) {
                    s_meta[11] = s_red[0];
                    s_meta[12] = s_red2[0];
                    s_meta[13] = rem_tie;
                }
                sycl::group_barrier(item.get_group());
                for (int pass = 0; pass < 4; ++pass) {
                    const uint32_t lo = s_meta[11];
                    const uint32_t hi = s_meta[12];
                    if (lo >= hi) break;
                    const uint32_t diff = hi - lo;
                    const int hb = 31 - fitq2_clz(diff);
                    const int sh = (hb > 7) ? (hb - 7) : 0;
                    hist[tid] = 0;
                    sycl::group_barrier(item.get_group());
                    for (int i = tid; i < N_trans; i += NT) {
                        if (g_cost[i] == u_th) {
                            const uint32_t tag = g_tag[i];
                            const uint32_t sv = ((bG[tag >> 12] << cfg.kS_c) | (tag & 0xFFFu)) & maskL;
                            if (sv >= lo && sv <= hi) {
                                fitq2_smem_atomic_add_u32(&hist[(sv - lo) >> sh], 1u);
                            }
                        }
                    }
                    sycl::group_barrier(item.get_group());
                    if (tid == 0) {
                        uint32_t cum = 0;
                        const uint32_t need = s_meta[13];
                        int bstar = 255;
                        for (int bb = 0; bb < 256; ++bb) {
                            if (cum + hist[bb] >= need) { bstar = bb; break; }
                            cum += hist[bb];
                        }
                        const uint32_t new_lo = lo + (static_cast<uint32_t>(bstar) << sh);
                        const uint32_t span_m = (sh == 0) ? 0u : ((1u << sh) - 1u);
                        const uint64_t nh64 = static_cast<uint64_t>(new_lo) + static_cast<uint64_t>(span_m);
                        const uint32_t new_hi = (nh64 > static_cast<uint64_t>(hi)) ? hi : static_cast<uint32_t>(nh64);
                        s_meta[11] = new_lo;
                        s_meta[12] = new_hi;
                        s_meta[13] = need - cum;
                    }
                    sycl::group_barrier(item.get_group());
                }
                const uint32_t s_th = s_meta[11];
                for (int i = tid; i < N_trans; i += NT) {
                    if (g_cost[i] == u_th) {
                        const uint32_t tag = g_tag[i];
                        const uint32_t sv = ((bG[tag >> 12] << cfg.kS_c) | (tag & 0xFFFu)) & maskL;
                        if (sv < s_th) {
                            const uint32_t pos = fitq2_smem_atomic_add_u32(&s_meta[7], 1u);
                            if (pos < rem_tie) {
                                cand_u[n_lt + pos] = u_th;
                                cand_tag[n_lt + pos] = tag;
                            }
                        }
                    }
                }
                sycl::group_barrier(item.get_group());
                for (int i = tid; i < N_trans; i += NT) {
                    if (g_cost[i] == u_th) {
                        const uint32_t tag = g_tag[i];
                        const uint32_t sv = ((bG[tag >> 12] << cfg.kS_c) | (tag & 0xFFFu)) & maskL;
                        if (sv == s_th) {
                            const uint32_t pos = fitq2_smem_atomic_add_u32(&s_meta[7], 1u);
                            if (pos < rem_tie) {
                                cand_u[n_lt + pos] = u_th;
                                cand_tag[n_lt + pos] = tag;
                            }
                        }
                    }
                }
            }
            sycl::group_barrier(item.get_group());
            if (tid == 0) {
                uint32_t tot = n_lt + s_meta[7];
                if (tot > static_cast<uint32_t>(K_over)) tot = static_cast<uint32_t>(K_over);
                s_meta[8] = tot;
            }
            sycl::group_barrier(item.get_group());
        }

        const int m = static_cast<int>(s_meta[8]);
        for (int i = tid; i < m; i += NT) {
            const uint32_t tag = cand_tag[i];
            const int slot = static_cast<int>(tag >> 12);
            const uint32_t sym = tag & 0xFFFu;
            const uint32_t g = (((bG[slot] << cfg.kS_c) | sym) & maskL) & maskG;
            keys[i] = (static_cast<uint64_t>(g) << 13) | static_cast<uint64_t>(i);
        }
        sycl::group_barrier(item.get_group());
        fitq2_bitonic_sort_u64<NT>(item, keys, m);

        for (int i = tid; i < m; i += NT) {
            g_cost[i] = 0xFFFFFFFFu;
            g_tag[i] = 0u;
        }
        sycl::group_barrier(item.get_group());

        for (int i = tid; i < m; i += NT) {
            const uint32_t gi = static_cast<uint32_t>(keys[i] >> 13);
            const bool is_head = (i == 0) || (static_cast<uint32_t>(keys[i - 1] >> 13) != gi);
            if (is_head) {
                int best_pos = i;
                const uint32_t idx0 = static_cast<uint32_t>(keys[i] & 0x1FFFu);
                uint32_t best_u = cand_u[idx0];
                const uint32_t tag0 = cand_tag[idx0];
                uint32_t best_s = ((bG[tag0 >> 12] << cfg.kS_c) | (tag0 & 0xFFFu)) & maskL;
                int j = i + 1;
                while (j < m && static_cast<uint32_t>(keys[j] >> 13) == gi) {
                    const uint32_t idxj = static_cast<uint32_t>(keys[j] & 0x1FFFu);
                    const uint32_t uj = cand_u[idxj];
                    if (uj <= best_u) {
                        const uint32_t tagj = cand_tag[idxj];
                        const uint32_t sj = ((bG[tagj >> 12] << cfg.kS_c) | (tagj & 0xFFFu)) & maskL;
                        if (uj < best_u || sj < best_s) {
                            best_u = uj;
                            best_s = sj;
                            best_pos = j;
                        }
                    }
                    ++j;
                }
                const uint32_t best_idx = static_cast<uint32_t>(keys[best_pos] & 0x1FFFu);
                g_cost[i] = best_u;
                g_tag[i] = best_idx;
            }
        }
        sycl::group_barrier(item.get_group());

        for (int i = tid; i < m; i += NT) {
            const uint32_t u_i = g_cost[i];
            if (u_i == 0xFFFFFFFFu) {
                keys[i] = ~0ull;
            } else {
                keys[i] = (static_cast<uint64_t>(u_i) << 26) | (static_cast<uint64_t>(i) << 13) | static_cast<uint64_t>(g_tag[i]);
            }
        }
        sycl::group_barrier(item.get_group());
        fitq2_bitonic_sort_u64<NT>(item, keys, m);

        const int Knext = (m < K) ? m : K;
        for (int k = tid; k < Knext; k += NT) {
            const uint64_t kv = keys[k];
            const uint32_t u = static_cast<uint32_t>(kv >> 26);
            const uint32_t idx = static_cast<uint32_t>(kv & 0x1FFFu);
            if (kv == ~0ull || u == 0xFFFFFFFFu) {
                g_cost[k] = 0xFFFFFFFFu;
                g_tag[k] = 0u;
            } else {
                const uint32_t tag = cand_tag[idx];
                const int slot = static_cast<int>(tag >> 12);
                const uint32_t sym = tag & 0xFFFu;
                const uint32_t s = ((bG[slot] << cfg.kS_c) | sym) & maskL;
                g_cost[k] = u;
                g_tag[k] = s;
                gl[t * K + k] = s;
                gp[t * K + k] = static_cast<uint16_t>(slot);
            }
        }
        sycl::group_barrier(item.get_group());

        if (tid == 0) s_meta[9] = 0;
        sycl::group_barrier(item.get_group());
        for (int k = tid; k < Knext; k += NT) {
            const uint32_t u = g_cost[k];
            if (u != 0xFFFFFFFFu) {
                bG[k] = g_tag[k] & maskG;
                bM[k] = fitq2_uint_as_float(u);
                fitq2_smem_red_max_u32(&s_meta[9], static_cast<uint32_t>(k + 1));
            }
        }
        sycl::group_barrier(item.get_group());
        if (tid == 0) s_meta[0] = s_meta[9];
        sycl::group_barrier(item.get_group());
    }

    if (tid == 0) {
        int stat = 0;
        if (s_meta[0] == 0) {
            stat = -1;
            if (mse_out != nullptr) *mse_out = FITQ2_INF;
        } else {
            int cur = 0;
            uint32_t st_rev[FITQ2_MAX_NSTEPS];
            for (int t = nsteps - 1; t >= 0; --t) {
                st_rev[t] = gl[t * K + cur];
                cur = static_cast<int>(gp[t * K + cur]);
            }
            if (has_end && ((st_rev[nsteps - 1] & maskG) != ge)) {
                stat = -2;
            }
            if (overlap_out != nullptr) {
                const int mid_step = (nsteps / 2) - 1;
                *overlap_out = st_rev[mid_step] & maskG;
            }
            if (!unroll_output) {
                if (states_out != nullptr) {
                    for (int t = 0; t < nsteps; ++t) states_out[t] = st_rev[t];
                }
            } else if (!unroll_only_if_ok || stat == 0) {
                const float mse = fitq2_exact_unroll_and_mse<UseFP64>(
                    xb, st_rev, nsteps, roll_steps, cfg, packed_out, states_out, fine_out
                );
                if (mse_out != nullptr) *mse_out = mse;
            }
        }
        s_meta[14] = static_cast<uint32_t>(stat);
    }
    sycl::group_barrier(item.get_group());
    return static_cast<int>(s_meta[14]);
}

// ============================================================================
// Shared Multi-Start Merge, Decode & Fused LDLQ IO SYCL Kernels
// ============================================================================

inline void fitq2_select_best_start(
    const float* cand_mse,
    const int* cand_stat,
    int base, int n_starts,
    int& b_stat, int& b_win
) {
    b_stat = cand_stat[base];
    float b_mse = (b_stat == 0) ? cand_mse[base] : FITQ2_INF;
    b_win = (b_stat == 0) ? 0 : -1;
    if (b_stat != FITQ2_STATUS_NONFINITE) {
        for (int s = 1; s < n_starts; ++s) {
            const int st = cand_stat[base + s];
            if (st == FITQ2_STATUS_NONFINITE) {
                b_stat = FITQ2_STATUS_NONFINITE;
                b_win = -1;
                break;
            }
            if (st == 0) {
                const float mse = cand_mse[base + s];
                if (b_stat != 0 || mse < b_mse) {
                    b_mse = mse;
                    b_stat = 0;
                    b_win = s;
                }
            }
        }
    }
}

struct Fitq2MergeStartsPackedKernel {
    const int64_t* cand_st;
    const float* cand_mse;
    const int* cand_stat;
    int B;
    int nsteps;
    int n_starts;
    int64_t* best_states;
    int* best_stat;

    void operator()(sycl::nd_item<1> item) const {
        const int b = static_cast<int>(item.get_global_id(0));
        if (b >= B) return;
        const int base = b * n_starts;
        int b_stat = 0;
        int b_win = -1;
        fitq2_select_best_start(cand_mse, cand_stat, base, n_starts, b_stat, b_win);
        best_stat[b] = b_stat;
        int64_t* const dst = best_states + static_cast<size_t>(b) * static_cast<size_t>(nsteps);
        if (b_win >= 0 && b_stat == 0) {
            const int64_t* const src = cand_st + static_cast<size_t>(base + b_win) * static_cast<size_t>(nsteps);
            for (int t = 0; t < nsteps; ++t) dst[t] = src[t];
        } else {
            for (int t = 0; t < nsteps; ++t) dst[t] = 0;
        }
    }
};

struct Fitq2LdlqScaleInKernel {
    const float* X_raw;
    const float* s_row;
    float* x_scaled;
    int64_t total_elems;
    int64_t x_row_stride;

    void operator()(sycl::nd_item<1> item) const {
        const int64_t idx = static_cast<int64_t>(item.get_global_id(0));
        if (idx >= total_elems) return;
        const int64_t r = idx >> 4;
        const int64_t c = idx & 15;
        x_scaled[idx] = X_raw[r * x_row_stride + c] / s_row[r];
    }
};

struct Fitq2StatusAccKernel {
    const int* stat;
    int B;
    int* status_acc;

    void operator()(sycl::nd_item<1> item) const {
        const int b = static_cast<int>(item.get_global_id(0));
        if (b >= B) return;
        const int st = stat[b];
        if (st != 0) {
            const int bit = (st == FITQ2_STATUS_NONFINITE) ? 1 : 2;
            fitq2_glb_atomic_or_s32(status_acc, bit);
        }
    }
};

struct Fitq2CommonDecodeKernel {
    const int64_t* states;
    int64_t total;
    int64_t nsteps;
    int par0;
    Fitq2Cfg cfg;
    uint8_t* q_out;

    void operator()(sycl::nd_item<1> item) const {
        const int64_t idx = static_cast<int64_t>(item.get_global_id(0));
        if (idx >= total) return;
        const int t = static_cast<int>(idx % nsteps);
        const int ph = (t + par0) & 3;
        const uint64_t packed = static_cast<uint64_t>(states[idx]);
        const uint32_t s = static_cast<uint32_t>(packed & 0xFFFFFFFFull);
        const uint32_t fp = static_cast<uint32_t>((packed >> 32) & 0xFFFFull);
        const int nq = cfg.V >> 2;
        uint8_t* dst = q_out + static_cast<size_t>(idx) * static_cast<size_t>(cfg.V);
        for (int qq = 0; qq < nq; ++qq) {
            const uint32_t cw = fitq2_coarse_eval_q(s, ph, cfg.mode, qq);
            for (int e = 0; e < 4; ++e) {
                const int v = 4 * qq + e;
                const int cv = static_cast<int>((cw >> (8 * e)) & 0xFFu);
                const int fv = (cfg.f_bits > 0 && v < 4) ? static_cast<int>((fp >> (4 * v)) & 0xFu) : 0;
                dst[v] = static_cast<uint8_t>(cfg.sc * cv + cfg.delta * fv);
            }
        }
    }
};

inline void fitq2_submit_merge_starts_packed(
    sycl::queue& q,
    const int64_t* cand_st,
    const float* cand_mse,
    const int* cand_stat,
    int B, int nsteps, int n_starts,
    int64_t* best_states,
    int* best_stat
) {
    const size_t n_blocks = static_cast<size_t>((B + 255) / 256);
    q.submit([&](sycl::handler& h) {
        Fitq2MergeStartsPackedKernel k{cand_st, cand_mse, cand_stat, B, nsteps, n_starts, best_states, best_stat};
        h.parallel_for<Fitq2MergeStartsPackedKernel>(
            sycl::nd_range<1>(sycl::range<1>(n_blocks * 256), sycl::range<1>(256)), k);
    });
}

inline void fitq2_submit_ldlq_scale_in(
    sycl::queue& q,
    const float* X_raw,
    const float* s_row,
    float* x_scaled,
    int64_t total_elems,
    int64_t x_row_stride
) {
    const size_t n_blocks = static_cast<size_t>((total_elems + 255) / 256);
    q.submit([&](sycl::handler& h) {
        Fitq2LdlqScaleInKernel k{X_raw, s_row, x_scaled, total_elems, x_row_stride};
        h.parallel_for<Fitq2LdlqScaleInKernel>(
            sycl::nd_range<1>(sycl::range<1>(n_blocks * 256), sycl::range<1>(256)), k);
    });
}

inline void fitq2_submit_status_acc(
    sycl::queue& q,
    const int* stat,
    int B,
    int* status_acc
) {
    const size_t n_blocks = static_cast<size_t>((B + 255) / 256);
    q.submit([&](sycl::handler& h) {
        Fitq2StatusAccKernel k{stat, B, status_acc};
        h.parallel_for<Fitq2StatusAccKernel>(
            sycl::nd_range<1>(sycl::range<1>(n_blocks * 256), sycl::range<1>(256)), k);
    });
}

inline void fitq2_submit_decode(
    sycl::queue& q,
    const int64_t* states,
    int64_t total, int64_t nsteps, int par0,
    Fitq2Cfg cfg,
    uint8_t* q_out
) {
    const size_t n_blocks = static_cast<size_t>((total + 255) / 256);
    q.submit([&](sycl::handler& h) {
        Fitq2CommonDecodeKernel k{states, total, nsteps, par0, cfg, q_out};
        h.parallel_for<Fitq2CommonDecodeKernel>(
            sycl::nd_range<1>(sycl::range<1>(n_blocks * 256), sycl::range<1>(256)), k);
    });
}

// ============================================================================
// Shared Host Validation & Device Query Helpers
// ============================================================================

inline void fitq2_ensure_1d(at::Tensor& t, int64_t n, const torch::TensorOptions& o) {
    if (!t.defined() || t.numel() < n) t = torch::empty({n}, o);
}

inline int fitq2_build_rolls(int64_t starts, int64_t nsteps, int rolls[4]) {
    rolls[0] = rolls[1] = rolls[2] = rolls[3] = 0;
    int n_starts = 0;
    for (int s = 0; s < static_cast<int>(starts); ++s) {
        int r = ((s * static_cast<int>(nsteps)) / static_cast<int>(starts)) & ~3;
        r %= static_cast<int>(nsteps);
        bool dup = false;
        for (int j = 0; j < n_starts; ++j) if (rolls[j] == r) dup = true;
        if (!dup) rolls[n_starts++] = r;
    }
    if (n_starts == 0) { rolls[0] = 0; n_starts = 1; }
    return n_starts;
}

inline Fitq2Cfg fitq2_make_cfg(
    int64_t mode, int64_t V, int64_t L, int64_t kS_c, int64_t f_bits,
    int64_t sc, int64_t delta, int64_t max_c, double centre, double unit
) {
    Fitq2Cfg cfg{};
    cfg.mode = static_cast<int>(mode);
    cfg.V = static_cast<int>(V);
    cfg.L = static_cast<int>(L);
    cfg.kS_c = static_cast<int>(kS_c);
    cfg.f_bits = static_cast<int>(f_bits);
    cfg.sc = static_cast<int>(sc);
    cfg.delta = static_cast<int>(delta);
    cfg.max_c = static_cast<int>(max_c);
    cfg.centre = static_cast<float>(centre);
    cfg.unit = static_cast<float>(unit);
    return cfg;
}

inline int fitq2_xpu_wg_budget(const sycl::device& d, size_t smem_bytes, int wg_threads) {
    // On Intel Xe/Xe2 GPUs, max_compute_units reports XVEs/EUs (e.g. 256 on Arc Pro B70 = 32 Xe-cores * 8 XVEs),
    // and each Xe-core (8 XVEs) shares local_mem_size (e.g. 128 KiB).
    const int cus = std::max(1, static_cast<int>(d.get_info<sycl::info::device::max_compute_units>()));
    const size_t slm_cap = static_cast<size_t>(d.get_info<sycl::info::device::local_mem_size>());
    const int xe_cores = std::max(1, (cus + 7) / 8);
    const int wgs_per_core_slm = (smem_bytes > 0) ? std::max(1, static_cast<int>(slm_cap / smem_bytes)) : 4;
    const int wgs_per_core_thr = (wg_threads <= 256) ? 4 : 2;
    const int wgs_per_core = std::min(wgs_per_core_slm, wgs_per_core_thr);
    return std::max(1, xe_cores * wgs_per_core);
}

inline at::Tensor fitq2_validate_encode_tiles_xpu(
    at::Tensor X,
    int64_t K, int64_t starts, int64_t mode, int64_t V,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t max_c,
    int64_t expected_V, int64_t max_c_limit, bool check_work_limit,
    const char* tag
) {
    TORCH_CHECK(X.is_xpu(), tag, ": X must be an XPU tensor");
    TORCH_CHECK(X.dtype() == torch::kFloat32, tag, ": X must be float32");
    TORCH_CHECK(X.dim() == 3, tag, ": X must be [B, nsteps, V]");
    X = X.contiguous();
    const int64_t B = X.size(0);
    const int64_t nsteps = X.size(1);
    if (expected_V > 0) {
        TORCH_CHECK(V == expected_V && X.size(2) == expected_V, tag, ": requires V == ", expected_V);
    } else {
        TORCH_CHECK(X.size(2) == V, tag, ": X.size(2) != V");
        TORCH_CHECK(V == 4 || V == 8 || V == 16, tag, ": V must be 4, 8, or 16");
    }
    TORCH_CHECK(fitq2_is_valid_mode_v(mode, V), tag, ": invalid (mode, V) combination");
    TORCH_CHECK(nsteps >= 4 && nsteps <= FITQ2_MAX_NSTEPS && (nsteps % 4 == 0),
                tag, ": nsteps must be in 4..64 and a multiple of 4");
    TORCH_CHECK(K >= 1 && K <= FITQ2_MAX_K, tag, ": K must be in 1..2048");
    TORCH_CHECK(kS_c >= 1 && kS_c <= 12, tag, ": kS_c must be in 1..12");
    TORCH_CHECK(L >= kS_c && L <= 32, tag, ": L must be in kS_c..32");
    TORCH_CHECK(f_bits >= 0 && f_bits <= 4, tag, ": f_bits must be in 0..4");
    TORCH_CHECK(max_c >= 0 && max_c <= max_c_limit && !(V == 16 && max_c > 15),
                tag, ": max_c out of range for V");
    TORCH_CHECK(starts == 1 || starts == 2 || starts == 4, tag, ": starts must be 1, 2, or 4");
    if (check_work_limit) {
        TORCH_CHECK(B <= (static_cast<int64_t>(INT32_MAX) - 65536LL) / starts,
                    tag, ": B * starts exceeds int32 persistent work counter limit");
    }
    return X;
}

struct Fitq2LdlqValidated {
    at::Tensor X_use;
    at::Tensor sr;
    int64_t M;
    int64_t B;
    int64_t x_row_stride;
    float* out_dec_p;
    int64_t dec_row_stride;
    float* diff_out_p;
    int* status_acc_p;
};

inline Fitq2LdlqValidated fitq2_validate_ldlq_inputs_xpu(
    const at::Tensor& X_raw,
    const at::Tensor& s_row,
    int64_t K, int64_t starts, int64_t mode, int64_t V,
    int64_t L, int64_t kS_c, int64_t f_bits, int64_t max_c,
    int64_t expected_V, int64_t max_c_limit, bool require_l32_f0,
    const c10::optional<at::Tensor>& out_dec,
    const c10::optional<at::Tensor>& diff_out,
    const c10::optional<at::Tensor>& status_acc,
    const char* tag
) {
    TORCH_CHECK(X_raw.is_xpu() && X_raw.dtype() == torch::kFloat32 && X_raw.dim() == 2,
                tag, ": X_raw must be XPU float32 [M, 16]");
    TORCH_CHECK(X_raw.size(1) == 16 && (X_raw.size(0) % 16) == 0,
                tag, ": X_raw must be [M, 16] with M % 16 == 0");
    TORCH_CHECK(V == expected_V, tag, ": requires V == ", expected_V);
    if (require_l32_f0) {
        TORCH_CHECK(L == 32 && f_bits == 0, tag, ": requires L=32, f_bits=0");
    } else {
        TORCH_CHECK(L >= kS_c && L <= 32, tag, ": L must be in kS_c..32");
        TORCH_CHECK(f_bits >= 0 && f_bits <= 4, tag, ": f_bits must be in 0..4");
    }
    TORCH_CHECK(fitq2_is_valid_mode_v(mode, V), tag, ": invalid (mode, V) combination");
    TORCH_CHECK(K >= 1 && K <= FITQ2_MAX_K, tag, ": K must be in 1..2048");
    TORCH_CHECK(kS_c >= 1 && kS_c <= 12, tag, ": kS_c must be in 1..12");
    TORCH_CHECK(max_c >= 0 && max_c <= max_c_limit, tag, ": max_c out of range");
    TORCH_CHECK(starts == 1 || starts == 2 || starts == 4, tag, ": starts must be 1, 2, or 4");

    const int64_t M = X_raw.size(0);
    const int64_t B = M >> 4;
    TORCH_CHECK(B <= (static_cast<int64_t>(INT32_MAX) - 65536LL) / starts,
                tag, ": B * starts exceeds int32 persistent work counter limit");

    Fitq2LdlqValidated out{};
    out.M = M;
    out.B = B;
    out.X_use = (X_raw.stride(1) == 1) ? X_raw : X_raw.contiguous();
    out.x_row_stride = out.X_use.stride(0);

    out.sr = s_row.reshape({M});
    TORCH_CHECK(out.sr.is_xpu() && out.sr.device() == X_raw.device() && out.sr.dtype() == torch::kFloat32,
                tag, ": s_row must be XPU float32 [M] on same device");
    out.sr = out.sr.contiguous();

    out.out_dec_p = nullptr;
    out.dec_row_stride = 16;
    if (out_dec.has_value()) {
        TORCH_CHECK(out_dec->is_xpu() && out_dec->device() == X_raw.device() &&
                    out_dec->dtype() == torch::kFloat32 && out_dec->dim() == 2 &&
                    out_dec->size(0) == M && out_dec->size(1) == 16 && out_dec->stride(1) == 1,
                    tag, ": out_dec must be XPU float32 [M, 16] with stride(1)==1");
        out.out_dec_p = out_dec->data_ptr<float>();
        out.dec_row_stride = out_dec->stride(0);
    }
    out.diff_out_p = nullptr;
    if (diff_out.has_value()) {
        TORCH_CHECK(diff_out->is_xpu() && diff_out->device() == X_raw.device() &&
                    diff_out->dtype() == torch::kFloat32 && diff_out->is_contiguous() &&
                    diff_out->dim() == 2 && diff_out->size(0) == M && diff_out->size(1) == 16,
                    tag, ": diff_out must be contiguous XPU float32 [M, 16]");
        out.diff_out_p = diff_out->data_ptr<float>();
    }
    out.status_acc_p = nullptr;
    if (status_acc.has_value()) {
        TORCH_CHECK(status_acc->is_xpu() && status_acc->device() == X_raw.device() &&
                    status_acc->dtype() == torch::kInt32 && status_acc->numel() == 1 &&
                    status_acc->is_contiguous(),
                    tag, ": status_acc must be XPU int32[1]");
        out.status_acc_p = status_acc->data_ptr<int32_t>();
    }
    return out;
}

inline at::Tensor fitq2_validate_decode_args_xpu(
    at::Tensor states, int64_t mode, int64_t V, int64_t f_bits, const char* tag
) {
    TORCH_CHECK(states.is_xpu(), tag, ": states must be an XPU tensor");
    TORCH_CHECK(states.dtype() == torch::kInt64, tag, ": states must be int64");
    TORCH_CHECK(states.dim() >= 1, tag, ": states must have dim >= 1");
    TORCH_CHECK(V == 4 || V == 8 || V == 16, tag, ": V must be 4, 8, or 16");
    TORCH_CHECK(fitq2_is_valid_mode_v(mode, V), tag, ": invalid (mode, V) combination");
    TORCH_CHECK(f_bits >= 0 && f_bits <= 4, tag, ": f_bits must be in 0..4");
    return states.contiguous();
}

} // namespace fitq2_xpu
