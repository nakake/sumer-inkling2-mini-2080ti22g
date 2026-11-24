#pragma once

// Device-side write / read helpers of the K/V cache row formats (layout: KVCacheType in inkling/types.hpp).
// Every K/V writer and attention reader goes through these, so the quantization rule exists exactly once and the
// single-sequence, token-parallel and multi-slot kernels stay bitwise consistent with each other.

#include "common.cuh"
#include "inkling/types.hpp"
#include <cuda_fp16.h>
#include <cstdint>

namespace inkling {
namespace cuda {

// Cache row of logical position pos. Contiguous caches: the position (full) or its ring slot (SWA). Paged caches
// (slot_bt = the sequence's block table row, include/inkling/paged_kv.hpp): 16-row blocks, SWA tables are rings of
// max_blocks entries.
__device__ __forceinline__ int kv_phys_row(int pos, int cache_len, bool is_swa, const int32_t* slot_bt, int max_blocks) {
    if (!slot_bt) return is_swa ? (pos % cache_len) : pos;
    const int blk_idx = is_swa ? ((pos >> 4) % max_blocks) : (pos >> 4);
    return (slot_bt[blk_idx] << 4) + (pos & 15);
}

__device__ __forceinline__ float warp_reduce_min(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffff, v, offset));
    return v;
}

// Store channel ch (= hk * head_dim + c) of a cache row. For INT8 / INT4 all 32 lanes of the warp must call it
// together with ch = 32 * group + lane (one quantization group per call); F16 has no such requirement.
// The group scale is rounded to half before quantizing, so the stored codes are optimal for the scale the
// readers actually see. Kept as a true division: a reciprocal multiply was not measurable (the writer is ~1.5% of
// prefill) and flips INT4 codes at rounding ties, which moved the real-model INT4 logits guard (test_kernels)
// from cos 0.995 to 0.989.
template <KVCacheType KV_T>
__device__ __forceinline__ void kv_write_warp_group(uint8_t* __restrict__ row, int64_t data_bytes, int ch, float v) {
    if constexpr (KV_T == KVCacheType::F16) {
        reinterpret_cast<half*>(row)[ch] = __float2half(v);
    } else if constexpr (KV_T == KVCacheType::INT8) {
        const float amax = warp_reduce_max(fabsf(v));
        const half dh = __float2half(amax * (1.0f / 127.0f));
        const float d = __half2float(dh);
        const int q = d > 0.0f ? max(-127, min(127, __float2int_rn(v / d))) : 0;
        reinterpret_cast<int8_t*>(row)[ch] = static_cast<int8_t>(q);
        if ((ch & 31) == 0) reinterpret_cast<half*>(row + data_bytes)[ch >> 5] = dh;
    } else {
        const float vmin = warp_reduce_min(v);
        const float vmax = warp_reduce_max(v);
        const half2 sm = __floats2half2_rn((vmax - vmin) * (1.0f / 15.0f), vmin);
        const float2 f = __half22float2(sm);
        const int q = f.x > 0.0f ? max(0, min(15, __float2int_rn((v - f.y) / f.x))) : 0;
        const int hi = __shfl_down_sync(0xffffffff, q, 1);
        if ((ch & 1) == 0) row[ch >> 1] = static_cast<uint8_t>(q | (hi << 4));
        if ((ch & 31) == 0) reinterpret_cast<half2*>(row + data_bytes)[ch >> 5] = sm;
    }
}

// Quantization codes of 16 consecutive channels [ch0, ch0 + 16) of an INT8 / INT4 row (ch0 % 16 == 0, so they
// share one group) as exact floats, plus the group's (scale, min): channel value = code * scale + min (min = 0 for
// INT8). k_attn_gqa folds scale / min into its per-key scalars instead of dequantizing every channel.
// Codes are made by splicing the byte / nibble under the FP32 exponent of 2^23 (no I2F): 0x4B0000xx = 2^23 + xx.
template <KVCacheType KV_T>
__device__ __forceinline__ float2 kv_load16_codes(const uint8_t* __restrict__ row, int64_t data_bytes, int ch0, float* out) {
    static_assert(KV_T != KVCacheType::F16, "F16 rows have no codes");
    constexpr float kMagic = 8388608.0f; // 2^23
    if constexpr (KV_T == KVCacheType::INT8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row + ch0);
        const float d = __half2float(reinterpret_cast<const half*>(row + data_bytes)[ch0 >> 5]);
        const uint32_t w[4] = {raw.x ^ 0x80808080u, raw.y ^ 0x80808080u, raw.z ^ 0x80808080u, raw.w ^ 0x80808080u};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                // biased byte u = q + 128 -> 2^23 + u; subtracting 2^23 + 128 gives q exactly
                out[4 * i + b] = __uint_as_float(__byte_perm(w[i], 0x4B000000u, 0x7440u | b)) - (kMagic + 128.0f);
            }
        }
        return make_float2(d, 0.0f);
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(row + (ch0 >> 1));
        const float2 sm = __half22float2(reinterpret_cast<const half2*>(row + data_bytes)[ch0 >> 5]);
        const uint32_t w[2] = {raw.x, raw.y};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int n = 0; n < 8; ++n) out[8 * i + n] = __uint_as_float(((w[i] >> (4 * n)) & 0xFu) | 0x4B000000u) - kMagic;
        }
        return sm;
    }
}

// 8 consecutive channels [ch0, ch0 + 8) (ch0 % 8 == 0) dequantized to 8 halves packed in an int4 (shared-memory
// tile loaders of the tensor-core prefill attention). F16 is the plain 16-byte copy.
template <KVCacheType KV_T>
__device__ __forceinline__ int4 kv_load8_h(const uint8_t* __restrict__ row, int64_t data_bytes, int ch0) {
    if constexpr (KV_T == KVCacheType::F16) {
        return *reinterpret_cast<const int4*>(row + 2 * ch0);
    } else if constexpr (KV_T == KVCacheType::INT8) {
        // q * d in FP16 is the exact product rounded once, as the FP32 product rounded to half was: bitwise the same.
        const uint2 raw = *reinterpret_cast<const uint2*>(row + ch0);
        const half2 d2 = __half2half2(reinterpret_cast<const half*>(row + data_bytes)[ch0 >> 5]);
        int4 r;
        half2* h = reinterpret_cast<half2*>(&r);
        i8x4_to_half2x2(static_cast<int>(raw.x), d2, h);
        i8x4_to_half2x2(static_cast<int>(raw.y), d2, h + 2);
        return r;
    } else {
        // Nibble pair (2i, 2i + 1) of byte i: duplicate the byte into both halves, keep the low nibble in the low half
        // and the high nibble (= 16 q) in the high half under the exponent of 1024, then (h - 1024) * (1, 1/16) gives
        // both codes exactly. code * scale + min is one rounding (the old FP32 fma rounded to half could round twice).
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(row + (ch0 >> 1));
        const half2 sm = reinterpret_cast<const half2*>(row + data_bytes)[ch0 >> 5];
        const half2 sc2 = __low2half2(sm), mn2 = __high2half2(sm);
        const half2 unscale = __halves2half2(__float2half(1.0f), __float2half(0.0625f));
        const half2 unbias = __halves2half2(__float2half(-1024.0f), __float2half(-64.0f));
        int4 r;
        half2* h = reinterpret_cast<half2*>(&r);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t x = (__byte_perm(raw, 0u, 0x4040u | (0x0101u * i)) & 0x00F0000Fu) | 0x64006400u;
            const half2 q = __hfma2(*reinterpret_cast<const half2*>(&x), unscale, unbias);
            h[i] = __hfma2(q, sc2, mn2);
        }
        return r;
    }
}

// One channel (legacy / generic attention kernels; not on the hot path).
template <KVCacheType KV_T>
__device__ __forceinline__ float kv_load1(const uint8_t* __restrict__ row, int64_t data_bytes, int ch) {
    if constexpr (KV_T == KVCacheType::F16) {
        return __half2float(reinterpret_cast<const half*>(row)[ch]);
    } else if constexpr (KV_T == KVCacheType::INT8) {
        return static_cast<float>(reinterpret_cast<const int8_t*>(row)[ch]) *
               __half2float(reinterpret_cast<const half*>(row + data_bytes)[ch >> 5]);
    } else {
        const float2 sm = __half22float2(reinterpret_cast<const half2*>(row + data_bytes)[ch >> 5]);
        return fmaf(static_cast<float>((row[ch >> 1] >> (4 * (ch & 1))) & 0xF), sm.x, sm.y);
    }
}

} // namespace cuda
} // namespace inkling
