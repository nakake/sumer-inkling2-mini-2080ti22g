#pragma once

#include "inkling/types.hpp"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace inkling {
namespace cuda {

void init_device_constants();

constexpr int WARP_SIZE = 32;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    }
    return v;
}

template <int width>
__device__ __forceinline__ float subwarp_reduce_sum(float v) {
#pragma unroll
    for (int offset = width >> 1; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ int dp4a(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t* a8 = reinterpret_cast<const int8_t*>(&a);
    const int8_t* b8 = reinterpret_cast<const int8_t*>(&b);
    return c + a8[0]*b8[0] + a8[1]*b8[1] + a8[2]*b8[2] + a8[3]*b8[3];
#endif
}

// Fast 4-bit nibble lookup via __byte_perm (exact match to ggml-cuda get_int_from_table_16)
__device__ __forceinline__ int2 get_int_from_table_16(int q4, const int8_t* table) {
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(table);
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((static_cast<uint32_t>(q4) & 0x88888888u) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16u * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], static_cast<uint32_t>(q4) >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], static_cast<uint32_t>(q4) >> shift);
        tmp[i] = __byte_perm(low, high, sel >> shift);
    }
    return make_int2(static_cast<int>(__byte_perm(tmp[0], tmp[1], 0x6420u)),
                     static_cast<int>(__byte_perm(tmp[0], tmp[1], 0x7531u)));
}

static __constant__ float c_e8m0_half_lut[256] = {
    2.93873588e-39f, 5.87747175e-39f, 1.17549435e-38f, 2.3509887e-38f, 4.7019774e-38f, 9.40395481e-38f, 1.88079096e-37f, 3.76158192e-37f,
    7.52316385e-37f, 1.50463277e-36f, 3.00926554e-36f, 6.01853108e-36f, 1.20370622e-35f, 2.40741243e-35f, 4.81482486e-35f, 9.62964972e-35f,
    1.92592994e-34f, 3.85185989e-34f, 7.70371978e-34f, 1.54074396e-33f, 3.08148791e-33f, 6.16297582e-33f, 1.23259516e-32f, 2.46519033e-32f,
    4.93038066e-32f, 9.86076132e-32f, 1.97215226e-31f, 3.94430453e-31f, 7.88860905e-31f, 1.57772181e-30f, 3.15544362e-30f, 6.31088724e-30f,
    1.26217745e-29f, 2.5243549e-29f, 5.04870979e-29f, 1.00974196e-28f, 2.01948392e-28f, 4.03896783e-28f, 8.07793567e-28f, 1.61558713e-27f,
    3.23117427e-27f, 6.46234854e-27f, 1.29246971e-26f, 2.58493941e-26f, 5.16987883e-26f, 1.03397577e-25f, 2.06795153e-25f, 4.13590306e-25f,
    8.27180613e-25f, 1.65436123e-24f, 3.30872245e-24f, 6.6174449e-24f, 1.32348898e-23f, 2.64697796e-23f, 5.29395592e-23f, 1.05879118e-22f,
    2.11758237e-22f, 4.23516474e-22f, 8.47032947e-22f, 1.69406589e-21f, 3.38813179e-21f, 6.77626358e-21f, 1.35525272e-20f, 2.71050543e-20f,
    5.42101086e-20f, 1.08420217e-19f, 2.16840434e-19f, 4.33680869e-19f, 8.67361738e-19f, 1.73472348e-18f, 3.46944695e-18f, 6.9388939e-18f,
    1.38777878e-17f, 2.77555756e-17f, 5.55111512e-17f, 1.11022302e-16f, 2.22044605e-16f, 4.4408921e-16f, 8.8817842e-16f, 1.77635684e-15f,
    3.55271368e-15f, 7.10542736e-15f, 1.42108547e-14f, 2.84217094e-14f, 5.68434189e-14f, 1.13686838e-13f, 2.27373675e-13f, 4.54747351e-13f,
    9.09494702e-13f, 1.8189894e-12f, 3.63797881e-12f, 7.27595761e-12f, 1.45519152e-11f, 2.91038305e-11f, 5.82076609e-11f, 1.16415322e-10f,
    2.32830644e-10f, 4.65661287e-10f, 9.31322575e-10f, 1.86264515e-09f, 3.7252903e-09f, 7.4505806e-09f, 1.49011612e-08f, 2.98023224e-08f,
    5.96046448e-08f, 1.1920929e-07f, 2.38418579e-07f, 4.76837158e-07f, 9.53674316e-07f, 1.90734863e-06f, 3.81469727e-06f, 7.62939453e-06f,
    1.52587891e-05f, 3.05175781e-05f, 6.10351562e-05f, 0.000122070312f, 0.000244140625f, 0.00048828125f, 0.0009765625f, 0.001953125f,
    0.00390625f, 0.0078125f, 0.015625f, 0.03125f, 0.0625f, 0.125f, 0.25f, 0.5f,
    1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 32.0f, 64.0f, 128.0f,
    256.0f, 512.0f, 1024.0f, 2048.0f, 4096.0f, 8192.0f, 16384.0f, 32768.0f,
    65536.0f, 131072.0f, 262144.0f, 524288.0f, 1048576.0f, 2097152.0f, 4194304.0f, 8388608.0f,
    16777216.0f, 33554432.0f, 67108864.0f, 134217728.0f, 268435456.0f, 536870912.0f, 1.07374182e+09f, 2.14748365e+09f,
    4.2949673e+09f, 8.58993459e+09f, 1.71798692e+10f, 3.43597384e+10f, 6.87194767e+10f, 1.37438953e+11f, 2.74877907e+11f, 5.49755814e+11f,
    1.09951163e+12f, 2.19902326e+12f, 4.39804651e+12f, 8.79609302e+12f, 1.7592186e+13f, 3.51843721e+13f, 7.03687442e+13f, 1.40737488e+14f,
    2.81474977e+14f, 5.62949953e+14f, 1.12589991e+15f, 2.25179981e+15f, 4.50359963e+15f, 9.00719925e+15f, 1.80143985e+16f, 3.6028797e+16f,
    7.2057594e+16f, 1.44115188e+17f, 2.88230376e+17f, 5.76460752e+17f, 1.1529215e+18f, 2.30584301e+18f, 4.61168602e+18f, 9.22337204e+18f,
    1.84467441e+19f, 3.68934881e+19f, 7.37869763e+19f, 1.47573953e+20f, 2.95147905e+20f, 5.9029581e+20f, 1.18059162e+21f, 2.36118324e+21f,
    4.72236648e+21f, 9.44473297e+21f, 1.88894659e+22f, 3.77789319e+22f, 7.55578637e+22f, 1.51115727e+23f, 3.02231455e+23f, 6.0446291e+23f,
    1.20892582e+24f, 2.41785164e+24f, 4.83570328e+24f, 9.67140656e+24f, 1.93428131e+25f, 3.86856262e+25f, 7.73712525e+25f, 1.54742505e+26f,
    3.0948501e+26f, 6.1897002e+26f, 1.23794004e+27f, 2.47588008e+27f, 4.95176016e+27f, 9.90352031e+27f, 1.98070406e+28f, 3.96140813e+28f,
    7.92281625e+28f, 1.58456325e+29f, 3.1691265e+29f, 6.338253e+29f, 1.2676506e+30f, 2.5353012e+30f, 5.0706024e+30f, 1.01412048e+31f,
    2.02824096e+31f, 4.05648192e+31f, 8.11296384e+31f, 1.62259277e+32f, 3.24518554e+32f, 6.49037107e+32f, 1.29807421e+33f, 2.59614843e+33f,
    5.19229686e+33f, 1.03845937e+34f, 2.07691874e+34f, 4.15383749e+34f, 8.30767497e+34f, 1.66153499e+35f, 3.32306999e+35f, 6.64613998e+35f,
    1.329228e+36f, 2.65845599e+36f, 5.31691198e+36f, 1.0633824e+37f, 2.12676479e+37f, 4.25352959e+37f, 8.50705917e+37f, 0.0f,
};

// UE4M3 scale (stored halved, 0x7F/0xFF decode to 0) by integer bit assembly rather than a 256-entry
// __constant__ LUT: constant loads with per-lane divergent indices serialize (one cycle per distinct address
// per warp), which made every NVFP4 kernel scale-lookup bound. The ALU form is bit-exact with that LUT.
__device__ __forceinline__ float ue4m3_half_to_f32(uint32_t x) {
    const uint32_t e = (x >> 3) & 0xFu;
    const uint32_t m = x & 0x7u;
    float v = (e == 0) ? static_cast<float>(m) * 0.0009765625f
                       : __uint_as_float(((e + 119u) << 23) | (m << 20));
    v = (x & 0x80u) ? -v : v;
    return ((x & 0x7Fu) == 0x7Fu) ? 0.0f : v;
}

static __constant__ int8_t c_kvalues_fp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

static __constant__ int8_t c_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Quantize one 32-element block across a full warp (32 lanes), writing to block_q8_1* y
__device__ __forceinline__ void quantize_q8_1_lane(float xi, block_q8_1* y, int lane) {
    const float amax = warp_reduce_max(fabsf(xi));
    const float d = amax / 127.0f;
    const int8_t q = (amax == 0.0f) ? 0 : static_cast<int8_t>(roundf(xi / d));
    const int sum = warp_reduce_sum(static_cast<int>(q));
    y->qs[lane] = q;
    if (lane == 0) {
        y->ds = make_half2(__float2half(d), __float2half(d * static_cast<float>(sum)));
    }
}

// 4 signed int8 -> two half2 exactly: bias to unsigned (x ^ 0x80), splice each byte under the FP16
// exponent pattern 0x64 (= 1024 + u) and subtract 1152 (1024 + 128).
__device__ __forceinline__ void i8x4_to_half2x2(int v, half2 scale, half2* out) {
    const uint32_t w = static_cast<uint32_t>(v) ^ 0x80808080u;
    const uint32_t lo = __byte_perm(w, 0x64646464u, 0x5140);
    const uint32_t hi = __byte_perm(w, 0x64646464u, 0x5342);
    const half2 bias = __float2half2_rn(1152.0f);
    out[0] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&lo), bias), scale);
    out[1] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&hi), bias), scale);
}

// Tensor-core primitives (sm_75+). Fragment layouts (PTX ISA, mma.m16n8k8 .f16), g = lane / 4, q = lane % 4:
//   A (16x8, row): a0 = (row g, cols 2q, 2q+1), a1 = (row g + 8, same cols)
//   B (8x8, col):  b0 = (rows 2q, 2q+1, col g)
//   C f32 (16x8):  c0, c1 = (row g, cols 2q, 2q+1), c2, c3 = (row g + 8, same cols)
//   C f16 (16x8):  c0 = half2 of (row g, cols 2q, 2q+1), c1 = half2 of (row g + 8, same cols)
__device__ __forceinline__ void mma_m16n8k8_f32(float* c, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}

// FP16 accumulation: full tensor rate on GeForce Turing (FP32 accumulation runs at half rate there).
__device__ __forceinline__ void mma_m16n8k8_f16(uint32_t* c, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a0), "r"(a1), "r"(b0));
}

// Four 8x8 b16 matrices; lanes 8i..8i+7 give the row addresses of matrix i (16-byte aligned).
__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, const half* p) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t* r, const half* p) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

} // namespace cuda
} // namespace inkling
