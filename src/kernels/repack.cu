#include "common.cuh"
#include <cmath>
#include <cstring>

namespace inkling {
namespace cuda {

void init_device_constants() {
    // Constant tables are statically initialized in common.cuh
}

__global__ void k_repack_q8_0_to_soa(
        const block_q8_0* __restrict__ src,
        int8_t* __restrict__ dst_qs,
        half* __restrict__ dst_d,
        int64_t M, int64_t nb, int64_t qs_row_bytes, int64_t d_row_elems) {
    const int64_t row = blockIdx.x;
    const int64_t blk = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (row >= M || blk >= nb) return;

    const block_q8_0 b = src[row * nb + blk];
    dst_d[row * d_row_elems + blk] = __ushort_as_half(b.d);

    // Copy 32 int8 bytes via 8 int32 stores (coalesced across block if nb is large, or per block)
    const int32_t* s32 = reinterpret_cast<const int32_t*>(b.qs);
    int32_t* d32 = reinterpret_cast<int32_t*>(dst_qs + row * qs_row_bytes + blk * 32);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        d32[i] = s32[i];
    }
}

__global__ void k_repack_nvfp4_to_soa(
        const block_nvfp4* __restrict__ src,
        uint8_t* __restrict__ dst_qs,
        uint8_t* __restrict__ dst_d,
        int64_t M, int64_t nb, int64_t qs_row_bytes, int64_t d_row_bytes) {
    const int64_t row = blockIdx.x;
    const int64_t blk = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (row >= M || blk >= nb) return;

    const block_nvfp4 b = src[row * nb + blk];
    uint32_t* d_dst = reinterpret_cast<uint32_t*>(dst_d + row * d_row_bytes + blk * 4);
    uint32_t d_u32 = static_cast<uint32_t>(b.d[0]) | (static_cast<uint32_t>(b.d[1]) << 8) |
                     (static_cast<uint32_t>(b.d[2]) << 16) | (static_cast<uint32_t>(b.d[3]) << 24);
    *d_dst = d_u32;

    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(b.qs);
    uint32_t* q_dst = reinterpret_cast<uint32_t*>(dst_qs + row * qs_row_bytes + blk * 32);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_dst[i] = s32[i];
    }
}

// 4 elements per thread (float4 in, 8-byte store out); the tail (n % 4) is converted element-wise.
__global__ void k_f32_to_f16(const float* __restrict__ src, half* __restrict__ dst, int64_t n) {
    const int64_t i4 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i4 + 3 < n) {
        const float4 v = *reinterpret_cast<const float4*>(src + i4);
        half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(dst + i4) = make_uint2(*reinterpret_cast<uint32_t*>(&a), *reinterpret_cast<uint32_t*>(&b));
    } else {
        for (int64_t i = i4; i < n; ++i) dst[i] = __float2half(src[i]);
    }
}

__global__ void k_f32_to_f16_scalar(const float* __restrict__ src, half* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_bf16_to_f16(const __nv_bfloat16* __restrict__ src, half* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(__bfloat162float(src[i]));
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

void launch_repack_q8_0_to_soa(const void* src, void* dst_qs, void* dst_d,
                               int64_t M, int64_t K, int64_t qs_row_bytes, int64_t d_row_bytes,
                               cudaStream_t stream) {
    const int64_t nb = K / 32;
    const int64_t d_row_elems = d_row_bytes / sizeof(half);
    dim3 block(128);
    dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>((nb + 127) / 128));
    k_repack_q8_0_to_soa<<<grid, block, 0, stream>>>(
        reinterpret_cast<const block_q8_0*>(src),
        reinterpret_cast<int8_t*>(dst_qs),
        reinterpret_cast<half*>(dst_d),
        M, nb, qs_row_bytes, d_row_elems);
    CUDA_CHECK(cudaGetLastError());
}

void launch_repack_nvfp4_to_soa(const void* src, void* dst_qs, void* dst_d,
                                int64_t M, int64_t K, int64_t qs_row_bytes, int64_t d_row_bytes,
                                cudaStream_t stream) {
    const int64_t nb = K / 64;
    dim3 block(128);
    dim3 grid(static_cast<unsigned int>(M), static_cast<unsigned int>((nb + 127) / 128));
    k_repack_nvfp4_to_soa<<<grid, block, 0, stream>>>(
        reinterpret_cast<const block_nvfp4*>(src),
        reinterpret_cast<uint8_t*>(dst_qs),
        reinterpret_cast<uint8_t*>(dst_d),
        M, nb, qs_row_bytes, d_row_bytes);
    CUDA_CHECK(cudaGetLastError());
}

void launch_f32_to_f16(const float* src, half* dst, int64_t n, cudaStream_t stream) {
    if (((reinterpret_cast<uintptr_t>(src) & 15) | (reinterpret_cast<uintptr_t>(dst) & 7)) == 0) {
        const int grid = static_cast<int>((n + 1023) / 1024);
        k_f32_to_f16<<<grid, 256, 0, stream>>>(src, dst, n);
    } else {
        const int grid = static_cast<int>((n + 255) / 256);
        k_f32_to_f16_scalar<<<grid, 256, 0, stream>>>(src, dst, n);
    }
}

void launch_bf16_to_f16(const void* src, half* dst, int64_t n, cudaStream_t stream) {
    int grid = static_cast<int>((n + 255) / 256);
    k_bf16_to_f16<<<grid, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(src), dst, n);
}

void launch_bf16_to_f32(const void* src, float* dst, int64_t n, cudaStream_t stream) {
    int grid = static_cast<int>((n + 255) / 256);
    k_bf16_to_f32<<<grid, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(src), dst, n);
}

} // namespace cuda
} // namespace inkling
