#include "common.cuh"
#include "kernels.cuh"
#include <stdexcept>

namespace inkling {
namespace cuda {

// ============================================================================
// Dequantize PackedWeight (single slice) -> half [M, K] row-major for cuBLAS Prefill
// ============================================================================
// 16 weights per thread: one int4 of int8 in, two int4 of half out. dw * q is exact in float and the half
// product of the same operands is correctly rounded, so this is bitwise identical to __float2half(dw * q).
__global__ void k_dequant_soa_q8_0_to_f16(
        const int8_t* __restrict__ qs, const half* __restrict__ d, half* __restrict__ dst,
        int64_t M, int64_t K, int64_t qs_row_bytes, int64_t d_row_elems) {
    const int64_t chunks_per_row = K >> 4;
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= M * chunks_per_row) return;
    const int64_t row = c / chunks_per_row;
    const int64_t col = (c - row * chunks_per_row) << 4;
    const int4 q = __ldg(reinterpret_cast<const int4*>(qs + row * qs_row_bytes + col));
    const half2 sc = __half2half2(d[row * d_row_elems + (col >> 5)]);
    half2 o[8];
    i8x4_to_half2x2(q.x, sc, o + 0);
    i8x4_to_half2x2(q.y, sc, o + 2);
    i8x4_to_half2x2(q.z, sc, o + 4);
    i8x4_to_half2x2(q.w, sc, o + 6);
    int4* out = reinterpret_cast<int4*>(dst + row * K + col);
    out[0] = reinterpret_cast<const int4*>(o)[0];
    out[1] = reinterpret_cast<const int4*>(o)[1];
}

// 32 weights (two 16-value sub-blocks) per thread. Byte b of a sub-block holds value b (low nibble) and
// value b + 8 (high nibble); FP4 * UE4M3 is exact in FP16.
__global__ void k_dequant_soa_nvfp4_to_f16(
        const uint8_t* __restrict__ qs, const uint8_t* __restrict__ d, half* __restrict__ dst,
        int64_t M, int64_t K, int64_t qs_row_bytes, int64_t d_row_bytes) {
    const int64_t chunks_per_row = K >> 5;
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= M * chunks_per_row) return;
    const int64_t row = c / chunks_per_row;
    const int64_t col = (c - row * chunks_per_row) << 5;
    const int4 q = __ldg(reinterpret_cast<const int4*>(qs + row * qs_row_bytes + (col >> 1)));
    const uint8_t* dr = d + row * d_row_bytes + (col >> 4);
    const int qa[4] = {q.x, q.y, q.z, q.w};
    half2 o[16];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const half2 sc = __float2half2_rn(ue4m3_half_to_f32(dr[s]));
        const int2 v0 = get_int_from_table_16(qa[2 * s], c_kvalues_fp4);     // values 0..3 | 8..11
        const int2 v1 = get_int_from_table_16(qa[2 * s + 1], c_kvalues_fp4); // values 4..7 | 12..15
        i8x4_to_half2x2(v0.x, sc, o + s * 8 + 0);
        i8x4_to_half2x2(v1.x, sc, o + s * 8 + 2);
        i8x4_to_half2x2(v0.y, sc, o + s * 8 + 4);
        i8x4_to_half2x2(v1.y, sc, o + s * 8 + 6);
    }
    int4* out = reinterpret_cast<int4*>(dst + row * K + col);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = reinterpret_cast<const int4*>(o)[i];
}

__global__ void k_dequant_generic_to_f16(
        const void* __restrict__ src, QuantType type, half* __restrict__ dst,
        int64_t M, int64_t K) {
    const int64_t row = blockIdx.x;
    const int64_t col = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (row >= M || col >= K) return;

    float val = 0.0f;
    if (type == QuantType::F32) {
        val = reinterpret_cast<const float*>(src)[row * K + col];
    } else if (type == QuantType::F16) {
        dst[row * K + col] = reinterpret_cast<const half*>(src)[row * K + col];
        return;
    } else if (type == QuantType::BF16) {
        val = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(src)[row * K + col]);
    } else if (type == QuantType::Q8_0) {
        const int64_t nb = K / 32;
        const block_q8_0& blk = reinterpret_cast<const block_q8_0*>(src)[row * nb + (col >> 5)];
        val = __half2float(__ushort_as_half(blk.d)) * static_cast<float>(blk.qs[col & 31]);
    } else if (type == QuantType::NVFP4) {
        const int64_t nb = K / 64;
        const block_nvfp4& blk = reinterpret_cast<const block_nvfp4*>(src)[row * nb + (col >> 6)];
        int in_blk = static_cast<int>(col & 63);
        int sub = in_blk >> 4;
        int p = in_blk & 15;
        int byte_idx = sub * 8 + (p & 3) + ((p & 4) ? 4 : 0);
        uint8_t raw = blk.qs[byte_idx];
        int nib = (p >= 8) ? (raw >> 4) : (raw & 0xF);
        val = ue4m3_half_to_f32(blk.d[sub]) * static_cast<float>(c_kvalues_fp4[nib]);
    } else if (type == QuantType::Q4_0) {
        const int64_t nb = K / 32;
        const block_q4_0& blk = reinterpret_cast<const block_q4_0*>(src)[row * nb + (col >> 5)];
        int p = static_cast<int>(col & 31);
        int q = (p < 16) ? (blk.qs[p] & 0xF) : (blk.qs[p - 16] >> 4);
        val = __half2float(__ushort_as_half(blk.d)) * static_cast<float>(q - 8);
    } else if (type == QuantType::MXFP4) {
        const int64_t nb = K / 32;
        const block_mxfp4& blk = reinterpret_cast<const block_mxfp4*>(src)[row * nb + (col >> 5)];
        int p = static_cast<int>(col & 31);
        int nib = (p < 16) ? (blk.qs[p] & 0xF) : (blk.qs[p - 16] >> 4);
        val = c_e8m0_half_lut[blk.e] * static_cast<float>(c_kvalues_fp4[nib]);
    } else if (type == QuantType::IQ4_NL) {
        const int64_t nb = K / 32;
        const block_iq4_nl& blk = reinterpret_cast<const block_iq4_nl*>(src)[row * nb + (col >> 5)];
        int p = static_cast<int>(col & 31);
        int nib = (p < 16) ? (blk.qs[p] & 0xF) : (blk.qs[p - 16] >> 4);
        val = __half2float(__ushort_as_half(blk.d)) * static_cast<float>(c_kvalues_iq4nl[nib]);
    } else if (type == QuantType::Q4_K) {
        const int64_t nb = K / 256;
        const block_q4_K& bw = reinterpret_cast<const block_q4_K*>(src)[row * nb + (col >> 8)];
        half dh = __ushort_as_half(bw.d);
        half dmh = __ushort_as_half(bw.dmin);
        int i = static_cast<int>(col & 255);
        int j = i / 64;
        int l = i & 63;
        int sb = j * 2 + (l >= 32 ? 1 : 0);
        uint8_t sc, m;
        if (sb < 4) { sc = bw.scales[sb] & 63; m = bw.scales[sb + 4] & 63; }
        else { sc = (bw.scales[sb + 4] & 0xF) | ((bw.scales[sb - 4] >> 6) << 4); m = (bw.scales[sb + 4] >> 4) | ((bw.scales[sb] >> 6) << 4); }
        uint8_t qb = bw.qs[j * 32 + (l & 31)];
        int q = (l < 32) ? (qb & 0xF) : (qb >> 4);
        val = __half2float(dh) * sc * q - __half2float(dmh) * m;
    } else if (type == QuantType::Q5_K) {
        const int64_t nb = K / 256;
        const block_q5_K& bw = reinterpret_cast<const block_q5_K*>(src)[row * nb + (col >> 8)];
        half dh = __ushort_as_half(bw.d);
        half dmh = __ushort_as_half(bw.dmin);
        int i = static_cast<int>(col & 255);
        int j = i / 64;
        int l = i & 63;
        int sb = j * 2 + (l >= 32 ? 1 : 0);
        uint8_t sc, m;
        if (sb < 4) { sc = bw.scales[sb] & 63; m = bw.scales[sb + 4] & 63; }
        else { sc = (bw.scales[sb + 4] & 0xF) | ((bw.scales[sb - 4] >> 6) << 4); m = (bw.scales[sb + 4] >> 4) | ((bw.scales[sb] >> 6) << 4); }
        uint8_t qb = bw.qs[j * 32 + (l & 31)];
        int q = (l < 32) ? (qb & 0xF) : (qb >> 4);
        if ((bw.qh[l & 31] >> sb) & 1) q += 16;
        val = __half2float(dh) * sc * q - __half2float(dmh) * m;
    } else if (type == QuantType::Q6_K) {
        const int64_t nb = K / 256;
        const block_q6_K& bw = reinterpret_cast<const block_q6_K*>(src)[row * nb + (col >> 8)];
        half dh = __ushort_as_half(bw.d);
        int i = static_cast<int>(col & 255);
        int n = i / 128;
        int ii = i & 127;
        int l = ii & 31;
        int qidx = ii / 32;
        const uint8_t* ql = bw.ql + n * 64;
        const uint8_t* qh = bw.qh + n * 32;
        const int8_t* sc = bw.scales + n * 8;
        int is = l / 16;
        int q = 0;
        if (qidx == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
        else if (qidx == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
        else if (qidx == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
        else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
        int sc_idx = (qidx == 0 ? 0 : qidx == 1 ? 2 : qidx == 2 ? 4 : 6) + is;
        val = __half2float(dh) * static_cast<float>(sc[sc_idx]) * static_cast<float>(q - 32);
    } else if (type == QuantType::IQ4_XS) {
        const int64_t nb = K / 256;
        const block_iq4_xs& bw = reinterpret_cast<const block_iq4_xs*>(src)[row * nb + (col >> 8)];
        half dh = __ushort_as_half(bw.d);
        int i = static_cast<int>(col & 255);
        int ib = i / 32;
        int p = i & 31;
        uint8_t qb = bw.qs[ib * 16 + (p < 16 ? p : p - 16)];
        int nib = (p < 16) ? (qb & 0xF) : (qb >> 4);
        int ls = ((bw.scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F) | (((bw.scales_h >> (2 * ib)) & 0x03) << 4);
        val = __half2float(dh) * static_cast<float>(ls - 32) * static_cast<float>(c_kvalues_iq4nl[nib]);
    }
    dst[row * K + col] = __float2half(val);
}

void launch_dequantize_to_f16(const PackedWeight& W, int64_t slice_idx, half* dst_f16, cudaStream_t stream) {
    dim3 block(256);
    dim3 grid(static_cast<unsigned int>(W.M), static_cast<unsigned int>((W.K + 255) / 256));
    auto aligned16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; };
    auto grid_for = [&](int64_t per_thread) {
        return static_cast<unsigned int>((W.M * (W.K / per_thread) + 255) / 256);
    };
    if (W.type == QuantType::SOA_Q8_0) {
        const int8_t* qs = reinterpret_cast<const int8_t*>(W.qs) + slice_idx * W.qs_slice_bytes;
        const half* d = reinterpret_cast<const half*>(reinterpret_cast<const uint8_t*>(W.scales) + slice_idx * W.d_slice_bytes);
        if (W.K % 32 != 0 || W.qs_row_bytes % 16 != 0 || !aligned16(qs) || !aligned16(dst_f16)) {
            throw std::runtime_error("launch_dequantize_to_f16: SOA_Q8_0 needs 16-byte aligned rows");
        }
        k_dequant_soa_q8_0_to_f16<<<grid_for(16), 256, 0, stream>>>(
            qs, d, dst_f16, W.M, W.K, W.qs_row_bytes, W.d_row_bytes / 2);
    } else if (W.type == QuantType::SOA_NVFP4) {
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(W.qs) + slice_idx * W.qs_slice_bytes;
        const uint8_t* d = reinterpret_cast<const uint8_t*>(W.scales) + slice_idx * W.d_slice_bytes;
        if (W.K % 32 != 0 || W.qs_row_bytes % 16 != 0 || !aligned16(qs) || !aligned16(dst_f16)) {
            throw std::runtime_error("launch_dequantize_to_f16: SOA_NVFP4 needs 16-byte aligned rows");
        }
        k_dequant_soa_nvfp4_to_f16<<<grid_for(32), 256, 0, stream>>>(
            qs, d, dst_f16, W.M, W.K, W.qs_row_bytes, W.d_row_bytes);
    } else {
        const void* src = reinterpret_cast<const uint8_t*>(W.data) + slice_idx * W.slice_bytes;
        k_dequant_generic_to_f16<<<grid, block, 0, stream>>>(src, W.type, dst_f16, W.M, W.K);
    }
    CUDA_CHECK(cudaGetLastError());
}

__global__ void k_f16_to_f32(const half2* __restrict__ src, float2* __restrict__ dst, int64_t n2) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n2) dst[i] = __half22float2(src[i]);
}

__global__ void k_f16_to_f32_scalar(const half* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

void launch_f16_to_f32(const half* src, float* dst, int64_t n, cudaStream_t stream) {
    if ((n % 2) == 0 && (reinterpret_cast<uintptr_t>(dst) & 7) == 0 && (reinterpret_cast<uintptr_t>(src) & 3) == 0) {
        const int64_t n2 = n / 2;
        k_f16_to_f32<<<static_cast<unsigned int>((n2 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const half2*>(src), reinterpret_cast<float2*>(dst), n2);
    } else {
        k_f16_to_f32_scalar<<<static_cast<unsigned int>((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
    }
}

void launch_gemm_prefill(const PackedWeight& W,
                         const float* x_f32,
                         float* dst,
                         int64_t B,
                         half* scratch_w_f16,
                         half* scratch_x_f16,
                         cublasHandle_t cublas,
                         cudaStream_t stream,
                         half* scratch_out_f16) {
    // Row-major: dst[B, M] = x[B, K] @ W[M, K]^T
    // In col-major cuBLAS: dst_col[M, B] = W_col[K, M]^T @ x_col[K, B]
    const half* w_ptr = nullptr;
    if (W.type == QuantType::F16) {
        w_ptr = reinterpret_cast<const half*>(W.data);
    } else {
        launch_dequantize_to_f16(W, 0, scratch_w_f16, stream);
        w_ptr = scratch_w_f16;
    }
    launch_f32_to_f16(x_f32, scratch_x_f16, B * W.K, stream);

    cublasSetStream(cublas, stream);
    // FP16 accumulation runs the tensor cores at full rate on GeForce Turing (FP32 accumulation is half rate):
    // pp512 +6%, 1323-token NLL within 4e-5 of FP32. The projection outputs stay far from the FP16 range
    // (max |y| ~22 on Inkling-2-Mini). Odd M x B keep FP32 accumulation.
    if (scratch_out_f16 != nullptr && (W.M * B) % 2 == 0) {
        const half alpha16 = __float2half(1.0f), beta16 = __float2half(0.0f);
        const cublasStatus_t st16 = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(W.M), static_cast<int>(B), static_cast<int>(W.K),
            &alpha16,
            w_ptr, CUDA_R_16F, static_cast<int>(W.K),
            scratch_x_f16, CUDA_R_16F, static_cast<int>(W.K),
            &beta16,
            scratch_out_f16, CUDA_R_16F, static_cast<int>(W.M),
            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st16 != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasGemmEx (FP16 accumulate) failed in prefill");
        launch_f16_to_f32(scratch_out_f16, dst, W.M * B, stream);
        return;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(W.M), static_cast<int>(B), static_cast<int>(W.K),
        &alpha,
        w_ptr, CUDA_R_16F, static_cast<int>(W.K),
        scratch_x_f16, CUDA_R_16F, static_cast<int>(W.K),
        &beta,
        dst, CUDA_R_32F, static_cast<int>(W.M),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasGemmEx failed in prefill");
    }
}

} // namespace cuda
} // namespace inkling
