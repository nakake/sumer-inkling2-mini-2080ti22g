#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +              \
                                     std::to_string(__LINE__) + ": " + cudaGetErrorString(err__)); \
        }                                                                                          \
    } while (0)

namespace inkling {

enum class QuantType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    // Internal SoA repacked formats
    SOA_Q8_0 = 1000,
    SOA_NVFP4 = 1001,
};

inline const char* quant_type_name(QuantType t) {
    switch (t) {
        case QuantType::F32: return "F32";
        case QuantType::F16: return "F16";
        case QuantType::BF16: return "BF16";
        case QuantType::Q4_0: return "Q4_0";
        case QuantType::Q4_1: return "Q4_1";
        case QuantType::Q5_0: return "Q5_0";
        case QuantType::Q5_1: return "Q5_1";
        case QuantType::Q8_0: return "Q8_0";
        case QuantType::Q8_1: return "Q8_1";
        case QuantType::Q2_K: return "Q2_K";
        case QuantType::Q3_K: return "Q3_K";
        case QuantType::Q4_K: return "Q4_K";
        case QuantType::Q5_K: return "Q5_K";
        case QuantType::Q6_K: return "Q6_K";
        case QuantType::Q8_K: return "Q8_K";
        case QuantType::IQ4_NL: return "IQ4_NL";
        case QuantType::IQ4_XS: return "IQ4_XS";
        case QuantType::MXFP4: return "MXFP4";
        case QuantType::NVFP4: return "NVFP4";
        case QuantType::I32: return "I32";
        case QuantType::SOA_Q8_0: return "SOA_Q8_0";
        case QuantType::SOA_NVFP4: return "SOA_NVFP4";
        default: return "UNKNOWN";
    }
}

inline size_t quant_block_size(QuantType t) {
    switch (t) {
        case QuantType::F32:
        case QuantType::F16:
        case QuantType::BF16:
        case QuantType::I8:
        case QuantType::I16:
        case QuantType::I32:
        case QuantType::I64:
        case QuantType::F64: return 1;
        case QuantType::Q4_0:
        case QuantType::Q4_1:
        case QuantType::Q5_0:
        case QuantType::Q5_1:
        case QuantType::Q8_0:
        case QuantType::Q8_1:
        case QuantType::IQ4_NL:
        case QuantType::MXFP4: return 32;
        case QuantType::NVFP4: return 64;
        case QuantType::Q2_K:
        case QuantType::Q3_K:
        case QuantType::Q4_K:
        case QuantType::Q5_K:
        case QuantType::Q6_K:
        case QuantType::Q8_K:
        case QuantType::IQ4_XS: return 256;
        default: return 1;
    }
}

inline size_t quant_type_bytes(QuantType t) {
    switch (t) {
        case QuantType::F32: return 4;
        case QuantType::F16: return 2;
        case QuantType::BF16: return 2;
        case QuantType::I8: return 1;
        case QuantType::I16: return 2;
        case QuantType::I32: return 4;
        case QuantType::I64: return 8;
        case QuantType::F64: return 8;
        case QuantType::Q4_0: return 18;
        case QuantType::Q4_1: return 20;
        case QuantType::Q5_0: return 22;
        case QuantType::Q5_1: return 24;
        case QuantType::Q8_0: return 34;
        case QuantType::Q8_1: return 36;
        case QuantType::Q2_K: return 84;
        case QuantType::Q3_K: return 110;
        case QuantType::Q4_K: return 144;
        case QuantType::Q5_K: return 176;
        case QuantType::Q6_K: return 210;
        case QuantType::Q8_K: return 292;
        case QuantType::IQ4_NL: return 18;
        case QuantType::IQ4_XS: return 136;
        case QuantType::MXFP4: return 17;
        case QuantType::NVFP4: return 36;
        default: return 0;
    }
}

__host__ __device__ inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1) / a * a;
}

#pragma pack(push, 1)
struct block_q4_0 {
    uint16_t d;
    uint8_t qs[16];
};
struct block_q4_1 {
    uint16_t d;
    uint16_t m;
    uint8_t qs[16];
};
struct block_q8_0 {
    uint16_t d;
    int8_t qs[32];
};
struct block_mxfp4 {
    uint8_t e;
    uint8_t qs[16];
};
struct block_nvfp4 {
    uint8_t d[4];
    uint8_t qs[32];
};
struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
struct block_iq4_nl {
    uint16_t d;
    uint8_t qs[16];
};
struct block_iq4_xs {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
#pragma pack(pop)

struct alignas(4) block_q8_1 {
    half2 ds;
    int8_t qs[32];
};

inline float host_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float host_ue4m3_half_to_fp32(uint8_t x) {
    if (x == 0 || x == 0x7F || x == 0xFF) return 0.0f;
    int exp = (x >> 3) & 0xF;
    int man = x & 0x7;
    float raw = (exp == 0) ? std::ldexp(static_cast<float>(man), -9)
                           : std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
    if (x & 0x80) raw = -raw;
    return raw * 0.5f;
}

static_assert(sizeof(block_q8_0) == 34);
static_assert(sizeof(block_q8_1) == 36);
static_assert(sizeof(block_nvfp4) == 36);
static_assert(sizeof(block_mxfp4) == 17);
static_assert(sizeof(block_q4_0) == 18);
static_assert(sizeof(block_q4_K) == 144);
static_assert(sizeof(block_q5_K) == 176);
static_assert(sizeof(block_q6_K) == 210);
static_assert(sizeof(block_iq4_nl) == 18);
static_assert(sizeof(block_iq4_xs) == 136);

// Packed GPU matrix/expert representation
// For 2D: M rows x K cols (ne0=K, ne1=M, E=1)
// For 3D (MoE experts): E slices of M rows x K cols
// Standard AoS formats use `data` directly.
// SoA_Q8_0: `qs` [E, M, qs_stride_bytes] (int8, 16B aligned per row), `scales` [E, M, d_stride_elems] (half)
// SoA_NVFP4: `qs` [E, M, qs_stride_bytes] (uint8, 16B aligned per row), `scales` [E, M, d_stride_elems] (uint8 UE4M3)
// K/V cache element format of the main engine (--kv-dtype). A token row of n_kv_dim = n_head_kv * head_dim elements
// is one self-contained byte slice [data | scales], both parts padded to 16 bytes, so slot / ring / checkpoint
// arithmetic only needs kv_row_bytes(). Quantized formats use groups of 32 consecutive channels of one head: that is
// exactly one warp iteration of the K/V write kernels and lies inside the 16 channels one k_attn_gqa lane reads.
//   F16:  half[n_kv_dim]                                    (2048 B/row for 8 x 128)
//   INT8: int8[n_kv_dim] symmetric in [-127, 127], half scale per group                         (1088 B/row)
//   INT4: 4-bit [0, 15] asymmetric (x = q * scale + min), low nibble = even channel; half2(scale, min) per group
//                                                                                               (640 B/row)
enum class KVCacheType : int { F16 = 0, INT8 = 1, INT4 = 2 };
constexpr int kKVQuantGroup = 32;

__host__ __device__ constexpr int64_t kv_align16(int64_t b) { return (b + 15) & ~static_cast<int64_t>(15); }
__host__ __device__ constexpr int64_t kv_data_bytes_per_row(KVCacheType t, int64_t n_kv_dim) {
    return t == KVCacheType::F16 ? n_kv_dim * 2 : t == KVCacheType::INT8 ? kv_align16(n_kv_dim) : kv_align16(n_kv_dim / 2);
}
__host__ __device__ constexpr int64_t kv_scale_bytes_per_row(KVCacheType t, int64_t n_kv_dim) {
    return t == KVCacheType::F16 ? 0
         : kv_align16((n_kv_dim / kKVQuantGroup) * (t == KVCacheType::INT8 ? 2 : 4));
}
__host__ __device__ constexpr int64_t kv_row_bytes(KVCacheType t, int64_t n_kv_dim) {
    return kv_data_bytes_per_row(t, n_kv_dim) + kv_scale_bytes_per_row(t, n_kv_dim);
}

inline const char* kv_cache_type_name(KVCacheType t) {
    switch (t) {
        case KVCacheType::F16: return "f16";
        case KVCacheType::INT8: return "int8";
        case KVCacheType::INT4: return "int4";
    }
    return "?";
}

// Accepts f16 / fp16, int8 / q8 / q8_0, int4 / q4 / q4_0 (case-sensitive, lower case).
inline KVCacheType parse_kv_cache_type(const std::string& s) {
    if (s == "f16" || s == "fp16") return KVCacheType::F16;
    if (s == "int8" || s == "q8" || s == "q8_0") return KVCacheType::INT8;
    if (s == "int4" || s == "q4" || s == "q4_0") return KVCacheType::INT4;
    throw std::runtime_error("--kv-dtype expects f16, int8 or int4 (got '" + s + "')");
}

struct PackedWeight {
    QuantType type = QuantType::F32;
    int64_t K = 0;
    int64_t M = 0;
    int64_t E = 1;

    // Raw or AoS buffer
    void* data = nullptr;
    size_t slice_bytes = 0;

    // SoA buffers (when type == SOA_Q8_0 or SOA_NVFP4)
    void* qs = nullptr;
    void* scales = nullptr;
    int64_t qs_row_bytes = 0;   // aligned to 16 bytes
    int64_t d_row_bytes = 0;    // aligned to 4 bytes
    size_t qs_slice_bytes = 0;
    size_t d_slice_bytes = 0;

    // Optional per-expert float32 scale [E]
    float* expert_scales = nullptr;

    bool is_valid() const { return (data != nullptr || qs != nullptr) && K > 0 && M > 0; }
};

} // namespace inkling
