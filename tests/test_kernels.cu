#include "inkling/config.hpp"
#include "inkling/dflash2.hpp"
#include "inkling/dspark.hpp"
#include "inkling/engine.hpp"
#include "inkling/image_decode.hpp"
#include "inkling/openai_api.hpp"
#include "inkling/sampling.hpp"
#include "inkling/server_batch.hpp"
#include "inkling/server_generator.hpp"
#include "inkling/gguf.hpp"
#include "inkling/tokenizer.hpp"
#include "inkling/types.hpp"
#include "inkling/vision.hpp"
#include "inkling/weights.hpp"
#include "dflash2_kernels.cuh"
#include "dspark_kernels.cuh"
#include "kernels.cuh"
#include "kv_quant.cuh"
#include "vision_kernels.cuh"
#include "test_paths.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <functional>
#include <iterator>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <unistd.h>

using namespace inkling;

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t hm = mant >> 13;
    if ((mant >> 12) & 1u) hm += 1u;
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (hm & 0x3FFu));
}

// Host mirror of kv_write_warp_group (src/kernels/kv_quant.cuh): same half rounding of the group scale, same
// round-to-nearest-even codes, so host-built caches are what the device writers would store.
static void host_kv_quant_row(KVCacheType t, const float* x, int n, uint8_t* row) {
    const int64_t db = kv_data_bytes_per_row(t, n);
    if (t == KVCacheType::F16) {
        for (int i = 0; i < n; ++i) reinterpret_cast<half*>(row)[i] = __float2half(x[i]);
        return;
    }
    for (int g = 0; g < n / 32; ++g) {
        const float* xg = x + 32 * g;
        if (t == KVCacheType::INT8) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xg[i]));
            const half dh = __float2half(amax * (1.0f / 127.0f));
            const float d = __half2float(dh);
            for (int i = 0; i < 32; ++i) {
                const int q = d > 0.0f ? std::max(-127, std::min(127, static_cast<int>(std::nearbyint(xg[i] / d)))) : 0;
                reinterpret_cast<int8_t*>(row)[32 * g + i] = static_cast<int8_t>(q);
            }
            reinterpret_cast<half*>(row + db)[g] = dh;
        } else {
            float vmin = xg[0], vmax = xg[0];
            for (int i = 1; i < 32; ++i) { vmin = std::min(vmin, xg[i]); vmax = std::max(vmax, xg[i]); }
            const half sh = __float2half((vmax - vmin) * (1.0f / 15.0f)), mh = __float2half(vmin);
            const float sc = __half2float(sh), mn = __half2float(mh);
            for (int i = 0; i < 32; i += 2) {
                int q[2];
                for (int j = 0; j < 2; ++j) {
                    q[j] = sc > 0.0f ? std::max(0, std::min(15, static_cast<int>(std::nearbyint((xg[i + j] - mn) / sc)))) : 0;
                }
                row[(32 * g + i) >> 1] = static_cast<uint8_t>(q[0] | (q[1] << 4));
            }
            reinterpret_cast<half*>(row + db)[2 * g] = sh;
            reinterpret_cast<half*>(row + db)[2 * g + 1] = mh;
        }
    }
}

// Dequantized channel i of a row and the quantization step of its group (0 for F16).
static float host_kv_dequant(KVCacheType t, const uint8_t* row, int n, int i, float* step = nullptr) {
    const int64_t db = kv_data_bytes_per_row(t, n);
    if (t == KVCacheType::F16) {
        if (step) *step = 0.0f;
        return __half2float(reinterpret_cast<const half*>(row)[i]);
    }
    if (t == KVCacheType::INT8) {
        const float d = __half2float(reinterpret_cast<const half*>(row + db)[i >> 5]);
        if (step) *step = d;
        return static_cast<float>(reinterpret_cast<const int8_t*>(row)[i]) * d;
    }
    const float sc = __half2float(reinterpret_cast<const half*>(row + db)[2 * (i >> 5)]);
    const float mn = __half2float(reinterpret_cast<const half*>(row + db)[2 * (i >> 5) + 1]);
    if (step) *step = sc;
    return std::fma(static_cast<float>((row[i >> 1] >> (4 * (i & 1))) & 0xF), sc, mn);
}

static constexpr KVCacheType kAllKV[3] = {KVCacheType::F16, KVCacheType::INT8, KVCacheType::INT4};

static int g_new_fail = 0;
static const char* pass_fail(bool ok) {
    if (!ok) ++g_new_fail;
    return ok ? "PASS" : "FAIL";
}

// Counted into the summary line so a run that skipped the model-backed tests does not read as a full pass.
static int g_skip = 0;
static void print_skip(const char* test, const char* what, const std::string& path) {
    ++g_skip;
    printf("[%s] SKIP (no %s at %s)\n", test, what, path.c_str());
}

template <typename T>
static T* dev_upload(const std::vector<T>& h) {
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(T)));
    if (!h.empty()) CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <typename T>
static std::vector<T> dev_download(const T* d, size_t n) {
    std::vector<T> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// sample_host (openai_api.cpp) reference with a full sort, for build_target_dist
static void ref_target_dist(const std::vector<float>& logits, const SamplerParams& p, std::vector<int32_t>& ids,
                            std::vector<double>& probs) {
    const int32_t n = static_cast<int32_t>(logits.size());
    std::vector<int32_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    auto cmp = [&](int32_t a, int32_t b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); };
    int32_t keep = n;
    if (p.top_k > 0 && p.top_k < n) {
        keep = p.top_k;
        std::partial_sort(idx.begin(), idx.begin() + keep, idx.end(), cmp);
    } else {
        std::sort(idx.begin(), idx.end(), cmp);
    }
    const float mx = logits[idx[0]];
    std::vector<double> pr(keep);
    double sum = 0.0;
    for (int32_t i = 0; i < keep; ++i) { pr[i] = std::exp(static_cast<double>(logits[idx[i]] - mx) / p.temperature); sum += pr[i]; }
    int32_t cut = keep;
    if (p.min_p > 0.0f) {
        const double thr = p.min_p * pr[0];
        for (int32_t i = 1; i < cut; ++i) if (pr[i] < thr) { cut = i; break; }
    }
    if (p.top_p < 1.0f) {
        double acc = 0.0;
        for (int32_t i = 0; i < cut; ++i) { acc += pr[i] / sum; if (acc >= p.top_p) { cut = i + 1; break; } }
    }
    double tot = 0.0;
    for (int32_t i = 0; i < cut; ++i) tot += pr[i];
    ids.assign(idx.begin(), idx.begin() + cut);
    probs.resize(cut);
    for (int32_t i = 0; i < cut; ++i) probs[i] = pr[i] / tot;
}


// Pre-vectorization scalar dequant kernels (Stage 3B), the bitwise references for the vectorized ones.
__global__ void ref_dequant_q8_0(const int8_t* qs, const half* d, half* dst, int64_t M, int64_t K, int64_t qs_row_bytes,
                                 int64_t d_row_elems) {
    const int64_t row = blockIdx.x, col = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (row >= M || col >= K) return;
    dst[row * K + col] = __float2half(__half2float(d[row * d_row_elems + (col >> 5)]) * static_cast<float>(qs[row * qs_row_bytes + col]));
}

__global__ void ref_dequant_nvfp4(const uint8_t* qs, const uint8_t* d, half* dst, int64_t M, int64_t K, int64_t qs_row_bytes,
                                  int64_t d_row_bytes) {
    static constexpr int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const int64_t row = blockIdx.x, col = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (row >= M || col >= K) return;
    const int64_t sub = col >> 4;
    const int p = static_cast<int>(col & 15);
    const uint8_t raw = qs[row * qs_row_bytes + sub * 8 + (p & 3) + ((p & 4) ? 4 : 0)];
    const int nib = (p >= 8) ? (raw >> 4) : (raw & 0xF);
    const uint32_t x = d[row * d_row_bytes + sub];
    const uint32_t e = (x >> 3) & 0xFu, m = x & 0x7u;
    float sc = (e == 0) ? static_cast<float>(m) * 0.0009765625f : __uint_as_float(((e + 119u) << 23) | (m << 20));
    sc = (x & 0x80u) ? -sc : sc;
    if ((x & 0x7Fu) == 0x7Fu) sc = 0.0f;
    dst[row * K + col] = __float2half(sc * static_cast<float>(kv[nib]));
}

__global__ void ref_f32_to_f16(const float* src, half* dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

// Every 8- / 16-channel chunk of n_rows cache rows through the attention-side readers: kv_load8_h (tile loader,
// halves) and kv_load16_codes (k_attn_gqa, codes + (scale, min)).
template <KVCacheType KV_T>
__global__ void test_kv_readers(const uint8_t* rows, int n_rows, int n, half* out8, float* codes16, float2* sm16) {
    const int64_t row_b = kv_row_bytes(KV_T, n), db = kv_data_bytes_per_row(KV_T, n);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_rows * (n / 8); i += gridDim.x * blockDim.x) {
        const int r = i / (n / 8), c8 = (i % (n / 8)) * 8;
        *reinterpret_cast<int4*>(out8 + static_cast<int64_t>(r) * n + c8) = cuda::kv_load8_h<KV_T>(rows + r * row_b, db, c8);
        if (c8 % 16 == 0) {
            sm16[static_cast<int64_t>(r) * (n / 16) + c8 / 16] =
                cuda::kv_load16_codes<KV_T>(rows + r * row_b, db, c8, codes16 + static_cast<int64_t>(r) * n + c8);
        }
    }
}

// Minimal GGUF v3 writer for synthetic / requantized mmproj files in the vision tests.
struct GgufOut {
    struct Tensor {
        std::string name;
        std::vector<int64_t> dims;
        QuantType type;
        std::vector<uint8_t> bytes;
    };
    std::vector<uint8_t> kv;
    uint64_t n_kv = 0;
    std::vector<Tensor> tensors;

    template <typename T> void put(std::vector<uint8_t>& o, T v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        o.insert(o.end(), p, p + sizeof(T));
    }
    void put_str(std::vector<uint8_t>& o, const std::string& s) {
        put<uint64_t>(o, s.size());
        o.insert(o.end(), s.begin(), s.end());
    }
    void key(const std::string& k, GGUFMetaType t) { put_str(kv, k); put<uint32_t>(kv, static_cast<uint32_t>(t)); ++n_kv; }
    void kv_str(const std::string& k, const std::string& v) { key(k, GGUFMetaType::STRING); put_str(kv, v); }
    void kv_u32(const std::string& k, uint32_t v) { key(k, GGUFMetaType::UINT32); put(kv, v); }
    void kv_f32(const std::string& k, float v) { key(k, GGUFMetaType::FLOAT32); put(kv, v); }
    void kv_bool(const std::string& k, bool v) { key(k, GGUFMetaType::BOOL); put<uint8_t>(kv, v ? 1 : 0); }
    void kv_f32_arr(const std::string& k, const std::vector<float>& v) {
        key(k, GGUFMetaType::ARRAY);
        put<uint32_t>(kv, static_cast<uint32_t>(GGUFMetaType::FLOAT32));
        put<uint64_t>(kv, v.size());
        for (float x : v) put(kv, x);
    }
    void add(const std::string& name, std::vector<int64_t> dims, QuantType type, std::vector<uint8_t> bytes) {
        tensors.push_back({name, std::move(dims), type, std::move(bytes)});
    }
    void write(const std::string& path) {
        std::vector<uint8_t> o;
        o.insert(o.end(), {'G', 'G', 'U', 'F'});
        put<uint32_t>(o, 3);
        put<uint64_t>(o, tensors.size());
        put<uint64_t>(o, n_kv);
        o.insert(o.end(), kv.begin(), kv.end());
        uint64_t off = 0;
        for (const Tensor& t : tensors) {
            put_str(o, t.name);
            put<uint32_t>(o, static_cast<uint32_t>(t.dims.size()));
            for (int64_t d : t.dims) put<uint64_t>(o, static_cast<uint64_t>(d));
            put<uint32_t>(o, static_cast<uint32_t>(t.type));
            put<uint64_t>(o, off);
            off = align_up(off + t.bytes.size(), 32);
        }
        o.resize(align_up(o.size(), 32), 0);
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(o.data()), static_cast<std::streamsize>(o.size()));
        for (const Tensor& t : tensors) {
            f.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
            const size_t pad = align_up(t.bytes.size(), 32) - t.bytes.size();
            const char zeros[32] = {};
            f.write(zeros, static_cast<std::streamsize>(pad));
        }
        if (!f) throw std::runtime_error("failed to write " + path);
    }
};

static uint16_t h16(float x) { return __half_as_ushort(__float2half(x)); }
static float f16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

template <typename T> static std::vector<uint8_t> as_bytes(const std::vector<T>& v) {
    std::vector<uint8_t> b(v.size() * sizeof(T));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

// ggml quantize_row_q8_0_ref: d = amax / 127 (stored as half), q = round(x / d) with the float d.
static std::vector<uint8_t> quant_q8_0(const float* x, int64_t n) {
    std::vector<block_q8_0> b(static_cast<size_t>(n / 32));
    for (size_t i = 0; i < b.size(); ++i) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[i * 32 + j]));
        const float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
        b[i].d = h16(d);
        for (int j = 0; j < 32; ++j) b[i].qs[j] = static_cast<int8_t>(std::lround(x[i * 32 + j] * id));
    }
    return as_bytes(b);
}

static std::vector<uint8_t> quant_q4_0(const float* x, int64_t n) {
    std::vector<block_q4_0> b(static_cast<size_t>(n / 32));
    for (size_t i = 0; i < b.size(); ++i) {
        float amax = 0.0f, mx = 0.0f;
        for (int j = 0; j < 32; ++j) {
            if (std::fabs(x[i * 32 + j]) > amax) { amax = std::fabs(x[i * 32 + j]); mx = x[i * 32 + j]; }
        }
        const float d = mx / -8.0f, id = d ? 1.0f / d : 0.0f;
        b[i].d = h16(d);
        for (int j = 0; j < 16; ++j) {
            const int q0 = std::min(15, static_cast<int>(x[i * 32 + j] * id + 8.5f));
            const int q1 = std::min(15, static_cast<int>(x[i * 32 + 16 + j] * id + 8.5f));
            b[i].qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
    return as_bytes(b);
}

// Simple (not RMSE-optimal) Q4_K: per 32-value sub-block x ~ q * sc * d - m * dmin with 6-bit sc / m.
static std::vector<uint8_t> quant_q4_k(const float* x, int64_t n) {
    std::vector<block_q4_K> b(static_cast<size_t>(n / 256));
    for (size_t i = 0; i < b.size(); ++i) {
        const float* xb = x + i * 256;
        float scale[8], mn[8], max_scale = 0.0f, max_min = 0.0f;
        for (int s = 0; s < 8; ++s) {
            float lo = xb[s * 32], hi = xb[s * 32];
            for (int j = 0; j < 32; ++j) { lo = std::min(lo, xb[s * 32 + j]); hi = std::max(hi, xb[s * 32 + j]); }
            lo = std::min(lo, 0.0f);
            scale[s] = (hi - lo) / 15.0f;
            mn[s] = -lo;
            max_scale = std::max(max_scale, scale[s]);
            max_min = std::max(max_min, mn[s]);
        }
        const float d = max_scale / 63.0f, dmin = max_min / 63.0f;
        b[i].d = h16(d);
        b[i].dmin = h16(dmin);
        const float dh = f16f(b[i].d), dmh = f16f(b[i].dmin);
        uint8_t sc[8], m[8];
        for (int s = 0; s < 8; ++s) {
            sc[s] = static_cast<uint8_t>(std::min(63L, dh > 0 ? std::lround(scale[s] / dh) : 0L));
            m[s] = static_cast<uint8_t>(std::min(63L, dmh > 0 ? std::lround(mn[s] / dmh) : 0L));
        }
        for (int j = 0; j < 4; ++j) {
            b[i].scales[j] = static_cast<uint8_t>(sc[j] | ((sc[j + 4] >> 4) << 6));
            b[i].scales[j + 4] = static_cast<uint8_t>(m[j] | ((m[j + 4] >> 4) << 6));
            b[i].scales[j + 8] = static_cast<uint8_t>((sc[j + 4] & 0xF) | ((m[j + 4] & 0xF) << 4));
        }
        for (int j = 0; j < 4; ++j) {
            for (int l = 0; l < 32; ++l) {
                int q[2];
                for (int h = 0; h < 2; ++h) {
                    const int s = j * 2 + h;
                    const float step = dh * sc[s];
                    const float v = xb[j * 64 + h * 32 + l] + dmh * m[s];
                    q[h] = step > 0 ? std::max(0, std::min(15, static_cast<int>(std::lround(v / step)))) : 0;
                }
                b[i].qs[j * 32 + l] = static_cast<uint8_t>(q[0] | (q[1] << 4));
            }
        }
    }
    return as_bytes(b);
}

// Host decoders mirroring k_dequant_generic_to_f16 (src/kernels/gemm_prefill.cu), rounded to half like it.
static std::vector<float> dequant_host_f16(QuantType t, const std::vector<uint8_t>& bytes, int64_t n) {
    std::vector<float> out(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        float v = 0.0f;
        if (t == QuantType::Q8_0) {
            const auto& b = reinterpret_cast<const block_q8_0*>(bytes.data())[i / 32];
            v = f16f(b.d) * static_cast<float>(b.qs[i % 32]);
        } else if (t == QuantType::Q4_0) {
            const auto& b = reinterpret_cast<const block_q4_0*>(bytes.data())[i / 32];
            const int p = static_cast<int>(i % 32);
            const int q = p < 16 ? (b.qs[p] & 0xF) : (b.qs[p - 16] >> 4);
            v = f16f(b.d) * static_cast<float>(q - 8);
        } else if (t == QuantType::Q4_K) {
            const auto& b = reinterpret_cast<const block_q4_K*>(bytes.data())[i / 256];
            const int k = static_cast<int>(i % 256), j = k / 64, l = k % 64, sb = j * 2 + (l >= 32);
            int sc, m;
            if (sb < 4) { sc = b.scales[sb] & 63; m = b.scales[sb + 4] & 63; }
            else { sc = (b.scales[sb + 4] & 0xF) | ((b.scales[sb - 4] >> 6) << 4); m = (b.scales[sb + 4] >> 4) | ((b.scales[sb] >> 6) << 4); }
            const uint8_t qb = b.qs[j * 32 + (l & 31)];
            const int q = l < 32 ? (qb & 0xF) : (qb >> 4);
            v = f16f(b.d) * sc * q - f16f(b.dmin) * m;
        } else {
            throw std::runtime_error("dequant_host_f16: unsupported type");
        }
        out[static_cast<size_t>(i)] = f16f(h16(v));
    }
    return out;
}

static double cosine(const std::vector<float>& a, const std::vector<float>& b, float* max_abs = nullptr) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float mabs = 0.0f;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        dot += double(a[i]) * b[i];
        na += double(a[i]) * a[i];
        nb += double(b[i]) * b[i];
        mabs = std::max(mabs, std::fabs(a[i] - b[i]));
    }
    if (max_abs) *max_abs = mabs;
    return a.size() == b.size() ? dot / (std::sqrt(na * nb) + 1e-30) : 0.0;
}

// Synthetic inkling2v mmproj (D=256, 2 layers, patch 8, 8x8 posemb grid). `type_of(name)` picks each
// tensor's GGUF dtype; with `dequant_twin` quantized tensors are written as their own host-dequantized
// values (F16 matrices / F32 vectors), i.e. the FP16 file a correct quantized load must reproduce.
static void write_synth_mmproj(const std::string& path, const std::function<QuantType(const std::string&)>& type_of,
                               bool dequant_twin, const std::vector<int64_t>& patch_dims = {192, 256}) {
    constexpr int D = 256, H = 4, I = 512, L = 2, P = 8, MRG = 2, G = 8, PH = 512, PD = 256;
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    GgufOut g;
    g.kv_str("general.type", "mmproj");
    g.kv_bool("clip.has_vision_encoder", true);
    g.kv_str("clip.vision.projector_type", "inkling2v");
    g.kv_u32("clip.vision.embedding_length", D);
    g.kv_u32("clip.vision.feed_forward_length", I);
    g.kv_u32("clip.vision.block_count", L);
    g.kv_u32("clip.vision.attention.head_count", H);
    g.kv_u32("clip.vision.patch_size", P);
    g.kv_u32("clip.vision.spatial_merge_size", MRG);
    g.kv_u32("clip.vision.projection_dim", PD);
    g.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    g.kv_f32("clip.vision.rope_freq_base", 10000.0f);
    g.kv_f32_arr("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    g.kv_f32_arr("clip.vision.image_std", {0.5f, 0.5f, 0.5f});

    // init: 0 = matrix N(0, 1/K), 1 = N(0, 0.02^2) bias, 2 = 1 + N(0, 0.1^2) norm weight, 3 = N(0, 0.5^2)
    auto add = [&](const std::string& name, std::vector<int64_t> dims, int init) {
        int64_t n = 1;
        for (int64_t d : dims) n *= d;
        const float sd = init == 0 ? 1.0f / std::sqrt(static_cast<float>(n / dims.back()))
                       : init == 1 ? 0.02f : init == 2 ? 0.1f : 0.5f;
        std::vector<float> x(static_cast<size_t>(n));
        for (auto& v : x) v = (init == 2 ? 1.0f : 0.0f) + sd * nd(rng);
        const QuantType t = type_of(name);
        std::vector<uint8_t> q;
        if (t == QuantType::F32) {
            g.add(name, dims, t, as_bytes(x));
            return;
        } else if (t == QuantType::F16) {
            std::vector<uint16_t> h(x.size());
            for (size_t i = 0; i < x.size(); ++i) h[i] = h16(x[i]);
            g.add(name, dims, t, as_bytes(h));
            return;
        } else if (t == QuantType::Q8_0) {
            q = quant_q8_0(x.data(), n);
        } else if (t == QuantType::Q4_0) {
            q = quant_q4_0(x.data(), n);
        } else if (t == QuantType::Q4_K) {
            q = quant_q4_k(x.data(), n);
        } else {
            q.assign(static_cast<size_t>(n / quant_block_size(t) * quant_type_bytes(t)), 0);
        }
        if (!dequant_twin) {
            g.add(name, dims, t, std::move(q));
            return;
        }
        const std::vector<float> dq = dequant_host_f16(t, q, n);
        if (init == 0) {
            std::vector<uint16_t> h(dq.size());
            for (size_t i = 0; i < dq.size(); ++i) h[i] = h16(dq[i]);
            g.add(name, dims, QuantType::F16, as_bytes(h));
        } else {
            g.add(name, dims, QuantType::F32, as_bytes(dq));
        }
    };
    add("v.patch_embd.weight", patch_dims, 0);
    add("v.class_embd", {D}, 3);
    add("v.class_position_embd.weight", {D}, 3);
    add("v.position_embd.weight", {D, G * G}, 3);
    add("v.pre_ln.weight", {D}, 2);
    add("v.pre_ln.bias", {D}, 1);
    for (int il = 0; il < L; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        add(p + "ln1.weight", {D}, 2);
        add(p + "ln1.bias", {D}, 1);
        for (const char* m : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
            add(p + m + ".weight", {D, D}, 0);
            add(p + m + ".bias", {D}, 1);
        }
        add(p + "ls1.weight", {D}, 3);
        add(p + "ln2.weight", {D}, 2);
        add(p + "ln2.bias", {D}, 1);
        add(p + "ffn_up.weight", {D, I}, 0);
        add(p + "ffn_up.bias", {I}, 1);
        add(p + "ffn_down.weight", {I, D}, 0);
        add(p + "ffn_down.bias", {D}, 1);
        add(p + "ls2.weight", {D}, 3);
    }
    add("mm.1.weight", {D * MRG * MRG, PH}, 0);
    add("mm.1.bias", {PH}, 1);
    add("mm.2.weight", {PH, PD}, 0);
    add("mm.2.bias", {PD}, 1);
    g.write(path);
}

static DecodedImage synth_test_image(int w, int h) {
    DecodedImage di;
    di.width = w;
    di.height = h;
    di.rgb.resize(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint8_t* px = &di.rgb[(static_cast<size_t>(y) * w + x) * 3];
            px[0] = static_cast<uint8_t>((x * 255) / std::max(1, w - 1));
            px[1] = static_cast<uint8_t>((y * 255) / std::max(1, h - 1));
            px[2] = static_cast<uint8_t>(((x / 7 + y / 5) % 2) ? 230 : 25);
        }
    }
    return di;
}

// Copy of an F16 mmproj with every 2D `.weight` matrix whose row length is a multiple of 32 requantized to
// Q8_0, i.e. what `llama-quantize mmproj-F16.gguf out.gguf Q8_0` produces (position_embd stays F32 there too).
static void requantize_mmproj_q8_0(const std::string& src, const std::string& dst) {
    GGUFFile in(src);
    GgufOut g;
    g.kv_str("general.type", in.get_str("general.type", "mmproj"));
    g.kv_bool("clip.has_vision_encoder", true);
    g.kv_str("clip.vision.projector_type", in.get_str("clip.vision.projector_type"));
    for (const char* k : {"clip.vision.embedding_length", "clip.vision.feed_forward_length", "clip.vision.block_count",
                          "clip.vision.attention.head_count", "clip.vision.patch_size", "clip.vision.spatial_merge_size",
                          "clip.vision.projection_dim"}) {
        g.kv_u32(k, static_cast<uint32_t>(in.get_i64(k)));
    }
    g.kv_f32("clip.vision.attention.layer_norm_epsilon", static_cast<float>(in.get_f64("clip.vision.attention.layer_norm_epsilon", 1e-5)));
    g.kv_f32("clip.vision.rope_freq_base", static_cast<float>(in.get_f64("clip.vision.rope_freq_base", 10000.0)));
    for (const char* k : {"clip.vision.image_mean", "clip.vision.image_std"}) {
        const auto a = in.get_f64_arr(k);
        g.kv_f32_arr(k, std::vector<float>(a.begin(), a.end()));
    }
    for (const GGUFTensorInfo& t : in.tensors()) {
        std::vector<int64_t> dims(t.dims, t.dims + t.n_dims);
        const bool mat = t.n_dims == 2 && t.dims[0] % 32 == 0 && t.name != "v.position_embd.weight" &&
                         t.name.size() > 7 && t.name.compare(t.name.size() - 7, 7, ".weight") == 0 &&
                         (t.type == QuantType::F16 || t.type == QuantType::F32);
        const uint8_t* raw = static_cast<const uint8_t*>(t.data);
        if (!mat) {
            g.add(t.name, dims, t.type, std::vector<uint8_t>(raw, raw + t.n_bytes));
            continue;
        }
        const int64_t n = dims[0] * dims[1];
        std::vector<float> x(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            x[i] = t.type == QuantType::F32 ? reinterpret_cast<const float*>(raw)[i]
                                             : f16f(reinterpret_cast<const uint16_t*>(raw)[i]);
        }
        g.add(t.name, dims, QuantType::Q8_0, quant_q8_0(x.data(), n));
    }
    g.write(dst);
}

// 1. Test SoA_Q8_0 GEMV accuracy + bandwidth
static void test_soa_q8_0_gemv(std::mt19937& rng, std::uniform_real_distribution<float>& dist) {
    const int M = 6528, K = 2304;
    const int nb = K / 32;
    std::vector<block_q8_0> h_w(M * nb);
    std::vector<float> h_x(K);
    for (int k = 0; k < K; ++k) h_x[k] = dist(rng);
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < nb; ++b) {
            float d = 0.01f * (1.0f + 0.5f * dist(rng));
            h_w[m * nb + b].d = f32_to_f16(d);
            for (int i = 0; i < 32; ++i) {
                h_w[m * nb + b].qs[i] = static_cast<int8_t>((m * 13 + b * 7 + i * 3) % 251 - 125);
            }
        }
    }
    // CPU ref (quantized x_q8_1 match)
    std::vector<float> h_x_q(K);
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(h_x[b * 32 + i]));
        float dx = amax / 127.0f;
        float dx_f16 = host_fp16_to_fp32(f32_to_f16(dx));
        for (int i = 0; i < 32; ++i) {
            int q = (amax == 0.0f) ? 0 : static_cast<int>(std::round(h_x[b * 32 + i] / dx));
            h_x_q[b * 32 + i] = dx_f16 * static_cast<float>(q);
        }
    }
    std::vector<float> ref(M, 0.0f);
    for (int m = 0; m < M; ++m) {
        double s = 0.0;
        for (int b = 0; b < nb; ++b) {
            float dw = host_fp16_to_fp32(h_w[m * nb + b].d);
            for (int i = 0; i < 32; ++i) {
                s += dw * h_w[m * nb + b].qs[i] * h_x_q[b * 32 + i];
            }
        }
        ref[m] = static_cast<float>(s);
    }

    void *d_raw = nullptr, *d_qs = nullptr, *d_sc = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    block_q8_1* d_xq = nullptr;
    CUDA_CHECK(cudaMalloc(&d_raw, h_w.size() * sizeof(block_q8_0)));
    CUDA_CHECK(cudaMemcpy(d_raw, h_w.data(), h_w.size() * sizeof(block_q8_0), cudaMemcpyHostToDevice));
    int64_t qs_rb = align_up(K, 16);
    int64_t d_rb = align_up(nb * 2, 4);
    CUDA_CHECK(cudaMalloc(&d_qs, M * qs_rb));
    CUDA_CHECK(cudaMalloc(&d_sc, M * d_rb));
    CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xq, nb * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice));

    cuda::launch_repack_q8_0_to_soa(d_raw, d_qs, d_sc, M, K, qs_rb, d_rb, 0);
    cuda::launch_quantize_q8_1(d_x, d_xq, K, 1, 0);

    PackedWeight pw;
    pw.type = QuantType::SOA_Q8_0;
    pw.K = K; pw.M = M; pw.E = 1;
    pw.qs = d_qs; pw.scales = d_sc;
    pw.qs_row_bytes = qs_rb; pw.d_row_bytes = d_rb;
    cuda::launch_linear(pw, d_x, d_xq, d_y, 1, nullptr, nullptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got(M);
    CUDA_CHECK(cudaMemcpy(got.data(), d_y, M * sizeof(float), cudaMemcpyDeviceToHost));
    float err = max_abs_diff(ref, got);
    printf("[Test SoA_Q8_0 GEMV %dx%d] max_abs_diff = %.6e %s\n", M, K, err, pass_fail(err < 1e-2f));

    // Benchmark SoA_Q8_0
    for (int i = 0; i < 20; ++i) cuda::launch_linear(pw, d_x, d_xq, d_y, 1, nullptr, nullptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    for (int i = 0; i < 200; ++i) cuda::launch_linear(pw, d_x, d_xq, d_y, 1, nullptr, nullptr, 0);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0;
    cudaEventElapsedTime(&ms, ev0, ev1);
    double bytes = static_cast<double>(M) * (K + nb * 2) * 200.0;
    printf("[Bench SoA_Q8_0 %dx%d] %.3f us/call -> %.1f GB/s\n", M, K, ms * 1000.0 / 200.0, bytes / (ms * 1e6));

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_raw); cudaFree(d_qs); cudaFree(d_sc); cudaFree(d_x); cudaFree(d_y); cudaFree(d_xq);
}

// 1b. K-tiled SoA_Q8_0 GEMV (B > 1 stages x in K tiles when B * K does not fit the per-shape budget, up to 32 rows
//     per launch) and the slot-mapped Wo conv epilogue: every row bitwise equal to a B = 1 launch of that row.
static void test_k_tiled_soa_q8_0_gemv() {
    std::mt19937 rg(97);
    std::uniform_int_distribution<int> dq(-127, 127);
    std::uniform_real_distribution<float> du(-1.0f, 1.0f);
    struct Shape { int M, K; bool conv; };
    // 75 row tiles (> SMs: 24 KB tiles from 8 rows), 32 row tiles with a partial last tile, Wo + conv slots
    const Shape shapes[] = {{2400, 3072, false}, {1000, 2336, false}, {2304, 3072, true}};
    const int n_conv = 4, n_past = 3, n_sl = 32;
    bool all_ok = true;
    for (const Shape& sh : shapes) {
        const int nb = sh.K / 32;
        const int64_t qs_rb = sh.K, d_rb = align_up(nb * 2, 4);
        std::vector<int8_t> hq(static_cast<size_t>(sh.M) * qs_rb);
        std::vector<half> hd(static_cast<size_t>(sh.M) * d_rb / 2);
        for (auto& v : hq) v = static_cast<int8_t>(dq(rg));
        for (auto& v : hd) v = __float2half(0.02f * (du(rg) + 1.5f));
        std::vector<float> hx(32 * sh.K), hres(32 * sh.M), hcw(sh.M * n_conv), hst(n_sl * sh.M * n_past);
        for (auto* v : {&hx, &hres, &hcw, &hst}) for (auto& x : *v) x = du(rg);
        std::vector<int32_t> hslot(32);
        for (int i = 0; i < 32; ++i) hslot[i] = (i * 7 + 3) % n_sl;
        int8_t* d_q = dev_upload(hq);
        half* d_d = dev_upload(hd);
        float *d_x = dev_upload(hx), *d_res = dev_upload(hres), *d_cw = dev_upload(hcw);
        float *d_st0 = dev_upload(hst), *d_st1 = dev_upload(hst);
        float *d_y0 = dev_upload(std::vector<float>(32 * sh.M)), *d_y1 = dev_upload(std::vector<float>(32 * sh.M));
        int32_t* d_slot = dev_upload(hslot);
        block_q8_1* d_xq;
        CUDA_CHECK(cudaMalloc(&d_xq, 32 * nb * sizeof(block_q8_1)));
        cuda::launch_quantize_q8_1(d_x, d_xq, sh.K, 32, 0);
        PackedWeight pw;
        pw.type = QuantType::SOA_Q8_0;
        pw.K = sh.K; pw.M = sh.M; pw.E = 1;
        pw.qs = d_q; pw.scales = d_d;
        pw.qs_row_bytes = qs_rb; pw.d_row_bytes = d_rb;
        auto run = [&](int B, int b0, float* y, float* st) {
            if (sh.conv) {
                cuda::launch_linear_conv_residual_slots(pw, d_xq + b0 * nb, y + static_cast<int64_t>(b0) * sh.M, B, d_cw, st,
                                                        d_res + static_cast<int64_t>(b0) * sh.M, n_conv, d_slot + b0,
                                                        static_cast<int64_t>(sh.M) * n_past, 0);
            } else {
                cuda::launch_linear(pw, nullptr, d_xq + b0 * nb, y + static_cast<int64_t>(b0) * sh.M, B, nullptr, nullptr, 0);
            }
        };
        for (int B : {2, 3, 8, 13, 16, 17, 32}) {
            CUDA_CHECK(cudaMemcpy(d_st0, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_st1, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice));
            run(B, 0, d_y0, d_st0);
            for (int b = 0; b < B; ++b) run(1, b, d_y1, d_st1);
            CUDA_CHECK(cudaDeviceSynchronize());
            const size_t n = static_cast<size_t>(B) * sh.M;
            bool ok = std::memcmp(dev_download(d_y0, n).data(), dev_download(d_y1, n).data(), n * 4) == 0;
            if (sh.conv) ok &= dev_download(d_st0, hst.size()) == dev_download(d_st1, hst.size());
            if (!ok) printf("  mismatch M=%d K=%d conv=%d B=%d\n", sh.M, sh.K, (int)sh.conv, B);
            all_ok &= ok;
        }
        for (void* p : {(void*)d_q, (void*)d_d, (void*)d_x, (void*)d_res, (void*)d_cw, (void*)d_st0, (void*)d_st1,
                        (void*)d_y0, (void*)d_y1, (void*)d_slot, (void*)d_xq}) cudaFree(p);
    }
    printf("[Test K-tiled SoA_Q8_0 GEMV + conv slots B=2..32] bitwise vs B=1 rows=%d %s\n", (int)all_ok, pass_fail(all_ok));
}

// 1c. Verify's fused Wo + attn post-conv (launch_linear_conv_residual, one sequence: the conv recurs across rows)
//     at Wo's K = 3072 for B = 1..16: with allow_tiled, B = 15, 16 (x past 48 KB) are taken and K-tiled, and every
//     row's output, recorded conv input (hist) and the final conv state equal B one-row launches bit for bit.
//     Without allow_tiled those two are refused, so prefill keeps its cuBLAS route.
static void test_wo_conv_residual_verify16() {
    std::mt19937 rg(131);
    std::uniform_int_distribution<int> dq(-127, 127);
    std::uniform_real_distribution<float> du(-1.0f, 1.0f);
    const int M = 2304, K = 3072, nb = K / 32, n_conv = 4, n_past = n_conv - 1, kRows = 16;
    const int64_t qs_rb = K, d_rb = align_up(nb * 2, 4);
    std::vector<int8_t> hq(static_cast<size_t>(M) * qs_rb);
    std::vector<half> hd(static_cast<size_t>(M) * d_rb / 2);
    for (auto& v : hq) v = static_cast<int8_t>(dq(rg));
    for (auto& v : hd) v = __float2half(0.02f * (du(rg) + 1.5f));
    std::vector<float> hx(kRows * K), hres(kRows * M), hcw(M * n_conv), hst(M * n_past);
    for (auto* v : {&hx, &hres, &hcw, &hst}) for (auto& x : *v) x = du(rg);
    int8_t* d_q = dev_upload(hq);
    half* d_d = dev_upload(hd);
    float *d_x = dev_upload(hx), *d_res = dev_upload(hres), *d_cw = dev_upload(hcw);
    float *d_st0 = dev_upload(hst), *d_st1 = dev_upload(hst);
    const std::vector<float> zeros(static_cast<size_t>(kRows) * M);
    float *d_y0 = dev_upload(zeros), *d_y1 = dev_upload(zeros), *d_h0 = dev_upload(zeros), *d_h1 = dev_upload(zeros);
    block_q8_1* d_xq;
    CUDA_CHECK(cudaMalloc(&d_xq, kRows * nb * sizeof(block_q8_1)));
    cuda::launch_quantize_q8_1(d_x, d_xq, K, kRows, 0);
    PackedWeight pw;
    pw.type = QuantType::SOA_Q8_0;
    pw.K = K; pw.M = M; pw.E = 1;
    pw.qs = d_q; pw.scales = d_d;
    pw.qs_row_bytes = qs_rb; pw.d_row_bytes = d_rb;
    bool all_ok = true, gate_ok = true;
    for (int B = 1; B <= kRows; ++B) {
        CUDA_CHECK(cudaMemcpy(d_st0, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_st1, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice));
        // The prefill gate: refused exactly when x of all B rows does not fit 48 KB (B = 15, 16 at K = 3072).
        const bool fits = static_cast<int64_t>(B) * (K + nb * 4) <= 48 * 1024;
        float* d_tmp_st = dev_upload(hst);
        const bool plain = cuda::launch_linear_conv_residual(pw, d_xq, d_y0, B, d_cw, d_tmp_st, d_res, n_conv, 0);
        cudaFree(d_tmp_st);
        gate_ok &= plain == fits;
        bool ok = cuda::launch_linear_conv_residual(pw, d_xq, d_y0, B, d_cw, d_st0, d_res, n_conv, 0, d_h0, true);
        for (int b = 0; b < B; ++b) {
            ok &= cuda::launch_linear_conv_residual(pw, d_xq + b * nb, d_y1 + static_cast<int64_t>(b) * M, 1, d_cw, d_st1,
                                                    d_res + static_cast<int64_t>(b) * M, n_conv, 0,
                                                    d_h1 + static_cast<int64_t>(b) * M, true);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        const size_t n = static_cast<size_t>(B) * M;
        ok &= std::memcmp(dev_download(d_y0, n).data(), dev_download(d_y1, n).data(), n * 4) == 0;
        ok &= std::memcmp(dev_download(d_h0, n).data(), dev_download(d_h1, n).data(), n * 4) == 0;
        ok &= dev_download(d_st0, hst.size()) == dev_download(d_st1, hst.size());
        if (!ok) printf("  mismatch B=%d\n", B);
        all_ok &= ok;
    }
    for (void* p : {(void*)d_q, (void*)d_d, (void*)d_x, (void*)d_res, (void*)d_cw, (void*)d_st0, (void*)d_st1,
                    (void*)d_y0, (void*)d_y1, (void*)d_h0, (void*)d_h1, (void*)d_xq}) cudaFree(p);
    printf("[Test verify Wo + conv K=3072 B=1..16 allow_tiled] bitwise vs B=1 rows=%d prefill gate=%d %s\n",
           (int)all_ok, (int)gate_ok, pass_fail(all_ok && gate_ok));
}

// 1d. Mid-size matrices (Wo, draft wo/down, K/V) run the warp-row GEMV (k_gemv_soa_q8_0_rows). Its rows must be the
//     row-tile kernel's bit for bit: the same weights viewed as the first M rows of an M_big-row matrix (>= 4 row tiles
//     per SM, so that launch keeps the row-tile kernel) are the reference, for launch_linear and for the fused Wo
//     post-conv (outputs, recorded conv inputs, final conv state), with and without allow_tiled.
static void test_gemv_rows_vs_tile() {
    std::mt19937 rg(173);
    std::uniform_int_distribution<int> dq(-127, 127);
    std::uniform_real_distribution<float> du(-1.0f, 1.0f);
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    struct Shape { int M, K; bool conv; };
    const Shape shapes[] = {{2304, 3072, true}, {2304, 4096, true}, {2304, 6912, true},
                            {1024, 2304, false}, {384, 2304, false}, {1001, 2336, false}};
    const int n_conv = 4, n_past = n_conv - 1, kRows = 16;
    bool all_ok = true;
    for (const Shape& sh : shapes) {
        const int M = sh.M, K = sh.K, nb = K / 32;
        const int M_big = 4 * sms * 32 + 32;
        const int64_t qs_rb = K, d_rb = align_up(nb * 2, 4);
        std::vector<int8_t> hq(static_cast<size_t>(M_big) * qs_rb);
        std::vector<half> hd(static_cast<size_t>(M_big) * d_rb / 2);
        for (auto& v : hq) v = static_cast<int8_t>(dq(rg));
        for (auto& v : hd) v = __float2half(0.02f * (du(rg) + 1.5f));
        std::vector<float> hx(kRows * K), hcw(static_cast<size_t>(M_big) * n_conv), hst(static_cast<size_t>(M_big) * n_past);
        std::vector<float> hres_s(static_cast<size_t>(kRows) * M), hres_b(static_cast<size_t>(kRows) * M_big);
        for (auto* v : {&hx, &hcw, &hst, &hres_b}) for (auto& x : *v) x = du(rg);
        for (int b = 0; b < kRows; ++b)
            for (int r = 0; r < M; ++r) hres_s[static_cast<size_t>(b) * M + r] = hres_b[static_cast<size_t>(b) * M_big + r];
        int8_t* d_q = dev_upload(hq);
        half* d_d = dev_upload(hd);
        float *d_x = dev_upload(hx), *d_cw = dev_upload(hcw), *d_res_s = dev_upload(hres_s), *d_res_b = dev_upload(hres_b);
        float *d_st_s = dev_upload(hst), *d_st_b = dev_upload(hst);
        const std::vector<float> zeros(static_cast<size_t>(kRows) * M_big);
        float *d_ys = dev_upload(zeros), *d_yb = dev_upload(zeros), *d_hs = dev_upload(zeros), *d_hb = dev_upload(zeros);
        block_q8_1* d_xq;
        CUDA_CHECK(cudaMalloc(&d_xq, kRows * nb * sizeof(block_q8_1)));
        cuda::launch_quantize_q8_1(d_x, d_xq, K, kRows, 0);
        PackedWeight ps;
        ps.type = QuantType::SOA_Q8_0;
        ps.K = K; ps.M = M; ps.E = 1;
        ps.qs = d_q; ps.scales = d_d;
        ps.qs_row_bytes = qs_rb; ps.d_row_bytes = d_rb;
        PackedWeight pb = ps;
        pb.M = M_big;
        // Row r of output row b: [b * M + r] for the M-row view, [b * M_big + r] for the reference.
        auto same_rows = [&](const float* small, const float* big, int B) {
            const std::vector<float> s = dev_download(small, static_cast<size_t>(B) * M);
            const std::vector<float> g = dev_download(big, static_cast<size_t>(B) * M_big);
            for (int b = 0; b < B; ++b)
                if (std::memcmp(s.data() + static_cast<size_t>(b) * M, g.data() + static_cast<size_t>(b) * M_big, M * 4) != 0) return false;
            return true;
        };
        for (int B : {1, 2, 4, 8, 15, 16}) {
            const int grid = cuda::gemv_soa_rows_grid_for(ps, B);
            cuda::launch_linear(ps, nullptr, d_xq, d_ys, B, nullptr, nullptr, 0);
            cuda::launch_linear(pb, nullptr, d_xq, d_yb, B, nullptr, nullptr, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            bool ok = same_rows(d_ys, d_yb, B);
            if (sh.conv) {
                for (bool tiled : {false, true}) {
                    CUDA_CHECK(cudaMemcpy(d_st_s, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_st_b, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice));
                    const bool rs = cuda::launch_linear_conv_residual(ps, d_xq, d_ys, B, d_cw, d_st_s, d_res_s, n_conv, 0, d_hs, tiled);
                    const bool rb = cuda::launch_linear_conv_residual(pb, d_xq, d_yb, B, d_cw, d_st_b, d_res_b, n_conv, 0, d_hb, tiled);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    ok &= rs == rb;
                    if (rs && rb) {
                        ok &= same_rows(d_ys, d_yb, B) && same_rows(d_hs, d_hb, B);
                        const size_t ns = static_cast<size_t>(M) * n_past;
                        ok &= std::memcmp(dev_download(d_st_s, ns).data(), dev_download(d_st_b, ns).data(), ns * 4) == 0;
                    }
                }
            }
            printf("  M=%d K=%d B=%d rows grid=%d %s\n", M, K, B, grid, ok ? "ok" : "MISMATCH");
            all_ok &= ok;
        }
        for (void* p : {(void*)d_q, (void*)d_d, (void*)d_x, (void*)d_cw, (void*)d_res_s, (void*)d_res_b, (void*)d_st_s,
                        (void*)d_st_b, (void*)d_ys, (void*)d_yb, (void*)d_hs, (void*)d_hb, (void*)d_xq}) cudaFree(p);
    }
    printf("[Test warp-row SoA_Q8_0 GEMV + Wo conv B=1..16] bitwise vs row-tile kernel=%d %s\n", (int)all_ok,
           pass_fail(all_ok));
}

// 1e. launch_linear_multi3 (loop-controller Q/Rel/Gate + K + V in one launch, B = 1..16) against three separate
//     launch_linear calls, bit for bit; the odd shapes leave partial row tiles in every segment.
static void test_linear_multi3() {
    std::mt19937 rg(211);
    std::uniform_int_distribution<int> dq(-127, 127);
    std::uniform_real_distribution<float> du(-1.0f, 1.0f);
    struct Case { int n, K; int M[3]; };
    const Case cases[] = {{3, 2304, {6528, 1024, 1024}}, {3, 2336, {1000, 520, 77}}, {2, 2304, {300, 1024, 0}}};
    const int kRows = 16;
    bool all_ok = true;
    for (const Case& c : cases) {
        const int K = c.K, nb = K / 32;
        const int64_t qs_rb = K, d_rb = align_up(nb * 2, 4);
        PackedWeight pw[3];
        const PackedWeight* ws[3];
        block_q8_1* xq[3];
        float *y0[3], *y1[3];
        std::vector<void*> bufs;
        for (int i = 0; i < c.n; ++i) {
            const int M = c.M[i];
            std::vector<int8_t> hq(static_cast<size_t>(M) * qs_rb);
            std::vector<half> hd(static_cast<size_t>(M) * d_rb / 2);
            std::vector<float> hx(kRows * K);
            for (auto& v : hq) v = static_cast<int8_t>(dq(rg));
            for (auto& v : hd) v = __float2half(0.02f * (du(rg) + 1.5f));
            for (auto& v : hx) v = du(rg);
            int8_t* d_q = dev_upload(hq);
            half* d_d = dev_upload(hd);
            float* d_x = dev_upload(hx);
            CUDA_CHECK(cudaMalloc(&xq[i], kRows * nb * sizeof(block_q8_1)));
            cuda::launch_quantize_q8_1(d_x, xq[i], K, kRows, 0);
            y0[i] = dev_upload(std::vector<float>(static_cast<size_t>(kRows) * M));
            y1[i] = dev_upload(std::vector<float>(static_cast<size_t>(kRows) * M));
            pw[i].type = QuantType::SOA_Q8_0;
            pw[i].K = K; pw[i].M = M; pw[i].E = 1;
            pw[i].qs = d_q; pw[i].scales = d_d;
            pw[i].qs_row_bytes = qs_rb; pw[i].d_row_bytes = d_rb;
            ws[i] = &pw[i];
            for (void* p : {(void*)d_q, (void*)d_d, (void*)d_x, (void*)xq[i], (void*)y0[i], (void*)y1[i]}) bufs.push_back(p);
        }
        for (int B : {1, 2, 3, 4, 8, 15, 16}) {
            bool ok = cuda::launch_linear_multi3(ws, xq, y0, c.n, B, 0);
            for (int i = 0; i < c.n; ++i) cuda::launch_linear(pw[i], nullptr, xq[i], y1[i], B, nullptr, nullptr, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            for (int i = 0; i < c.n; ++i) {
                const size_t n = static_cast<size_t>(B) * c.M[i];
                ok &= std::memcmp(dev_download(y0[i], n).data(), dev_download(y1[i], n).data(), n * 4) == 0;
            }
            if (!ok) printf("  mismatch n=%d K=%d M0=%d B=%d\n", c.n, K, c.M[0], B);
            all_ok &= ok;
        }
        for (void* p : bufs) cudaFree(p);
    }
    const bool refused = !cuda::launch_linear_multi3(nullptr, nullptr, nullptr, 3, 17, 0);
    printf("[Test launch_linear_multi3 B=1..16] bitwise vs 3 launch_linear=%d B=17 refused=%d %s\n", (int)all_ok,
           (int)refused, pass_fail(all_ok && refused));
}

// 2. Test SoA_NVFP4 GEMV accuracy + bandwidth
static void test_soa_nvfp4_gemv(std::mt19937& rng, std::uniform_real_distribution<float>& dist) {
    const int M = 2304, K = 2304;
    const int nb4 = K / 64;
    const int nb8 = K / 32;
    const int8_t fp4_tab[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    std::vector<block_nvfp4> h_w(M * nb4);
    std::vector<float> h_x(K);
    for (int k = 0; k < K; ++k) h_x[k] = dist(rng);
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < nb4; ++b) {
            for (int s = 0; s < 4; ++s) {
                h_w[m * nb4 + b].d[s] = static_cast<uint8_t>(0x30 + ((m + b + s) % 16));
            }
            for (int q = 0; q < 32; ++q) {
                h_w[m * nb4 + b].qs[q] = static_cast<uint8_t>((m * 17 + b * 5 + q * 11) & 0xFF);
            }
        }
    }
    // CPU ref matching exact nibble layout + quantized x_q8_1
    std::vector<float> h_x_q(K);
    for (int b = 0; b < nb8; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(h_x[b * 32 + i]));
        float dx = amax / 127.0f;
        float dx_f16 = host_fp16_to_fp32(f32_to_f16(dx));
        for (int i = 0; i < 32; ++i) {
            int q = (amax == 0.0f) ? 0 : static_cast<int>(std::round(h_x[b * 32 + i] / dx));
            h_x_q[b * 32 + i] = dx_f16 * static_cast<float>(q);
        }
    }
    std::vector<float> ref(M, 0.0f);
    for (int m = 0; m < M; ++m) {
        double sum = 0.0;
        for (int b = 0; b < nb4; ++b) {
            const auto& blk = h_w[m * nb4 + b];
            for (int s = 0; s < 4; ++s) {
                float d = host_ue4m3_half_to_fp32(blk.d[s]);
                for (int p = 0; p < 16; ++p) {
                    int byte_idx = s * 8 + (p & 3) + ((p & 4) ? 4 : 0);
                    uint8_t raw = blk.qs[byte_idx];
                    int nib = (p >= 8) ? (raw >> 4) : (raw & 0xF);
                    sum += d * fp4_tab[nib] * h_x_q[b * 64 + s * 16 + p];
                }
            }
        }
        ref[m] = static_cast<float>(sum);
    }

    void *d_raw = nullptr, *d_qs = nullptr, *d_sc = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    block_q8_1* d_xq = nullptr;
    CUDA_CHECK(cudaMalloc(&d_raw, h_w.size() * sizeof(block_nvfp4)));
    CUDA_CHECK(cudaMemcpy(d_raw, h_w.data(), h_w.size() * sizeof(block_nvfp4), cudaMemcpyHostToDevice));
    int64_t qs_rb = align_up(K / 2, 16);
    int64_t d_rb = align_up(K / 16, 4);
    CUDA_CHECK(cudaMalloc(&d_qs, M * qs_rb));
    CUDA_CHECK(cudaMalloc(&d_sc, M * d_rb));
    CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xq, nb8 * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice));

    cuda::launch_repack_nvfp4_to_soa(d_raw, d_qs, d_sc, M, K, qs_rb, d_rb, 0);
    cuda::launch_quantize_q8_1(d_x, d_xq, K, 1, 0);

    PackedWeight pw;
    pw.type = QuantType::SOA_NVFP4;
    pw.K = K; pw.M = M; pw.E = 1;
    pw.qs = d_qs; pw.scales = d_sc;
    pw.qs_row_bytes = qs_rb; pw.d_row_bytes = d_rb;
    cuda::launch_linear(pw, d_x, d_xq, d_y, 1, nullptr, nullptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got(M);
    CUDA_CHECK(cudaMemcpy(got.data(), d_y, M * sizeof(float), cudaMemcpyDeviceToHost));
    float err = max_abs_diff(ref, got);
    printf("[Test SoA_NVFP4 GEMV %dx%d] max_abs_diff = %.6e %s\n", M, K, err, pass_fail(err < 1e-2f));
    cudaFree(d_raw); cudaFree(d_qs); cudaFree(d_sc); cudaFree(d_x); cudaFree(d_y); cudaFree(d_xq);
}

// 3. Test Online RelPos + Dynamic Sink FlashAttention vs Naive CPU Attention
static void test_flash_attention_vs_cpu(std::mt19937& rng, std::uniform_real_distribution<float>& dist) {
    const int n_head = 24, n_head_kv = 8, head_dim = 128, n_rel = 16, n_extent = 1024;
    const int pos_q = 600, cache_len = 1024, n_swa = 512;
    const int kv_dim = n_head_kv * head_dim;
    std::mt19937 rng_kv(31337);  // quantized variants draw from their own stream: later tests keep their data
    for (KVCacheType kvt : kAllKV) for (bool is_swa : {true, false}) {
        std::mt19937& gen = kvt == KVCacheType::F16 ? rng : rng_kv;
        std::vector<float> Q(n_head * head_dim), R(n_head * n_rel), sinks(n_head), rel_bias(n_extent * n_rel);
        const int64_t row_b = kv_row_bytes(kvt, kv_dim);
        std::vector<uint8_t> K_h(cache_len * row_b), V_h(cache_len * row_b);
        for (auto& v : Q) v = dist(gen);
        for (auto& v : R) v = dist(gen);
        for (auto& v : sinks) v = dist(gen);
        for (auto& v : rel_bias) v = dist(gen);
        {
            std::vector<float> xk(kv_dim), xv(kv_dim);
            for (int r = 0; r < cache_len; ++r) {
                for (int i = 0; i < kv_dim; ++i) { xk[i] = dist(gen); xv[i] = dist(gen); }
                host_kv_quant_row(kvt, xk.data(), kv_dim, K_h.data() + r * row_b);
                host_kv_quant_row(kvt, xv.data(), kv_dim, V_h.data() + r * row_b);
            }
        }
        auto kvf = [&](const std::vector<uint8_t>& c, int slot, int hk, int d) {
            return host_kv_dequant(kvt, c.data() + slot * row_b, kv_dim, hk * head_dim + d);
        };
        std::vector<float> ref(n_head * head_dim, 0.0f);
        const float scale = 1.0f / std::sqrt(float(head_dim));
        const int k0 = is_swa ? std::max(0, pos_q - n_swa + 1) : 0;
        for (int h = 0; h < n_head; ++h) {
            int hk = h / (n_head / n_head_kv);
            std::vector<double> scores;
            double mx = 0.0; // zero sink!
            for (int pk = k0; pk <= pos_q; ++pk) {
                int slot = is_swa ? (pk % cache_len) : pk;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += Q[h * head_dim + d] * scale * kvf(K_h, slot, hk, d);
                }
                int dst_pos = pos_q - pk;
                double rb = 0.0;
                if (dst_pos < n_extent) {
                    for (int r = 0; r < n_rel; ++r) rb += R[h * n_rel + r] * rel_bias[dst_pos * n_rel + r];
                }
                double s = dot + rb - sinks[h];
                scores.push_back(s);
                mx = std::max(mx, s);
            }
            double denom = std::exp(0.0 - mx);
            for (double s : scores) denom += std::exp(s - mx);
            for (size_t idx = 0; idx < scores.size(); ++idx) {
                int pk = k0 + static_cast<int>(idx);
                int slot = is_swa ? (pk % cache_len) : pk;
                double p = std::exp(scores[idx] - mx) / denom;
                for (int d = 0; d < head_dim; ++d) {
                    ref[h * head_dim + d] += static_cast<float>(p * kvf(V_h, slot, hk, d));
                }
            }
        }

        float *dQ, *dR, *dSinks, *dRB, *dOut, *dPartial;
        float2* dMeta;
        uint8_t *dK, *dV;
        int32_t* dPos;
        CUDA_CHECK(cudaMalloc(&dQ, Q.size() * 4));
        CUDA_CHECK(cudaMalloc(&dR, R.size() * 4));
        CUDA_CHECK(cudaMalloc(&dSinks, sinks.size() * 4));
        CUDA_CHECK(cudaMalloc(&dRB, rel_bias.size() * 4));
        CUDA_CHECK(cudaMalloc(&dOut, ref.size() * 4));
        CUDA_CHECK(cudaMalloc(&dPartial, 64 * n_head * head_dim * 4));
        CUDA_CHECK(cudaMalloc(&dMeta, 64 * n_head * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&dK, K_h.size()));
        CUDA_CHECK(cudaMalloc(&dV, V_h.size()));
        CUDA_CHECK(cudaMalloc(&dPos, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(dQ, Q.data(), Q.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dSinks, sinks.data(), sinks.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dRB, rel_bias.data(), rel_bias.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dK, K_h.data(), K_h.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dV, V_h.data(), V_h.size(), cudaMemcpyHostToDevice));
        int32_t pq = pos_q;
        CUDA_CHECK(cudaMemcpy(dPos, &pq, 4, cudaMemcpyHostToDevice));

        cuda::launch_inkling2_flash_attn(dQ, dR, dSinks, dK, dV, dRB, dOut, dPartial, dMeta,
                                         dPos, 1, pos_q + 1, cache_len, is_swa, n_swa,
                                         n_head, n_head_kv, head_dim, n_rel, n_extent, 0, kvt);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got(ref.size());
        CUDA_CHECK(cudaMemcpy(got.data(), dOut, got.size() * 4, cudaMemcpyDeviceToHost));
        float err = max_abs_diff(ref, got);
        printf("[Test FlashAttn kv=%s %s] max_abs_diff = %.6e %s\n", kv_cache_type_name(kvt), is_swa ? "SWA" : "Full", err,
               pass_fail(err < 1e-4f));
        cudaFree(dQ); cudaFree(dR); cudaFree(dSinks); cudaFree(dRB); cudaFree(dOut);
        cudaFree(dPartial); cudaFree(dMeta); cudaFree(dK); cudaFree(dV); cudaFree(dPos);
    }
}

// 3a. K/V row readers vs the host dequantization: INT8 halves are bitwise __float2half(q * d) (the old FP32
//     path), INT4 halves the correctly rounded q * scale + min, codes exact integers with the group's (scale, min).
static void test_kv_row_readers() {
    const int n = 1024, n_rows = 64;
    std::mt19937 rq(5150);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (KVCacheType kvt : {KVCacheType::INT8, KVCacheType::INT4}) {
        const int64_t row_b = kv_row_bytes(kvt, n);
        std::vector<uint8_t> h(n_rows * row_b);
        std::vector<float> x(n);
        for (int r = 0; r < n_rows; ++r) {
            // spread of magnitudes per row, incl. tiny groups whose FP16 scale is subnormal
            const float mag = std::ldexp(1.0f, (r % 24) - 18);
            for (auto& v : x) v = mag * nd(rq) + (kvt == KVCacheType::INT4 ? mag * 3.0f : 0.0f);
            host_kv_quant_row(kvt, x.data(), n, h.data() + r * row_b);
        }
        uint8_t* d = dev_upload(h);
        half* d8; float* dc; float2* dsm;
        CUDA_CHECK(cudaMalloc(&d8, n_rows * n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dc, n_rows * n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dsm, n_rows * (n / 16) * sizeof(float2)));
        if (kvt == KVCacheType::INT8) test_kv_readers<KVCacheType::INT8><<<64, 256>>>(d, n_rows, n, d8, dc, dsm);
        else test_kv_readers<KVCacheType::INT4><<<64, 256>>>(d, n_rows, n, d8, dc, dsm);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto h8 = dev_download(reinterpret_cast<uint16_t*>(d8), static_cast<size_t>(n_rows) * n);
        auto hc = dev_download(dc, static_cast<size_t>(n_rows) * n);
        auto hsm = dev_download(dsm, static_cast<size_t>(n_rows) * (n / 16));
        int bad8 = 0, badc = 0;
        for (int r = 0; r < n_rows; ++r) {
            const uint8_t* row = h.data() + r * row_b;
            const int64_t db = kv_data_bytes_per_row(kvt, n);
            for (int i = 0; i < n; ++i) {
                const float got = host_fp16_to_fp32(h8[r * n + i]);
                int code;
                float sc, mn;
                if (kvt == KVCacheType::INT8) {
                    code = reinterpret_cast<const int8_t*>(row)[i];
                    sc = __half2float(reinterpret_cast<const half*>(row + db)[i >> 5]);
                    mn = 0.0f;
                    const half want = __float2half(static_cast<float>(code) * sc); // host __float2half: round to nearest even
                    bad8 += std::memcmp(&h8[r * n + i], &want, 2) != 0;
                } else {
                    code = (row[i >> 1] >> (4 * (i & 1))) & 0xF;
                    sc = __half2float(reinterpret_cast<const half*>(row + db)[2 * (i >> 5)]);
                    mn = __half2float(reinterpret_cast<const half*>(row + db)[2 * (i >> 5) + 1]);
                    // correctly rounded: no FP16 value is nearer to the exact q * scale + min
                    const double exact = static_cast<double>(code) * sc + mn;
                    const uint16_t g = h8[r * n + i];
                    const double e0 = std::fabs(got - exact);
                    for (int dlt : {-1, 1}) {
                        const uint16_t nb = static_cast<uint16_t>(g + dlt);
                        if ((nb & 0x7C00u) == 0x7C00u || ((g ^ nb) & 0x8000u)) continue;
                        if (std::fabs(host_fp16_to_fp32(nb) - exact) < e0) { ++bad8; break; }
                    }
                }
                const float2 gsm = hsm[r * (n / 16) + i / 16];
                badc += hc[r * n + i] != static_cast<float>(code) || gsm.x != sc || gsm.y != mn;
            }
        }
        printf("[Test KV readers kv=%s] kv_load8_h mismatches=%d kv_load16_codes mismatches=%d %s\n",
               kv_cache_type_name(kvt), bad8, badc, pass_fail(bad8 == 0 && badc == 0));
        cudaFree(d); cudaFree(d8); cudaFree(dc); cudaFree(dsm);
    }
}

// 3b. GQA-shared fused attention (split ticket combine + sigmoid gate + Q8_1) vs CPU, multi-token
static void test_gqa_shared_fused_attention(std::mt19937& rng, std::uniform_real_distribution<float>& dist) {
    const int n_head = 24, n_head_kv = 8, head_dim = 128, n_rel = 16, n_extent = 1024;
    const int cache_len = 2048, n_swa = 512, n_tok = 3;
    const int q_dim = n_head * head_dim;
    const int poss[n_tok] = {37, 600, 1500};
    const int kv_dim = n_head_kv * head_dim;
    std::mt19937 rng_kv(4711);
    for (KVCacheType kvt : kAllKV) for (bool is_swa : {true, false}) {
        std::mt19937& gen = kvt == KVCacheType::F16 ? rng : rng_kv;
        for (int n_splits : {1, 4, 16}) for (bool share : {false, true}) {
            std::vector<float> Q(n_tok * q_dim), R(n_tok * n_head * n_rel), sinks(n_tok * n_head), rel_bias(n_extent * n_rel), gate(n_tok * q_dim);
            const int64_t row_b = kv_row_bytes(kvt, kv_dim);
            std::vector<uint8_t> K_h(cache_len * row_b), V_h(cache_len * row_b);
            for (auto& v : Q) v = dist(gen);
            for (auto& v : R) v = dist(gen);
            for (auto& v : sinks) v = dist(gen);
            for (auto& v : rel_bias) v = dist(gen);
            for (auto& v : gate) v = 2.0f * dist(gen);
            {
                std::vector<float> xk(kv_dim), xv(kv_dim);
                for (int r = 0; r < cache_len; ++r) {
                    for (int i = 0; i < kv_dim; ++i) { xk[i] = dist(gen); xv[i] = dist(gen); }
                    host_kv_quant_row(kvt, xk.data(), kv_dim, K_h.data() + r * row_b);
                    host_kv_quant_row(kvt, xv.data(), kv_dim, V_h.data() + r * row_b);
                }
            }
            // dequantize once: the CPU reference below reads every row many times
            std::vector<float> Kf(static_cast<size_t>(cache_len) * kv_dim), Vf(Kf.size());
            for (int r = 0; r < cache_len; ++r) {
                for (int i = 0; i < kv_dim; ++i) {
                    Kf[static_cast<size_t>(r) * kv_dim + i] = host_kv_dequant(kvt, K_h.data() + r * row_b, kv_dim, i);
                    Vf[static_cast<size_t>(r) * kv_dim + i] = host_kv_dequant(kvt, V_h.data() + r * row_b, kv_dim, i);
                }
            }
            std::vector<float> ref(n_tok * q_dim, 0.0f);
            const float scale = 1.0f / std::sqrt(float(head_dim));
            for (int t = 0; t < n_tok; ++t) {
                const int pos_q = poss[t];
                const int k0 = is_swa ? std::max(0, pos_q - n_swa + 1) : 0;
                for (int h = 0; h < n_head; ++h) {
                    int hk = h / (n_head / n_head_kv);
                    std::vector<double> scores;
                    double mx = 0.0;
                    for (int pk = k0; pk <= pos_q; ++pk) {
                        int slot = is_swa ? (pk % cache_len) : pk;
                        double dot = 0.0;
                        for (int d = 0; d < head_dim; ++d)
                            dot += Q[t * q_dim + h * head_dim + d] * scale * Kf[(slot * n_head_kv + hk) * head_dim + d];
                        int dd = pos_q - pk;
                        double rb = 0.0;
                        if (dd < n_extent) for (int r = 0; r < n_rel; ++r) rb += R[(t * n_head + h) * n_rel + r] * rel_bias[dd * n_rel + r];
                        double sc = dot + rb - sinks[t * n_head + h];
                        scores.push_back(sc);
                        mx = std::max(mx, sc);
                    }
                    double denom = std::exp(0.0 - mx);
                    for (double sc : scores) denom += std::exp(sc - mx);
                    for (size_t idx = 0; idx < scores.size(); ++idx) {
                        int pk = k0 + static_cast<int>(idx);
                        int slot = is_swa ? (pk % cache_len) : pk;
                        double p = std::exp(scores[idx] - mx) / denom;
                        for (int d = 0; d < head_dim; ++d)
                            ref[t * q_dim + h * head_dim + d] += static_cast<float>(p * Vf[(slot * n_head_kv + hk) * head_dim + d]);
                    }
                }
            }
            for (size_t i = 0; i < ref.size(); ++i) ref[i] *= 1.0f / (1.0f + std::exp(-gate[i]));

            float *dQ, *dR, *dS, *dRB, *dG, *dOut, *dPart;
            float2* dMeta;
            unsigned int* dCnt;
            block_q8_1* dQ8;
            uint8_t *dK, *dV;
            int32_t* dPos;
            CUDA_CHECK(cudaMalloc(&dQ, Q.size() * 4));
            CUDA_CHECK(cudaMalloc(&dR, R.size() * 4));
            CUDA_CHECK(cudaMalloc(&dS, sinks.size() * 4));
            CUDA_CHECK(cudaMalloc(&dRB, rel_bias.size() * 4));
            CUDA_CHECK(cudaMalloc(&dG, gate.size() * 4));
            CUDA_CHECK(cudaMalloc(&dOut, ref.size() * 4));
            CUDA_CHECK(cudaMalloc(&dQ8, n_tok * (q_dim / 32) * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&dPart, (size_t)n_tok * n_head * n_splits * head_dim * 4));
            CUDA_CHECK(cudaMalloc(&dMeta, (size_t)n_tok * n_head * n_splits * sizeof(float2)));
            CUDA_CHECK(cudaMalloc(&dCnt, n_tok * n_head * sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(dCnt, 0, n_tok * n_head * sizeof(unsigned int)));
            CUDA_CHECK(cudaMalloc(&dK, K_h.size()));
            CUDA_CHECK(cudaMalloc(&dV, V_h.size()));
            CUDA_CHECK(cudaMalloc(&dPos, n_tok * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(dQ, Q.data(), Q.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dS, sinks.data(), sinks.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dRB, rel_bias.data(), rel_bias.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dG, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dK, K_h.data(), K_h.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dV, V_h.data(), V_h.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dPos, poss, n_tok * 4, cudaMemcpyHostToDevice));
            // Run twice: the second launch checks the ticket counter re-arms itself.
            for (int rep = 0; rep < 2; ++rep) {
                cuda::launch_attn_gqa_gated(dQ, dR, dS, dK, dV, dRB, dG, q_dim, dOut, dQ8, dPart, dMeta, dCnt,
                                            dPos, n_tok, n_splits, share, cache_len, is_swa, n_swa, n_head, n_head_kv, n_extent, 0,
                                            cuda::AttnSplitPolicy{}, nullptr, 0, kvt);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got(ref.size());
            CUDA_CHECK(cudaMemcpy(got.data(), dOut, got.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<block_q8_1> q8(n_tok * (q_dim / 32));
            CUDA_CHECK(cudaMemcpy(q8.data(), dQ8, q8.size() * sizeof(block_q8_1), cudaMemcpyDeviceToHost));
            float qerr = 0.0f;
            for (size_t b = 0; b < q8.size(); ++b) {
                float d = host_fp16_to_fp32(*reinterpret_cast<uint16_t*>(&q8[b].ds));
                for (int i = 0; i < 32; ++i) qerr = std::max(qerr, std::fabs(d * q8[b].qs[i] - got[b * 32 + i]));
            }
            float err = max_abs_diff(ref, got);
            bool ok = err < 1e-4f && qerr < 1e-2f;
            printf("[Test AttnGQA kv=%s %s share=%d splits=%d tok=%d] max_abs_diff = %.6e q8_err = %.3e %s\n",
                   kv_cache_type_name(kvt), is_swa ? "SWA" : "Full", (int)share, n_splits, n_tok, err, qerr, pass_fail(ok));
            cudaFree(dQ); cudaFree(dR); cudaFree(dS); cudaFree(dRB); cudaFree(dG); cudaFree(dOut); cudaFree(dQ8);
            cudaFree(dPart); cudaFree(dMeta); cudaFree(dCnt); cudaFree(dK); cudaFree(dV); cudaFree(dPos);
        }
    }
}

// Tiled prefill attention vs k_attn_gqa (share_kv, 1 split) at chunk offsets 0 / 700 / 1200 (SWA ring wrap)
static void test_tiled_prefill_attention() {
    const int n_head = 24, n_head_kv = 8, hd = 128, n_rel = 16, n_swa = 1024, n_extent = 1024;
    const int q_dim = n_head * hd;
    const int Bmax = 512;
    std::mt19937 ra(77);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (KVCacheType kvt : kAllKV) for (bool is_swa : {true, false}) {
        const int cache_len = is_swa ? n_swa + Bmax : 4096;
        const int kv_dim = n_head_kv * hd;
        const int64_t row_b = kv_row_bytes(kvt, kv_dim);
        std::vector<uint8_t> Kh(static_cast<size_t>(cache_len) * row_b), Vh(Kh.size());
        {
            std::vector<float> xk(kv_dim), xv(kv_dim);
            for (int r = 0; r < cache_len; ++r) {
                for (int i = 0; i < kv_dim; ++i) { xk[i] = nd(ra); xv[i] = nd(ra); }
                host_kv_quant_row(kvt, xk.data(), kv_dim, Kh.data() + r * row_b);
                host_kv_quant_row(kvt, xv.data(), kv_dim, Vh.data() + r * row_b);
            }
        }
        std::vector<float> Q(static_cast<size_t>(Bmax) * q_dim), R(static_cast<size_t>(Bmax) * n_head * n_rel),
            sinks(static_cast<size_t>(Bmax) * n_head), rel_bias(static_cast<size_t>(n_extent) * n_rel), gate(Q.size());
        for (auto& v : Q) v = 2.5f * nd(ra);   // |score| up to ~30: stresses the FP16 split of Q
        for (auto& v : R) v = nd(ra);
        for (auto& v : sinks) v = nd(ra);
        for (auto& v : rel_bias) v = nd(ra);
        for (auto& v : gate) v = 2.0f * nd(ra);
        float* dQ = dev_upload(Q); float* dR = dev_upload(R); float* dS = dev_upload(sinks);
        float* dRB = dev_upload(rel_bias); float* dG = dev_upload(gate);
        uint8_t* dK = dev_upload(Kh);
        uint8_t* dV = dev_upload(Vh);
        float *dO1 = nullptr, *dO2 = nullptr;
        CUDA_CHECK(cudaMalloc(&dO1, Q.size() * 4));
        CUDA_CHECK(cudaMalloc(&dO2, Q.size() * 4));
        int32_t* dPos = nullptr;
        CUDA_CHECK(cudaMalloc(&dPos, Bmax * sizeof(int32_t)));
        for (int cur : {0, 700, 1200}) {
            for (int B : {17, 64, 512}) {
                cuda::launch_fill_iota(dPos, cur, B, nullptr);
                cuda::launch_attn_gqa_gated(dQ, dR, dS, dK, dV, dRB, dG, q_dim, dO1, nullptr, nullptr, nullptr, nullptr,
                                            dPos, B, 1, true, cache_len, is_swa, n_swa, n_head, n_head_kv, n_extent, nullptr,
                                            cuda::AttnSplitPolicy{}, nullptr, 0, kvt);
                const bool ok_launch = cuda::launch_attn_prefill_tiled(dQ, dR, dS, dK, dV, dRB, dG, q_dim, dO2, nullptr, dPos, B,
                                                                       cache_len, is_swa, n_swa, n_head, n_head_kv, n_extent, nullptr, kvt);
                CUDA_CHECK(cudaDeviceSynchronize());
                auto a = dev_download(dO1, static_cast<size_t>(B) * q_dim);
                auto b = dev_download(dO2, static_cast<size_t>(B) * q_dim);
                double dot = 0, na = 0, nb = 0;
                for (size_t i = 0; i < a.size(); ++i) { dot += double(a[i]) * b[i]; na += double(a[i]) * a[i]; nb += double(b[i]) * b[i]; }
                const double cosv = dot / std::sqrt(na * nb + 1e-30);
                const float err = max_abs_diff(a, b);
                double us_ref = 0, us_new = 0;
                if (B == 512) {
                    cudaEvent_t e0, e1;
                    cudaEventCreate(&e0); cudaEventCreate(&e1);
                    for (int which = 0; which < 2; ++which) {
                        cudaEventRecord(e0);
                        for (int it = 0; it < 10; ++it) {
                            if (which == 0)
                                cuda::launch_attn_gqa_gated(dQ, dR, dS, dK, dV, dRB, dG, q_dim, dO1, nullptr, nullptr, nullptr, nullptr,
                                                            dPos, B, 1, true, cache_len, is_swa, n_swa, n_head, n_head_kv, n_extent, nullptr,
                                                            cuda::AttnSplitPolicy{}, nullptr, 0, kvt);
                            else
                                cuda::launch_attn_prefill_tiled(dQ, dR, dS, dK, dV, dRB, dG, q_dim, dO2, nullptr, dPos, B, cache_len,
                                                                is_swa, n_swa, n_head, n_head_kv, n_extent, nullptr, kvt);
                        }
                        cudaEventRecord(e1);
                        cudaEventSynchronize(e1);
                        float ms = 0;
                        cudaEventElapsedTime(&ms, e0, e1);
                        (which == 0 ? us_ref : us_new) = 100.0 * ms;
                    }
                    cudaEventDestroy(e0); cudaEventDestroy(e1);
                }
                // Quantized caches: k_attn_gqa dequantizes in FP32, the tile loader rounds the dequantized value to FP16.
                const bool f16 = kvt == KVCacheType::F16;
                printf("[Test AttnPrefillTiled kv=%s %s cur=%d B=%d] max_abs=%.3e cos=%.8f", kv_cache_type_name(kvt),
                       is_swa ? "SWA" : "Full", cur, B, err, cosv);
                if (B == 512) printf(" gqa=%.1fus tiled=%.1fus", us_ref, us_new);
                printf(" %s\n", pass_fail(ok_launch && (f16 ? (err < 2e-3f && cosv > 0.99999) : (err < 2e-2f && cosv > 0.9999))));
            }
        }
        for (void* p : std::initializer_list<void*>{dQ, dR, dS, dRB, dG, dK, dV, dO1, dO2, dPos}) cudaFree(p);
    }
}

// 4. Test Fused MoE Router + GateUpSITU + DownReduceConvAdd + Benchmark vs active bytes
static void test_fused_moe(std::mt19937& rng, std::uniform_real_distribution<float>& dist) {
    const int n_embd = 2304, n_ff = 1152, n_expert = 128, top_k = 8, n_conv = 4;
    const int nb_in = n_embd / 32, nb_ff = n_ff / 32;
    const float beta = 4.0f, lbeta = 25.0f, w_scale = 8.0f;

    std::vector<float> h_x(n_embd), h_inp(n_embd), h_router(n_expert * n_embd), h_bias(n_expert);
    std::vector<float> h_cw(n_embd * n_conv), h_cstate(n_embd * (n_conv - 1));
    for (auto& v : h_x) v = 0.1f * dist(rng);
    for (auto& v : h_inp) v = dist(rng);
    for (auto& v : h_router) v = 0.05f * dist(rng);
    for (auto& v : h_bias) v = 0.1f * dist(rng);
    for (auto& v : h_cw) v = 0.2f * dist(rng);
    for (auto& v : h_cstate) v = 0.2f * dist(rng);

    // NVFP4 gate_up [n_expert, 2*n_ff, n_embd] and down [n_expert, n_embd, n_ff]
    const int nb4_embd = n_embd / 64, nb4_ff = n_ff / 64;
    std::vector<block_nvfp4> h_gu(n_expert * 2 * n_ff * nb4_embd);
    std::vector<block_nvfp4> h_dn(n_expert * n_embd * nb4_ff);
    std::vector<float> h_gu_sc(n_expert, 0.5f), h_dn_sc(n_expert, 0.5f);
    for (size_t i = 0; i < h_gu.size(); ++i) {
        for (int s = 0; s < 4; ++s) h_gu[i].d[s] = 0x38;
        for (int q = 0; q < 32; ++q) h_gu[i].qs[q] = static_cast<uint8_t>((i * 7 + q * 13) & 0xFF);
    }
    for (size_t i = 0; i < h_dn.size(); ++i) {
        for (int s = 0; s < 4; ++s) h_dn[i].d[s] = 0x38;
        for (int q = 0; q < 32; ++q) h_dn[i].qs[q] = static_cast<uint8_t>((i * 11 + q * 5) & 0xFF);
    }

    // Upload & repack
    float *d_x, *d_inp, *d_router, *d_bias, *d_cw, *d_cstate, *d_out, *d_tw, *d_gu_sc, *d_dn_sc;
    int32_t* d_tids;
    block_q8_1 *d_xq, *d_mq;
    CUDA_CHECK(cudaMalloc(&d_x, n_embd * 4));
    CUDA_CHECK(cudaMalloc(&d_inp, n_embd * 4));
    CUDA_CHECK(cudaMalloc(&d_router, h_router.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_bias, n_expert * 4));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_cstate, h_cstate.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_out, n_embd * 4));
    CUDA_CHECK(cudaMalloc(&d_tw, top_k * 4));
    CUDA_CHECK(cudaMalloc(&d_tids, top_k * 4));
    CUDA_CHECK(cudaMalloc(&d_gu_sc, n_expert * 4));
    CUDA_CHECK(cudaMalloc(&d_dn_sc, n_expert * 4));
    CUDA_CHECK(cudaMalloc(&d_xq, nb_in * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMalloc(&d_mq, top_k * nb_ff * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), n_embd * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inp, h_inp.data(), n_embd * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_router, h_router.data(), h_router.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), n_expert * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cstate, h_cstate.data(), h_cstate.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gu_sc, h_gu_sc.data(), n_expert * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dn_sc, h_dn_sc.data(), n_expert * 4, cudaMemcpyHostToDevice));

    auto repack_3d_nvfp4 = [&](const std::vector<block_nvfp4>& src, int M, int K, float* sc_ptr) {
        PackedWeight pw;
        pw.type = QuantType::SOA_NVFP4;
        pw.K = K; pw.M = M; pw.E = n_expert;
        pw.qs_row_bytes = align_up(K / 2, 16);
        pw.d_row_bytes = align_up(K / 16, 4);
        pw.qs_slice_bytes = pw.qs_row_bytes * M;
        pw.d_slice_bytes = pw.d_row_bytes * M;
        pw.expert_scales = sc_ptr;
        CUDA_CHECK(cudaMalloc(&pw.qs, pw.qs_slice_bytes * n_expert));
        CUDA_CHECK(cudaMalloc(&pw.scales, pw.d_slice_bytes * n_expert));
        void* stg;
        size_t sl_raw = static_cast<size_t>(M) * (K / 64) * sizeof(block_nvfp4);
        CUDA_CHECK(cudaMalloc(&stg, sl_raw));
        for (int e = 0; e < n_expert; ++e) {
            CUDA_CHECK(cudaMemcpy(stg, reinterpret_cast<const uint8_t*>(src.data()) + e * sl_raw, sl_raw, cudaMemcpyHostToDevice));
            cuda::launch_repack_nvfp4_to_soa(
                stg,
                reinterpret_cast<uint8_t*>(pw.qs) + e * pw.qs_slice_bytes,
                reinterpret_cast<uint8_t*>(pw.scales) + e * pw.d_slice_bytes,
                M, K, pw.qs_row_bytes, pw.d_row_bytes, 0);
        }
        cudaFree(stg);
        return pw;
    };
    PackedWeight pw_gu = repack_3d_nvfp4(h_gu, 2 * n_ff, n_embd, d_gu_sc);
    PackedWeight pw_dn = repack_3d_nvfp4(h_dn, n_embd, n_ff, d_dn_sc);
    PackedWeight pw_router;
    pw_router.type = QuantType::F32; pw_router.K = n_embd; pw_router.M = n_expert; pw_router.data = d_router;

    float* d_scratch_batch;
    CUDA_CHECK(cudaMalloc(&d_scratch_batch, 256 * 1024 * sizeof(float)));

    cuda::launch_quantize_q8_1(d_x, d_xq, n_embd, 1, 0);
    cuda::launch_moe_router_topk(pw_router, d_bias, d_x, d_tids, d_tw, n_embd, n_expert, top_k, 1, w_scale, 0, d_scratch_batch);
    cuda::launch_moe_ffn_fused_decode(pw_gu, pw_dn, {}, {}, d_xq, d_tids, d_tw,
                                      d_cw, d_cstate, d_inp, d_out, d_mq, d_scratch_batch,
                                      n_embd, n_ff, top_k, n_conv, beta, lbeta, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Compare against batch fallback (first restore cstate)
    CUDA_CHECK(cudaMemcpy(d_cstate, h_cstate.data(), h_cstate.size() * 4, cudaMemcpyHostToDevice));
    std::vector<float> got_fused(n_embd);
    CUDA_CHECK(cudaMemcpy(got_fused.data(), d_out, n_embd * 4, cudaMemcpyDeviceToHost));

    cuda::launch_moe_ffn_batch(pw_gu, pw_dn, {}, {}, d_x, d_xq, d_tids, d_tw,
                               d_cw, d_cstate, d_inp, d_out, d_scratch_batch, d_mq,
                               n_embd, n_ff, top_k, 1, n_conv, beta, lbeta, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got_batch(n_embd);
    CUDA_CHECK(cudaMemcpy(got_batch.data(), d_out, n_embd * 4, cudaMemcpyDeviceToHost));
    float moe_err = max_abs_diff(got_fused, got_batch);
    printf("[Test Fused MoE vs Batch] max_abs_diff = %.6e %s\n", moe_err, pass_fail(moe_err < 1e-3f));

    // Token-batched decode MoE (verify path) vs batch reference, 3 tokens incl. router top-k fusion
    {
        const int T = 3;
        std::vector<float> hx(T * n_embd), hinp(T * n_embd);
        for (auto& v : hx) v = 0.1f * dist(rng);
        for (auto& v : hinp) v = dist(rng);
        float *dx3, *dinp3, *dout3, *dtw3, *dexp;
        int32_t* dids3;
        block_q8_1 *dxq3, *dmq3;
        unsigned int *dcnt_r, *dcnt_m;
        CUDA_CHECK(cudaMalloc(&dx3, T * n_embd * 4));
        CUDA_CHECK(cudaMalloc(&dinp3, T * n_embd * 4));
        CUDA_CHECK(cudaMalloc(&dout3, T * n_embd * 4));
        CUDA_CHECK(cudaMalloc(&dtw3, T * top_k * 4));
        CUDA_CHECK(cudaMalloc(&dids3, T * top_k * 4));
        CUDA_CHECK(cudaMalloc(&dexp, T * top_k * (n_embd + n_ff) * 4));
        CUDA_CHECK(cudaMalloc(&dxq3, T * nb_in * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&dmq3, T * top_k * nb_ff * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&dcnt_r, T * 4));
        const int n_cnt_m = cuda::moe_decode_counter_count(n_embd, n_ff, top_k, 16);
        CUDA_CHECK(cudaMalloc(&dcnt_m, n_cnt_m * 4));
        CUDA_CHECK(cudaMemset(dcnt_r, 0, T * 4));
        CUDA_CHECK(cudaMemset(dcnt_m, 0, n_cnt_m * 4));
        CUDA_CHECK(cudaMemcpy(dx3, hx.data(), T * n_embd * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dinp3, hinp.data(), T * n_embd * 4, cudaMemcpyHostToDevice));
        cuda::launch_quantize_q8_1(dx3, dxq3, n_embd, T, 0);
        // reference top-k (unfused) then fused router must agree
        cuda::launch_moe_router_topk(pw_router, d_bias, dx3, dids3, dtw3, n_embd, n_expert, top_k, T, w_scale, 0, d_scratch_batch);
        std::vector<int32_t> ids_ref(T * top_k), ids_f(T * top_k);
        std::vector<float> tw_ref(T * top_k), tw_f(T * top_k);
        CUDA_CHECK(cudaMemcpy(ids_ref.data(), dids3, T * top_k * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(tw_ref.data(), dtw3, T * top_k * 4, cudaMemcpyDeviceToHost));
        for (int rep = 0; rep < 2; ++rep)
            cuda::launch_moe_router_topk(pw_router, d_bias, dx3, dids3, dtw3, n_embd, n_expert, top_k, T, w_scale, 0, d_scratch_batch, dcnt_r);
        CUDA_CHECK(cudaMemcpy(ids_f.data(), dids3, T * top_k * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(tw_f.data(), dtw3, T * top_k * 4, cudaMemcpyDeviceToHost));
        float tw_err = max_abs_diff(tw_ref, tw_f);
        bool ids_ok = ids_ref == ids_f;
        printf("[Test Router TopK fused vs split] ids_match=%d max_w_diff=%.3e %s\n", (int)ids_ok, tw_err,
               pass_fail(ids_ok && tw_err < 1e-6f));

        CUDA_CHECK(cudaMemcpy(d_cstate, h_cstate.data(), h_cstate.size() * 4, cudaMemcpyHostToDevice));
        block_q8_1* dmq_big; // batch path packs [T*top_k, nb_embd] inputs into its q8 scratch
        CUDA_CHECK(cudaMalloc(&dmq_big, T * top_k * nb_in * sizeof(block_q8_1)));
        cuda::launch_moe_ffn_batch(pw_gu, pw_dn, {}, {}, dx3, dxq3, dids3, dtw3,
                                   d_cw, d_cstate, dinp3, dout3, d_scratch_batch, dmq_big,
                                   n_embd, n_ff, top_k, T, n_conv, beta, lbeta, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> ref3(T * n_embd), st_ref(h_cstate.size());
        CUDA_CHECK(cudaMemcpy(ref3.data(), dout3, ref3.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(st_ref.data(), d_cstate, st_ref.size() * 4, cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(d_cstate, h_cstate.data(), h_cstate.size() * 4, cudaMemcpyHostToDevice));
        cuda::launch_moe_ffn_decode_tokens(pw_gu, pw_dn, dxq3, dids3, dtw3, d_cw, d_cstate, dinp3, dout3,
                                           dmq3, dexp, dcnt_m, n_embd, n_ff, top_k, T, n_conv, beta, lbeta, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got3(T * n_embd), st_got(h_cstate.size());
        CUDA_CHECK(cudaMemcpy(got3.data(), dout3, got3.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(st_got.data(), d_cstate, st_got.size() * 4, cudaMemcpyDeviceToHost));
        float e3 = max_abs_diff(ref3, got3), es = max_abs_diff(st_ref, st_got);
        printf("[Test MoE decode-tokens T=%d vs Batch] out_diff=%.3e state_diff=%.3e %s\n", T, e3, es,
               pass_fail(e3 < 1e-3f && es < 1e-3f));

        // Batch invariance: token 1 alone must be bitwise equal to token 1 inside the T=3 batch
        // (conv state primed with what token 0 left behind).
        std::vector<float> st_after0(h_cstate.size());
        CUDA_CHECK(cudaMemcpy(d_cstate, h_cstate.data(), h_cstate.size() * 4, cudaMemcpyHostToDevice));
        cuda::launch_moe_ffn_decode_tokens(pw_gu, pw_dn, dxq3, dids3, dtw3, d_cw, d_cstate, dinp3, dout3,
                                           dmq3, dexp, dcnt_m, n_embd, n_ff, top_k, 1, n_conv, beta, lbeta, 0);
        cuda::launch_moe_ffn_decode_tokens(pw_gu, pw_dn, dxq3 + nb_in, dids3 + top_k, dtw3 + top_k, d_cw, d_cstate,
                                           dinp3 + n_embd, dout3 + n_embd,
                                           dmq3, dexp, dcnt_m, n_embd, n_ff, top_k, 1, n_conv, beta, lbeta, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got_t1(n_embd);
        CUDA_CHECK(cudaMemcpy(got_t1.data(), dout3 + n_embd, n_embd * 4, cudaMemcpyDeviceToHost));
        bool bitwise = std::memcmp(got_t1.data(), got3.data() + n_embd, n_embd * 4) == 0;
        printf("[Test MoE decode-tokens batch invariance] bitwise=%d %s\n", (int)bitwise, pass_fail(bitwise));
        // Expert-deduplicated verify kernels must be bitwise equal to the per-token kernels.
        {
            // make token 2 share all experts with token 0 (same input) to exercise multi-token experts
            std::vector<float> hx2 = hx;
            std::copy(hx.begin(), hx.begin() + n_embd, hx2.begin() + 2 * n_embd);
            CUDA_CHECK(cudaMemcpy(dx3, hx2.data(), T * n_embd * 4, cudaMemcpyHostToDevice));
            cuda::launch_quantize_q8_1(dx3, dxq3, n_embd, T, 0);
            cuda::launch_moe_router_topk(pw_router, d_bias, dx3, dids3, dtw3, n_embd, n_expert, top_k, T, w_scale, 0, d_scratch_batch, dcnt_r);
            int32_t* dtable;
            CUDA_CHECK(cudaMalloc(&dtable, cuda::moe_route_table_ints() * sizeof(int32_t)));
            std::vector<float> o_ref(T * n_embd), o_dd(T * n_embd), s_ref(h_cstate.size()), s_dd(h_cstate.size());
            CUDA_CHECK(cudaMemcpy(d_cstate, h_cstate.data(), h_cstate.size() * 4, cudaMemcpyHostToDevice));
            cuda::launch_moe_ffn_decode_tokens(pw_gu, pw_dn, dxq3, dids3, dtw3, d_cw, d_cstate, dinp3, dout3,
                                               dmq3, dexp, dcnt_m, n_embd, n_ff, top_k, T, n_conv, beta, lbeta, 0);
            CUDA_CHECK(cudaMemcpy(o_ref.data(), dout3, o_ref.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(s_ref.data(), d_cstate, s_ref.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(d_cstate, h_cstate.data(), h_cstate.size() * 4, cudaMemcpyHostToDevice));
            for (int rep = 0; rep < 2; ++rep) {
                if (rep == 1) CUDA_CHECK(cudaMemcpy(d_cstate, h_cstate.data(), h_cstate.size() * 4, cudaMemcpyHostToDevice));
                cuda::launch_moe_ffn_decode_tokens(pw_gu, pw_dn, dxq3, dids3, dtw3, d_cw, d_cstate, dinp3, dout3,
                                                   dmq3, dexp, dcnt_m, n_embd, n_ff, top_k, T, n_conv, beta, lbeta, 0,
                                                   nullptr, dtable);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(o_dd.data(), dout3, o_dd.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(s_dd.data(), d_cstate, s_dd.size() * 4, cudaMemcpyDeviceToHost));
            int n_u = 0;
            CUDA_CHECK(cudaMemcpy(&n_u, dtable, 4, cudaMemcpyDeviceToHost));
            const bool same = std::memcmp(o_ref.data(), o_dd.data(), o_ref.size() * 4) == 0 &&
                              std::memcmp(s_ref.data(), s_dd.data(), s_ref.size() * 4) == 0;
            printf("[Test MoE dedup verify vs per-token] unique_experts=%d/%d bitwise=%d %s\n", n_u, T * top_k, (int)same,
                   pass_fail(same));
            cudaFree(dtable);
        }
        // Grouped tensor-core prefill MoE vs batch reference (T=40 > 16)
        {
            const int TG = 40;
            std::vector<float> gx(TG * n_embd), ginp(TG * n_embd);
            for (auto& v : gx) v = 0.1f * dist(rng);
            for (auto& v : ginp) v = dist(rng);
            float *gdx, *gdinp, *gdout, *gdtw, *gscr;
            int32_t* gids;
            block_q8_1 *gxq, *gmq;
            void* gws;
            CUDA_CHECK(cudaMalloc(&gdx, TG * n_embd * 4));
            CUDA_CHECK(cudaMalloc(&gdinp, TG * n_embd * 4));
            CUDA_CHECK(cudaMalloc(&gdout, TG * n_embd * 4));
            CUDA_CHECK(cudaMalloc(&gdtw, TG * top_k * 4));
            CUDA_CHECK(cudaMalloc(&gids, TG * top_k * 4));
            CUDA_CHECK(cudaMalloc(&gxq, TG * nb_in * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&gmq, TG * top_k * nb_in * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&gscr, (size_t)TG * top_k * (3 * n_ff + n_embd) * 4 + TG * n_embd * 4));
            CUDA_CHECK(cudaMalloc(&gws, cuda::moe_grouped_scratch_bytes(TG, top_k, n_embd, n_ff, n_expert)));
            CUDA_CHECK(cudaMemcpy(gdx, gx.data(), TG * n_embd * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(gdinp, ginp.data(), TG * n_embd * 4, cudaMemcpyHostToDevice));
            cuda::launch_quantize_q8_1(gdx, gxq, n_embd, TG, 0);
            cuda::launch_moe_router_topk(pw_router, d_bias, gdx, gids, gdtw, n_embd, n_expert, top_k, TG, w_scale, 0, d_scratch_batch);
            CUDA_CHECK(cudaMemcpy(d_cstate, h_cstate.data(), h_cstate.size() * 4, cudaMemcpyHostToDevice));
            cuda::launch_moe_ffn_batch(pw_gu, pw_dn, {}, {}, gdx, gxq, gids, gdtw, d_cw, d_cstate, gdinp, gdout,
                                       gscr, gmq, n_embd, n_ff, top_k, TG, n_conv, beta, lbeta, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> gref(TG * n_embd), gst_ref(h_cstate.size());
            CUDA_CHECK(cudaMemcpy(gref.data(), gdout, gref.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(gst_ref.data(), d_cstate, gst_ref.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<float> g32;
            for (bool fp32 : {true, false}) {
                CUDA_CHECK(cudaMemcpy(d_cstate, h_cstate.data(), h_cstate.size() * 4, cudaMemcpyHostToDevice));
                cuda::launch_moe_ffn_grouped(pw_gu, pw_dn, gdx, gids, gdtw, d_cw, d_cstate, gdinp, gdout, gws,
                                             n_embd, n_ff, n_expert, top_k, TG, n_conv, beta, lbeta, 0, fp32);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> ggot(TG * n_embd);
                CUDA_CHECK(cudaMemcpy(ggot.data(), gdout, ggot.size() * 4, cudaMemcpyDeviceToHost));
                // reference quantizes activations to Q8_1, grouped path uses FP16: compare relative to scale
                auto rel_l2 = [&](const std::vector<float>& a, const std::vector<float>& b) {
                    double num = 0, den = 0;
                    for (size_t i = 0; i < a.size(); ++i) {
                        const double dd = a[i] - b[i];
                        num += dd * dd;
                        den += (a[i] - ginp[i]) * (a[i] - ginp[i]);
                    }
                    return std::sqrt(num / (den + 1e-30));
                };
                const double rel = rel_l2(gref, ggot);
                if (fp32) {
                    g32 = ggot;
                    printf("[Test MoE grouped MMA fp32-accum T=%d vs Batch] rel_l2=%.3e max_abs=%.3e %s\n", TG, rel,
                           max_abs_diff(gref, ggot), pass_fail(rel < 2e-2));
                } else {
                    const double rel32 = rel_l2(g32, ggot);
                    printf("[Test MoE grouped MMA fp16-accum T=%d] vs Batch rel_l2=%.3e, vs fp32-accum rel_l2=%.3e %s\n", TG,
                           rel, rel32, pass_fail(rel < 2e-2 && rel32 < 2e-3));
                }
            }
            cudaFree(gdx); cudaFree(gdinp); cudaFree(gdout); cudaFree(gdtw); cudaFree(gids); cudaFree(gxq);
            cudaFree(gmq); cudaFree(gscr); cudaFree(gws);
        }
        cudaFree(dx3); cudaFree(dinp3); cudaFree(dout3); cudaFree(dtw3); cudaFree(dids3); cudaFree(dexp);
        cudaFree(dxq3); cudaFree(dmq3); cudaFree(dcnt_r); cudaFree(dcnt_m); cudaFree(dmq_big);
    }

    // Benchmark Fused MoE layer (Router + GateUpSITU + DownPerExpert + WeightedReduceConvAdd)
    for (int i = 0; i < 20; ++i) {
        cuda::launch_moe_router_topk(pw_router, d_bias, d_x, d_tids, d_tw, n_embd, n_expert, top_k, 1, w_scale, 0, d_scratch_batch);
        cuda::launch_moe_ffn_fused_decode(pw_gu, pw_dn, {}, {}, d_xq, d_tids, d_tw,
                                          d_cw, d_cstate, d_inp, d_out, d_mq, d_scratch_batch,
                                          n_embd, n_ff, top_k, n_conv, beta, lbeta, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < 200; ++i) {
        cuda::launch_moe_router_topk(pw_router, d_bias, d_x, d_tids, d_tw, n_embd, n_expert, top_k, 1, w_scale, 0, d_scratch_batch);
        cuda::launch_moe_ffn_fused_decode(pw_gu, pw_dn, {}, {}, d_xq, d_tids, d_tw,
                                          d_cw, d_cstate, d_inp, d_out, d_mq, d_scratch_batch,
                                          n_embd, n_ff, top_k, n_conv, beta, lbeta, 0);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    // Active bytes: router (1.18MB) + 8 experts * (2*1152*2304*0.5625 + 2304*1152*0.5625) = 37.01 MB
    double active_mb = (1.180 + 35.83);
    printf("[Bench Fused NVFP4 MoE] %.2f us/layer -> %.1f GB/s\n",
           ms * 1000.0 / 200.0, active_mb * 200.0 / ms);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_scratch_batch);
    cudaFree(pw_gu.qs); cudaFree(pw_gu.scales); cudaFree(pw_dn.qs); cudaFree(pw_dn.scales);
    cudaFree(d_x); cudaFree(d_inp); cudaFree(d_router); cudaFree(d_bias); cudaFree(d_cw);
    cudaFree(d_cstate); cudaFree(d_out); cudaFree(d_tw); cudaFree(d_tids);
    cudaFree(d_gu_sc); cudaFree(d_dn_sc); cudaFree(d_xq); cudaFree(d_mq);
}

__global__ void k_test_hash_bytes(uint8_t* p, size_t n, uint32_t seed, int lo, int span) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t h = static_cast<uint32_t>(i) * 0x9E3779B1u ^ seed;
        h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
        p[i] = static_cast<uint8_t>(lo + static_cast<int>(h % static_cast<uint32_t>(span)));
    }
}

__global__ void k_test_hash_half(half* p, size_t n, uint32_t seed, float lo, float span) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t h = static_cast<uint32_t>(i) * 0x85EBCA77u ^ seed;
        h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
        p[i] = __float2half(lo + span * static_cast<float>(h & 0xFFFFu) / 65536.0f);
    }
}

// 4a'. Single-sequence expert dedup (verify / packed prefill: k_moe_route_groups with G = 2 for 2 tokens, else 4)
//      == the same tokens launched one at a time without a route table, bit for bit on every dst row, the post-conv
//      state and every hist row. Routings: random, all tokens identical (an expert's 5..16 tokens split into
//      entries of <= 4), even tokens identical with odd ones random. Two back-to-back launches check that the
//      down tickets re-arm; post_conv_state == nullptr is the packed-prefill shape (hist rows only).
static void test_moe_verify_groups() {
    const int n_embd = 2304, n_ff = 1152, n_expert = 128, top_k = 8, n_conv = 4, TMAX = 16;
    const int nb_in = n_embd / 32, nb_ff = n_ff / 32;
    const float beta = 4.0f, lbeta = 25.0f;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> hx(TMAX * n_embd), hinp(TMAX * n_embd), hcw(n_embd * n_conv), hst0(n_embd * (n_conv - 1));
    std::vector<float> hesc(n_expert);
    for (auto& v : hx) v = 0.1f * dist(rng);
    for (auto& v : hinp) v = dist(rng);
    for (auto& v : hcw) v = 0.2f * dist(rng);
    for (auto& v : hst0) v = 0.2f * dist(rng);
    for (auto& v : hesc) v = 0.75f + 0.25f * dist(rng);
    float* dx = dev_upload(hx);
    float* dinp = dev_upload(hinp);
    float* dcw = dev_upload(hcw);
    float* desc = dev_upload(hesc);
    float *dst, *dout, *dhist, *dtw, *dexp;
    int32_t *dids, *dtable;
    block_q8_1 *dxq, *dmq;
    unsigned int* dcnt;
    const int n_cnt = cuda::moe_decode_counter_count(n_embd, n_ff, top_k, TMAX);
    CUDA_CHECK(cudaMalloc(&dst, hst0.size() * 4));
    CUDA_CHECK(cudaMalloc(&dout, TMAX * n_embd * 4));
    CUDA_CHECK(cudaMalloc(&dhist, TMAX * n_embd * 4));
    CUDA_CHECK(cudaMalloc(&dtw, TMAX * top_k * 4));
    CUDA_CHECK(cudaMalloc(&dids, TMAX * top_k * 4));
    CUDA_CHECK(cudaMalloc(&dexp, static_cast<size_t>(TMAX) * top_k * (n_embd + n_ff) * 4));
    CUDA_CHECK(cudaMalloc(&dtable, cuda::moe_route_table_ints() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dxq, TMAX * nb_in * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMalloc(&dmq, TMAX * top_k * nb_ff * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMalloc(&dcnt, n_cnt * 4));
    CUDA_CHECK(cudaMemset(dcnt, 0, n_cnt * 4));
    cuda::launch_quantize_q8_1(dx, dxq, n_embd, TMAX, 0);

    auto make_w = [&](QuantType qt, int M, int K, uint32_t seed) {
        PackedWeight pw;
        pw.type = qt; pw.K = K; pw.M = M; pw.E = n_expert;
        pw.qs_row_bytes = qt == QuantType::SOA_NVFP4 ? align_up(K / 2, 16) : align_up(K, 16);
        pw.d_row_bytes = qt == QuantType::SOA_NVFP4 ? align_up(K / 16, 4) : align_up(K / 32 * 2, 4);
        pw.qs_slice_bytes = pw.qs_row_bytes * M;
        pw.d_slice_bytes = pw.d_row_bytes * M;
        pw.expert_scales = desc;
        const size_t nq = pw.qs_slice_bytes * n_expert, nd = pw.d_slice_bytes * n_expert;
        CUDA_CHECK(cudaMalloc(&pw.qs, nq));
        CUDA_CHECK(cudaMalloc(&pw.scales, nd));
        k_test_hash_bytes<<<1024, 256>>>(static_cast<uint8_t*>(pw.qs), nq, seed, 0, 256);
        // NVFP4: UE4M3 block scales 0x2C..0x33; Q8_0: fp16 scales 2e-3..6e-3
        if (qt == QuantType::SOA_NVFP4) k_test_hash_bytes<<<1024, 256>>>(static_cast<uint8_t*>(pw.scales), nd, seed + 1, 0x2C, 8);
        else k_test_hash_half<<<1024, 256>>>(static_cast<half*>(pw.scales), nd / 2, seed + 1, 2e-3f, 4e-3f);
        CUDA_CHECK(cudaGetLastError());
        return pw;
    };

    const int kTs[] = {2, 3, 4, 5, 7, 8, 9, 13, 16};
    const char* kPat[] = {"random", "identical", "even-identical"};
    for (QuantType qt : {QuantType::SOA_NVFP4, QuantType::SOA_Q8_0}) {
        const PackedWeight gu = make_w(qt, 2 * n_ff, n_embd, 0x1234u + static_cast<uint32_t>(qt));
        const PackedWeight dn = make_w(qt, n_embd, n_ff, 0x5678u + static_cast<uint32_t>(qt));
        int cases = 0, bad = 0;
        for (int T : kTs) {
            for (int pat = 0; pat < 3; ++pat) {
                std::vector<int32_t> ids(T * top_k);
                std::vector<float> tw(T * top_k);
                std::vector<int32_t> perm(n_expert);
                auto draw = [&](int t) {
                    std::iota(perm.begin(), perm.end(), 0);
                    std::shuffle(perm.begin(), perm.end(), rng);
                    std::copy(perm.begin(), perm.begin() + top_k, ids.begin() + t * top_k);
                };
                for (int t = 0; t < T; ++t) {
                    const bool shared = pat == 1 ? t > 0 : (pat == 2 && t % 2 == 0 && t > 0);
                    if (shared) std::copy(ids.begin(), ids.begin() + top_k, ids.begin() + t * top_k);
                    else draw(t);
                }
                for (auto& v : tw) v = 0.175f + 0.125f * dist(rng);
                CUDA_CHECK(cudaMemcpy(dids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dtw, tw.data(), tw.size() * 4, cudaMemcpyHostToDevice));
                const size_t rows = static_cast<size_t>(T) * n_embd;
                auto fetch = [&](std::vector<float>& o, std::vector<float>& s, std::vector<float>& h) {
                    CUDA_CHECK(cudaDeviceSynchronize());
                    o.resize(rows); s.resize(hst0.size()); h.resize(rows);
                    CUDA_CHECK(cudaMemcpy(o.data(), dout, rows * 4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(s.data(), dst, s.size() * 4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h.data(), dhist, rows * 4, cudaMemcpyDeviceToHost));
                };
                // reference: one token per launch, the conv state carried from token to token
                CUDA_CHECK(cudaMemcpy(dst, hst0.data(), hst0.size() * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemset(dout, 0, rows * 4));
                CUDA_CHECK(cudaMemset(dhist, 0, rows * 4));
                for (int t = 0; t < T; ++t) {
                    cuda::launch_moe_ffn_decode_tokens(gu, dn, dxq + t * nb_in, dids + t * top_k, dtw + t * top_k, dcw, dst,
                                                       dinp + t * n_embd, dout + t * n_embd, dmq, dexp, dcnt, n_embd, n_ff,
                                                       top_k, 1, n_conv, beta, lbeta, 0, dhist + t * n_embd, nullptr);
                }
                std::vector<float> o_ref, s_ref, h_ref;
                fetch(o_ref, s_ref, h_ref);

                bool ok = true;
                for (int rep = 0; rep < 2; ++rep) {  // back to back: the second launch runs on re-armed tickets
                    CUDA_CHECK(cudaMemcpy(dst, hst0.data(), hst0.size() * 4, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemset(dout, 0xFF, rows * 4));
                    CUDA_CHECK(cudaMemset(dhist, 0xFF, rows * 4));
                    CUDA_CHECK(cudaMemset(dtable, 0xFF, cuda::moe_route_table_ints() * sizeof(int32_t)));
                    cuda::launch_moe_ffn_decode_tokens(gu, dn, dxq, dids, dtw, dcw, dst, dinp, dout, dmq, dexp, dcnt,
                                                       n_embd, n_ff, top_k, T, n_conv, beta, lbeta, 0, dhist, dtable,
                                                       nullptr, 0, n_expert);
                    std::vector<float> o, s, h;
                    fetch(o, s, h);
                    ok &= std::memcmp(o.data(), o_ref.data(), rows * 4) == 0 &&
                          std::memcmp(s.data(), s_ref.data(), s.size() * 4) == 0 &&
                          std::memcmp(h.data(), h_ref.data(), rows * 4) == 0;
                }
                const int G = T == 2 ? 2 : 4;
                std::vector<int> cnt(n_expert, 0);
                for (int32_t e : ids) ++cnt[e];
                int want_entries = 0;
                for (int c : cnt) want_entries += (c + G - 1) / G;
                int n_entries = -1;
                CUDA_CHECK(cudaMemcpy(&n_entries, dtable, 4, cudaMemcpyDeviceToHost));
                ok &= n_entries == want_entries;
                // packed-prefill shape: no conv state, only the reduced rows go to hist
                CUDA_CHECK(cudaMemset(dhist, 0xFF, rows * 4));
                cuda::launch_moe_ffn_decode_tokens(gu, dn, dxq, dids, dtw, dcw, nullptr, dinp, dout, dmq, dexp, dcnt,
                                                   n_embd, n_ff, top_k, T, n_conv, beta, lbeta, 0, dhist, dtable,
                                                   nullptr, 0, n_expert);
                std::vector<float> o, s, h;
                fetch(o, s, h);
                ok &= std::memcmp(h.data(), h_ref.data(), rows * 4) == 0;
                ++cases;
                if (!ok) {
                    ++bad;
                    printf("  [moe_verify_groups %s T=%d %s] entries=%d want=%d out_diff=%.3e MISMATCH\n",
                           qt == QuantType::SOA_NVFP4 ? "nvfp4" : "q8_0", T, kPat[pat], n_entries, want_entries,
                           max_abs_diff(o_ref, o));
                }
            }
        }
        printf("[Test MoE single-sequence groups (G=2/4) vs per-token launches %s, T=2..16 x 3 routings] %d/%d bitwise "
               "(dst, conv state, hist, entries, re-arm, packed) %s\n",
               qt == QuantType::SOA_NVFP4 ? "SOA_NVFP4" : "SOA_Q8_0", cases - bad, cases, pass_fail(bad == 0));
        for (void* p : {gu.qs, gu.scales, dn.qs, dn.scales}) cudaFree(p);
    }
    for (void* p : std::initializer_list<void*>{dx, dinp, dcw, desc, dst, dout, dhist, dtw, dexp, dids, dtable, dxq, dmq, dcnt}) cudaFree(p);
}

// 4b. Stage 3A: token-parallel prefill conv kernels vs the sequential (<= 16 token) kernels run in chunks,
//     which is the reference recurrence including state continuity across chunks.
static void test_prefill_conv_kernels(std::mt19937& rng, std::uniform_real_distribution<float>& dist) {
    auto up = [](const std::vector<float>& h) {
        float* d; CUDA_CHECK(cudaMalloc(&d, h.size() * 4));
        CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        return d;
    };
    auto down = [](const float* d, size_t n) {
        std::vector<float> h(n);
        CUDA_CHECK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
        return h;
    };
    auto down_h = [](const half* d, size_t n) {
        std::vector<uint16_t> raw(n);
        CUDA_CHECK(cudaMemcpy(raw.data(), d, n * 2, cudaMemcpyDeviceToHost));
        std::vector<float> h(n);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t s = (raw[i] & 0x8000u) << 16, e = (raw[i] >> 10) & 0x1F, m = raw[i] & 0x3FF;
            uint32_t bits = 0;
            if (e == 0) { float v = std::ldexp(static_cast<float>(m), -24); std::memcpy(&bits, &v, 4); bits |= s; }
            else bits = s | ((e - 15 + 127) << 23) | (m << 13);
            std::memcpy(&h[i], &bits, 4);
        }
        return h;
    };
    const int n_embd = 2304, n_conv = 4, n_past = n_conv - 1;
    // conv_residual_add: chunk plans {total, tp chunk}; reference always runs 16-token chunks.
    const int plans[][2] = {{17, 17}, {64, 64}, {512, 512}, {160, 80}, {600, 512}};
    for (const auto& pl : plans) {
        const int T = pl[0], C = pl[1];
        std::vector<float> hx(static_cast<size_t>(T) * n_embd), hres(hx.size()), hw(n_embd * n_conv), hs(n_embd * n_past);
        for (auto& v : hx) v = dist(rng);
        for (auto& v : hres) v = dist(rng);
        for (auto& v : hw) v = 0.5f * dist(rng);
        for (auto& v : hs) v = dist(rng);
        float *dx = up(hx), *dres = up(hres), *dw = up(hw), *ds_ref = up(hs), *ds_tp = up(hs);
        float *dout_ref, *dout_tp;
        CUDA_CHECK(cudaMalloc(&dout_ref, hx.size() * 4));
        CUDA_CHECK(cudaMalloc(&dout_tp, hx.size() * 4));
        for (int t0 = 0; t0 < T; t0 += 16) {
            const int n = std::min(16, T - t0);
            cuda::launch_conv_residual_add(dx + t0 * n_embd, dw, ds_ref, dres + t0 * n_embd, dout_ref + t0 * n_embd, n_embd, n, n_conv, 0);
        }
        for (int t0 = 0; t0 < T; t0 += C) {
            const int n = std::min(C, T - t0);
            cuda::launch_conv_residual_add(dx + t0 * n_embd, dw, ds_tp, dres + t0 * n_embd, dout_tp + t0 * n_embd, n_embd, n, n_conv, 0);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        const float eo = max_abs_diff(down(dout_ref, hx.size()), down(dout_tp, hx.size()));
        const float es = max_abs_diff(down(ds_ref, hs.size()), down(ds_tp, hs.size()));
        printf("[Test ConvResidual token-parallel T=%d chunk=%d] out_diff=%.3e state_diff=%.3e %s\n", T, C, eo, es,
               pass_fail(eo < 1e-5f && es < 1e-5f));
        cudaFree(dx); cudaFree(dres); cudaFree(dw); cudaFree(ds_ref); cudaFree(ds_tp); cudaFree(dout_ref); cudaFree(dout_tp);
    }

    // qkv_post_proj: SWA (no taps, tau = 1) and full attention (dynamic taps, log-scale tau)
    const int n_head = 24, n_head_kv = 8, hd = 128, n_rel = 16;
    const int q_dim = n_head * hd, r_dim = n_head * n_rel, kv_dim = n_head_kv * hd;
    for (int swa = 0; swa < 2; ++swa) {
        for (const auto& pl : plans) {
            const int T = pl[0], C = pl[1];
            const int64_t qs = q_dim + 8, rs = r_dim + 4, ks = kv_dim + 12, vs = kv_dim + 20; // strided inputs
            std::vector<float> hq(T * qs), hr(T * rs), hk(T * ks), hv(T * vs), hqc(q_dim), hrc(r_dim),
                hkw(kv_dim * n_conv), hvw(kv_dim * n_conv), hkt(T * n_head_kv * n_conv), hvt(hkt.size()),
                hks(kv_dim * n_past), hvs(kv_dim * n_past);
            for (auto* v : {&hq, &hr, &hk, &hv, &hkw, &hvw, &hkt, &hvt, &hks, &hvs})
                for (auto& x : *v) x = dist(rng);
            for (auto& x : hqc) x = 1.0f + 0.2f * dist(rng);
            for (auto& x : hrc) x = 1.0f + 0.2f * dist(rng);
            const int p0 = 37, cache_len = 1024;
            std::vector<int32_t> hp(T);
            for (int t = 0; t < T; ++t) hp[t] = p0 + t;
            int32_t* dp;
            CUDA_CHECK(cudaMalloc(&dp, T * 4));
            CUDA_CHECK(cudaMemcpy(dp, hp.data(), T * 4, cudaMemcpyHostToDevice));
            float *dq = up(hq), *dr = up(hr), *dk = up(hk), *dv = up(hv), *dqc = up(hqc), *drc = up(hrc);
            float *dkw = up(hkw), *dvw = up(hvw), *dkt = up(hkt), *dvt = up(hvt);
            float* st[2][2] = {{up(hks), up(hvs)}, {up(hks), up(hvs)}};
            float *qo[2], *ro[2];
            half *kc[2], *vc[2];
            for (int i = 0; i < 2; ++i) {
                CUDA_CHECK(cudaMalloc(&qo[i], T * q_dim * 4));
                CUDA_CHECK(cudaMalloc(&ro[i], T * r_dim * 4));
                CUDA_CHECK(cudaMalloc(&kc[i], cache_len * kv_dim * 2));
                CUDA_CHECK(cudaMalloc(&vc[i], cache_len * kv_dim * 2));
                CUDA_CHECK(cudaMemset(kc[i], 0, cache_len * kv_dim * 2));
                CUDA_CHECK(cudaMemset(vc[i], 0, cache_len * kv_dim * 2));
            }
            for (int i = 0; i < 2; ++i) {
                const int step = (i == 0) ? 16 : C;
                for (int t0 = 0; t0 < T; t0 += step) {
                    const int n = std::min(step, T - t0);
                    cuda::launch_qkv_post_proj(
                        dq + t0 * qs, dr + t0 * rs, qo[i] + t0 * q_dim, ro[i] + t0 * r_dim, dk + t0 * ks, dv + t0 * vs,
                        qs, rs, ks, vs, dqc, drc, dkw, dvw,
                        swa ? nullptr : dkt + t0 * n_head_kv * n_conv, swa ? nullptr : dvt + t0 * n_head_kv * n_conv,
                        st[i][0], st[i][1], kc[i], vc[i], dp + t0, n, cache_len, swa != 0, 512,
                        n_head, n_head_kv, hd, n_rel, n_conv, 5.0f, 3.0f, 1e-6f, 128, 0.1f, 0);
                }
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            float e = 0.0f;
            e = std::max(e, max_abs_diff(down(qo[0], T * q_dim), down(qo[1], T * q_dim)));
            e = std::max(e, max_abs_diff(down(ro[0], T * r_dim), down(ro[1], T * r_dim)));
            e = std::max(e, max_abs_diff(down_h(kc[0], cache_len * kv_dim), down_h(kc[1], cache_len * kv_dim)));
            e = std::max(e, max_abs_diff(down_h(vc[0], cache_len * kv_dim), down_h(vc[1], cache_len * kv_dim)));
            const float es = std::max(max_abs_diff(down(st[0][0], hks.size()), down(st[1][0], hks.size())),
                                      max_abs_diff(down(st[0][1], hvs.size()), down(st[1][1], hvs.size())));
            printf("[Test QKV post-proj token-parallel %s T=%d chunk=%d] out_diff=%.3e state_diff=%.3e %s\n",
                   swa ? "SWA" : "Full", T, C, e, es, pass_fail(e < 1e-5f && es < 1e-5f));
            for (float* p : {dq, dr, dk, dv, dqc, drc, dkw, dvw, dkt, dvt, st[0][0], st[0][1], st[1][0], st[1][1],
                             qo[0], qo[1], ro[0], ro[1]}) cudaFree(p);
            for (int i = 0; i < 2; ++i) { cudaFree(kc[i]); cudaFree(vc[i]); }
            cudaFree(dp);
        }
    }
}

// 4c. Stage 3A: loop controller (down + gain/forget + RMSNorm) small-batch F16 kernels and the prefill SGEMM
//     route vs a double-precision CPU reference; router SGEMM route vs the fused router.
static void test_loop_controller_kernels(std::mt19937& rng, std::uniform_real_distribution<float>& dist) {
    const int E = 2304, R = 64, NC = 3;
    const float eps = 1e-6f;
    std::vector<float> wd_f(NC * R * 2 * E), wgf_f(NC * 2 * R * E), nw(NC * E);
    for (auto& v : wd_f) v = 0.02f * dist(rng);
    for (auto& v : wgf_f) v = 0.05f * dist(rng);
    for (auto& v : nw) v = 1.0f + 0.1f * dist(rng);
    // F16-representable weights so the F32 and F16 controller paths share one reference
    std::vector<uint16_t> wd_h(wd_f.size()), wgf_h(wgf_f.size());
    auto h2f = [](uint16_t h) {
        const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF;
        uint32_t bits = 0;
        if (e == 0) { float v = std::ldexp(static_cast<float>(m), -24); std::memcpy(&bits, &v, 4); bits |= s; }
        else bits = s | ((e - 15 + 127) << 23) | (m << 13);
        float f; std::memcpy(&f, &bits, 4); return f;
    };
    for (size_t i = 0; i < wd_f.size(); ++i) { wd_h[i] = f32_to_f16(wd_f[i]); wd_f[i] = h2f(wd_h[i]); }
    for (size_t i = 0; i < wgf_f.size(); ++i) { wgf_h[i] = f32_to_f16(wgf_f[i]); wgf_f[i] = h2f(wgf_h[i]); }
    float *d_wd_f, *d_wgf_f, *d_nw; uint16_t *d_wd_h, *d_wgf_h;
    CUDA_CHECK(cudaMalloc(&d_wd_f, wd_f.size() * 4)); CUDA_CHECK(cudaMalloc(&d_wgf_f, wgf_f.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_wd_h, wd_h.size() * 2)); CUDA_CHECK(cudaMalloc(&d_wgf_h, wgf_h.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_nw, nw.size() * 4));
    CUDA_CHECK(cudaMemcpy(d_wd_f, wd_f.data(), wd_f.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wgf_f, wgf_f.data(), wgf_f.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wd_h, wd_h.data(), wd_h.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wgf_h, wgf_h.data(), wgf_h.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, nw.data(), nw.size() * 4, cudaMemcpyHostToDevice));
    cublasHandle_t cb; cublasCreate(&cb);
    const size_t scr_bytes = 64ull << 20;
    void* d_scr; CUDA_CHECK(cudaMalloc(&d_scr, scr_bytes));
    for (int T : {1, 3, 16, 64}) {
        std::vector<float> hin(NC * T * E), hmsg(NC * T * E);
        for (auto& v : hin) v = dist(rng);
        for (auto& v : hmsg) v = dist(rng);
        // CPU reference
        std::vector<double> ref(NC * T * E);
        for (int c = 0; c < NC; ++c) for (int t = 0; t < T; ++t) {
            const float* x = &hin[(c * T + t) * E];
            const float* m = &hmsg[(c * T + t) * E];
            double sx = 0, sm = 0;
            for (int k = 0; k < E; ++k) { sx += double(x[k]) * x[k]; sm += double(m[k]) * m[k]; }
            const double ix = 1.0 / std::sqrt(sx / E + eps), im = 1.0 / std::sqrt(sm / E + eps);
            std::vector<double> dn(R);
            for (int r = 0; r < R; ++r) {
                const float* w = &wd_f[(size_t(c) * R + r) * 2 * E];
                double a = 0, b = 0;
                for (int k = 0; k < E; ++k) { a += double(w[k]) * x[k]; b += double(w[E + k]) * m[k]; }
                dn[r] = a * ix + b * im;
            }
            std::vector<double> y(E);
            double sy = 0;
            for (int col = 0; col < E; ++col) {
                double g = 0, f = 0;
                for (int k = 0; k < R; ++k) {
                    g += double(wgf_f[(size_t(c) * 2 * R + k) * E + col]) * dn[k];
                    f += double(wgf_f[(size_t(c) * 2 * R + R + k) * E + col]) * dn[k];
                }
                y[col] = (x[col] - std::tanh(f) * x[col]) + std::tanh(g) * m[col];
                sy += y[col] * y[col];
            }
            const double iy = 1.0 / std::sqrt(sy / E + eps);
            for (int col = 0; col < E; ++col) ref[(c * T + t) * E + col] = y[col] * iy * nw[c * E + col];
        }
        for (int f16 = 0; f16 < 2; ++f16) {
            for (int use_gemm = 0; use_gemm < 2; ++use_gemm) {
                if (use_gemm && T <= 16) continue;
                float *d_in, *d_msg, *d_down, *d_out, *d_pss; block_q8_1* d_q8; unsigned int* d_cnt;
                CUDA_CHECK(cudaMalloc(&d_in, hin.size() * 4)); CUDA_CHECK(cudaMalloc(&d_msg, hmsg.size() * 4));
                CUDA_CHECK(cudaMalloc(&d_down, NC * T * R * 4)); CUDA_CHECK(cudaMalloc(&d_out, hin.size() * 4));
                CUDA_CHECK(cudaMalloc(&d_pss, NC * T * (E / 64) * 4)); CUDA_CHECK(cudaMalloc(&d_q8, NC * T * (E / 32) * sizeof(block_q8_1)));
                CUDA_CHECK(cudaMalloc(&d_cnt, NC * T * 4)); CUDA_CHECK(cudaMemset(d_cnt, 0, NC * T * 4));
                CUDA_CHECK(cudaMemcpy(d_in, hin.data(), hin.size() * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_msg, hmsg.data(), hmsg.size() * 4, cudaMemcpyHostToDevice));
                const void* dptr[3]; const void* gptr[3];
                for (int c = 0; c < NC; ++c) {
                    dptr[c] = f16 ? static_cast<const void*>(d_wd_h + size_t(c) * R * 2 * E) : static_cast<const void*>(d_wd_f + size_t(c) * R * 2 * E);
                    gptr[c] = f16 ? static_cast<const void*>(d_wgf_h + size_t(c) * 2 * R * E) : static_cast<const void*>(d_wgf_f + size_t(c) * 2 * R * E);
                }
                cuda::PrefillGemm pg;
                if (use_gemm) { pg.handle = cb; pg.scratch = d_scr; pg.scratch_bytes = scr_bytes; }
                const ScalarDType dt = f16 ? ScalarDType::F16 : ScalarDType::F32;
                cuda::launch_loop_ctrl_stage1(nullptr, 0, nullptr, d_in, d_in + T * E, d_in + 2 * T * E, dptr, dt,
                                              d_msg, d_down, 0, NC, E, R, T, eps, 0, pg);
                cuda::launch_loop_ctrl_stage2_norm_q8_1(d_in, d_in + T * E, d_in + 2 * T * E, d_msg, d_down, gptr, dt,
                                                        d_nw, d_nw + E, d_nw + 2 * E, d_out, d_q8, NC, E, R, T, eps, 0,
                                                        d_pss, d_cnt, pg);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> got(hin.size());
                CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));
                double md = 0, mref = 0;
                for (size_t i = 0; i < got.size(); ++i) { md = std::max(md, std::fabs(got[i] - ref[i])); mref = std::max(mref, std::fabs(ref[i])); }
                printf("[Test LoopCtrl %s %s T=%d] max_abs=%.3e (ref max %.2f) %s\n", f16 ? "F16" : "F32",
                       use_gemm ? "prefill-SGEMM" : (f16 && T <= 16 ? "small-batch" : "per-row"), T, md, mref,
                       pass_fail(md < 2e-4 * mref));
                cudaFree(d_in); cudaFree(d_msg); cudaFree(d_down); cudaFree(d_out); cudaFree(d_pss); cudaFree(d_q8); cudaFree(d_cnt);
            }
        }
    }
    // Router: SGEMM route vs fused router (same top-k ids except exact ties; weights to float rounding)
    {
        const int n_expert = 128, top_k = 8, T = 64;
        std::vector<float> hw(n_expert * E), hx(T * E), hb(n_expert);
        for (auto& v : hw) v = 0.02f * dist(rng);
        for (auto& v : hx) v = dist(rng);
        for (auto& v : hb) v = 0.01f * dist(rng);
        float *dw, *dx, *db, *dtw[2], *dscr; int32_t* dids[2]; unsigned int* dcnt;
        CUDA_CHECK(cudaMalloc(&dw, hw.size() * 4)); CUDA_CHECK(cudaMalloc(&dx, hx.size() * 4)); CUDA_CHECK(cudaMalloc(&db, hb.size() * 4));
        CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dscr, 2 * T * n_expert * 4)); CUDA_CHECK(cudaMalloc(&dcnt, T * 4)); CUDA_CHECK(cudaMemset(dcnt, 0, T * 4));
        for (int i = 0; i < 2; ++i) { CUDA_CHECK(cudaMalloc(&dtw[i], T * top_k * 4)); CUDA_CHECK(cudaMalloc(&dids[i], T * top_k * 4)); }
        PackedWeight pr; pr.type = QuantType::F32; pr.K = E; pr.M = n_expert; pr.data = dw;
        cuda::PrefillGemm pg; pg.handle = cb; pg.scratch = d_scr; pg.scratch_bytes = scr_bytes;
        cuda::launch_moe_router_topk(pr, db, dx, dids[0], dtw[0], E, n_expert, top_k, T, 2.5f, 0, dscr, dcnt);
        cuda::launch_moe_router_topk(pr, db, dx, dids[1], dtw[1], E, n_expert, top_k, T, 2.5f, 0, dscr, dcnt, pg);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> i0(T * top_k), i1(T * top_k); std::vector<float> w0(T * top_k), w1(T * top_k);
        CUDA_CHECK(cudaMemcpy(i0.data(), dids[0], i0.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(i1.data(), dids[1], i1.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(w0.data(), dtw[0], w0.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(w1.data(), dtw[1], w1.size() * 4, cudaMemcpyDeviceToHost));
        const bool ids_ok = (i0 == i1);
        const float wd = max_abs_diff(w0, w1);
        printf("[Test Router prefill-SGEMM vs fused T=%d] ids_match=%d max_w_diff=%.3e %s\n", T, (int)ids_ok, wd,
               pass_fail(ids_ok && wd < 1e-5f));
        cudaFree(dw); cudaFree(dx); cudaFree(db); cudaFree(dscr); cudaFree(dcnt);
        for (int i = 0; i < 2; ++i) { cudaFree(dtw[i]); cudaFree(dids[i]); }
    }
    cublasDestroy(cb);
    cudaFree(d_scr); cudaFree(d_wd_f); cudaFree(d_wgf_f); cudaFree(d_wd_h); cudaFree(d_wgf_h); cudaFree(d_nw);
}

// 6. Stage 3B: d_pos fill, fused DSpark kernels, rejection sampling
static void test_fill_iota() {
    cudaStream_t st = 0;
    int32_t* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, 1000 * 4));
    cuda::launch_fill_iota(d, 4242, 1000, st);
    auto h = dev_download(d, 1000);
    bool ok = true;
    for (int i = 0; i < 1000; ++i) ok &= h[i] == 4242 + i;
    printf("[Test fill_iota n=1000] %s\n", pass_fail(ok));
    cudaFree(d);
}

// head_post (Q/K norm + RoPE + KV store, device position) vs the separate kernels
static void test_dspark_head_post(std::mt19937& rng, std::uniform_real_distribution<float>& dist) {
    cudaStream_t st = 0;
    for (int mode = 0; mode < 2; ++mode) {
        const int B = 5, nq = 24, nkv = 8, HD = 128, qd = nq * HD, kvd = nkv * HD, stride = qd + 2 * kvd;
        const int pos0 = 777, slots = 1024;
        std::vector<float> hin(B * stride), hqn(HD), hkn(HD);
        for (auto& v : hin) v = dist(rng);
        for (auto& v : hqn) v = 1.0f + 0.3f * dist(rng);
        for (auto& v : hkn) v = 1.0f + 0.3f * dist(rng);
        float* din = dev_upload(hin);
        float* dqn = dev_upload(hqn);
        float* dkn = dev_upload(hkn);
        float *dq, *dqr, *dkr, *dvr;
        half *kc, *vc, *kc2, *vc2;
        CUDA_CHECK(cudaMalloc(&dq, B * qd * 4)); CUDA_CHECK(cudaMalloc(&dqr, B * qd * 4));
        CUDA_CHECK(cudaMalloc(&dkr, B * kvd * 4)); CUDA_CHECK(cudaMalloc(&dvr, B * kvd * 4));
        for (half** c : {&kc, &vc, &kc2, &vc2}) { CUDA_CHECK(cudaMalloc(c, slots * kvd * 2)); CUDA_CHECK(cudaMemset(*c, 0, slots * kvd * 2)); }
        cuda::DraftCtl c; c.pos0 = pos0 - 2;
        cuda::DraftCtl* dctl; CUDA_CHECK(cudaMalloc(&dctl, sizeof(c)));
        cuda::launch_set_draft_ctl(dctl, c, st);
        cuda::launch_head_post(din, B, stride, nq, nkv, dqn, dkn, 1e-6f, 1e6f, mode, dctl, 2, dq, kc, vc, st);
        for (int r = 0; r < B; ++r) {
            CUDA_CHECK(cudaMemcpy(dqr + r * qd, din + r * stride, qd * 4, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(dkr + r * kvd, din + r * stride + qd, kvd * 4, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(dvr + r * kvd, din + r * stride + qd + kvd, kvd * 4, cudaMemcpyDeviceToDevice));
        }
        cuda::launch_rms_norm(dqr, dqn, dqr, HD, B * nq, 1e-6f, st);
        cuda::launch_rms_norm(dkr, dkn, dkr, HD, B * nkv, 1e-6f, st);
        cuda::launch_rope_neox(dqr, B, nq, HD, pos0, 1e6f, st, mode);
        cuda::launch_rope_neox(dkr, B, nkv, HD, pos0, 1e6f, st, mode);
        cuda::launch_store_kv_f16(dkr, kc2, B, kvd, pos0, st);
        cuda::launch_store_kv_f16(dvr, vc2, B, kvd, pos0, st);
        CUDA_CHECK(cudaDeviceSynchronize());
        const float eq = max_abs_diff(dev_download(dq, B * qd), dev_download(dqr, B * qd));
        auto h2f = [&](half* p) {
            auto raw = dev_download(reinterpret_cast<uint16_t*>(p), static_cast<size_t>(slots) * kvd);
            std::vector<float> f(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) f[i] = host_fp16_to_fp32(raw[i]);
            return f;
        };
        const float ek = max_abs_diff(h2f(kc), h2f(kc2)), ev = max_abs_diff(h2f(vc), h2f(vc2));
        printf("[Test DSpark head_post rope=%d] q=%.2e k=%.2e v=%.2e %s\n", mode, eq, ek, ev,
               pass_fail(eq < 1e-4f && ek < 2e-3f && ev == 0.0f));
        for (void* p : std::initializer_list<void*>{din, dqn, dkn, dq, dqr, dkr, dvr, kc, vc, kc2, vc2, dctl}) cudaFree(p);
    }
}

// draft_attn_dev (GQA-shared, fixed key splits + combine, fused Q8_1) vs the per-head draft_attn reference at
// short and long contexts, SWA window from the device position; n_q = 3 is the last layer's D-row call.
static void test_dspark_draft_attn_dev(std::mt19937& rng, std::uniform_real_distribution<float>& dist) {
    cudaStream_t st = 0;
    for (int swa = 0; swa < 2; ++swa) for (int pos0 : {5, 1300, 9000}) for (int nqr : {8, 3}) {
        const int B = 8, nq = 24, nkv = 8, HD = 128, qd = nq * HD, kvd = nkv * HD, n_swa = 1024;
        std::vector<float> hq(nqr * qd), hk((pos0 + B) * kvd), hv((pos0 + B) * kvd);
        for (auto& v : hq) v = 3.0f * dist(rng);
        for (auto& v : hk) v = dist(rng);
        for (auto& v : hv) v = dist(rng);
        std::vector<uint16_t> hk16(hk.size()), hv16(hv.size());
        for (size_t i = 0; i < hk.size(); ++i) { hk16[i] = f32_to_f16(hk[i]); hv16[i] = f32_to_f16(hv[i]); }
        float* dq = dev_upload(hq);
        half* dk = reinterpret_cast<half*>(dev_upload(hk16));
        half* dv = reinterpret_cast<half*>(dev_upload(hv16));
        float *o1, *o2, *part; block_q8_1 *q1, *q2; float2* meta;
        CUDA_CHECK(cudaMalloc(&o1, nqr * qd * 4)); CUDA_CHECK(cudaMalloc(&o2, nqr * qd * 4));
        CUDA_CHECK(cudaMalloc(&q1, nqr * qd / 32 * sizeof(block_q8_1))); CUDA_CHECK(cudaMalloc(&q2, nqr * qd / 32 * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&part, static_cast<size_t>(nqr) * qd * cuda::kDraftAttnSplits * 4));
        CUDA_CHECK(cudaMalloc(&meta, static_cast<size_t>(nqr) * nq * cuda::kDraftAttnSplits * sizeof(float2)));
        cuda::DraftCtl c; c.pos0 = pos0;
        cuda::DraftCtl* dctl; CUDA_CHECK(cudaMalloc(&dctl, sizeof(c)));
        cuda::launch_set_draft_ctl(dctl, c, st);
        cuda::launch_draft_attn_dev(dq, dk, dv, o1, q1, part, meta, cuda::kDraftAttnSplits, nqr, B, nq, nkv, dctl, swa != 0,
                                    n_swa, st);
        cuda::launch_draft_attn(dq, dk, dv, o2, nqr, nq, nkv, HD, swa ? std::max(0, pos0 - n_swa + 1) : 0, pos0 + B, st);
        cuda::launch_quantize_q8_1(o1, q2, qd, nqr, st);  // the fused Q8_1 must be exactly Q8_1 of its own f32 output
        CUDA_CHECK(cudaDeviceSynchronize());
        const float e = max_abs_diff(dev_download(o1, nqr * qd), dev_download(o2, nqr * qd));
        auto b1 = dev_download(reinterpret_cast<uint8_t*>(q1), nqr * qd / 32 * sizeof(block_q8_1));
        auto b2 = dev_download(reinterpret_cast<uint8_t*>(q2), nqr * qd / 32 * sizeof(block_q8_1));
        printf("[Test DSpark draft_attn_dev %s pos0=%d n_q=%d] max_abs=%.2e q8_bitwise=%d %s\n", swa ? "SWA" : "Full", pos0, nqr,
               e, (int)(b1 == b2), pass_fail(e < 2e-5f && b1 == b2));
        for (void* p : std::initializer_list<void*>{dq, dk, dv, o1, o2, q1, q2, part, meta, dctl}) cudaFree(p);
    }
}

// add_rms_norm_q8_1 and swiglu_q8_1 vs the unfused kernels (bitwise)
static void test_dspark_fused_norm_and_swiglu(std::mt19937& rng, std::uniform_real_distribution<float>& dist) {
    cudaStream_t st = 0;
    const int B = 7, E = 2304, F = 9216;
    std::vector<float> hx(B * E), ho(B * E), hw(E), hgu(B * 2 * F);
    for (auto& v : hx) v = dist(rng);
    for (auto& v : ho) v = dist(rng);
    for (auto& v : hw) v = 1.0f + 0.2f * dist(rng);
    for (auto& v : hgu) v = 3.0f * dist(rng);
    float* x1 = dev_upload(hx); float* x2 = dev_upload(hx); float* dO = dev_upload(ho); float* dw = dev_upload(hw);
    float *h1, *h2, *g, *u;
    block_q8_1 *q1, *q2;
    CUDA_CHECK(cudaMalloc(&h1, B * E * 4)); CUDA_CHECK(cudaMalloc(&h2, B * E * 4));
    CUDA_CHECK(cudaMalloc(&q1, B * F / 32 * sizeof(block_q8_1))); CUDA_CHECK(cudaMalloc(&q2, B * F / 32 * sizeof(block_q8_1)));
    cuda::launch_add_rms_norm_q8_1(x1, dO, dw, h1, q1, E, B, 1e-6f, st);
    cuda::launch_add_inplace(x2, dO, B * E, st);
    cuda::launch_rms_norm_q8_1(x2, dw, h2, q2, E, B, 1e-6f, st);
    CUDA_CHECK(cudaDeviceSynchronize());
    const float ex = max_abs_diff(dev_download(x1, B * E), dev_download(x2, B * E));
    const float eh = max_abs_diff(dev_download(h1, B * E), dev_download(h2, B * E));
    auto b1 = dev_download(reinterpret_cast<uint8_t*>(q1), B * E / 32 * sizeof(block_q8_1));
    auto b2 = dev_download(reinterpret_cast<uint8_t*>(q2), B * E / 32 * sizeof(block_q8_1));
    printf("[Test DSpark add_rms_norm_q8_1] x=%.2e h=%.2e q8_bitwise=%d %s\n", ex, eh, (int)(b1 == b2),
           pass_fail(ex == 0.0f && eh < 1e-5f));
    float* dgu = dev_upload(hgu);
    CUDA_CHECK(cudaMalloc(&g, B * F * 4)); CUDA_CHECK(cudaMalloc(&u, B * F * 4));
    for (int r = 0; r < B; ++r) {
        CUDA_CHECK(cudaMemcpy(g + r * F, dgu + r * 2 * F, F * 4, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(u + r * F, dgu + r * 2 * F + F, F * 4, cudaMemcpyDeviceToDevice));
    }
    cuda::launch_swiglu_q8_1(dgu, F, B, q1, st);
    cuda::launch_swiglu_f32(g, u, g, static_cast<int64_t>(B) * F, st);
    cuda::launch_quantize_q8_1(g, q2, F, B, st);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto s1 = dev_download(reinterpret_cast<uint8_t*>(q1), B * F / 32 * sizeof(block_q8_1));
    auto s2 = dev_download(reinterpret_cast<uint8_t*>(q2), B * F / 32 * sizeof(block_q8_1));
    printf("[Test DSpark swiglu_q8_1] bitwise=%d %s\n", (int)(s1 == s2), pass_fail(s1 == s2));
    for (void* p : std::initializer_list<void*>{x1, x2, dO, dw, h1, h2, q1, q2, dgu, g, u}) cudaFree(p);
}

// rescore_finalize: LM-row rescoring + softcap + sorted q vs CPU, greedy and sampled
static void test_dspark_rescore_finalize(std::mt19937& rng, std::uniform_real_distribution<float>& dist) {
    cudaStream_t st = 0;
    const int V = 4096, E = 2304, nb = E / 32, K = 64;
    std::vector<block_q8_0> hw(static_cast<size_t>(V) * nb);
    for (auto& b : hw) {
        b.d = f32_to_f16(0.002f * (1.0f + 0.5f * dist(rng)));
        for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<int8_t>(static_cast<int>(127 * dist(rng)));
    }
    const int64_t qs_rb = align_up(E, 16), d_rb = align_up(nb * 2, 4);
    void* draw = dev_upload(hw);
    void *dqs, *dsc;
    CUDA_CHECK(cudaMalloc(&dqs, V * qs_rb)); CUDA_CHECK(cudaMalloc(&dsc, V * d_rb));
    cuda::launch_repack_q8_0_to_soa(draw, dqs, dsc, V, E, qs_rb, d_rb, st);
    PackedWeight lm; lm.type = QuantType::SOA_Q8_0; lm.K = E; lm.M = V; lm.qs = dqs; lm.scales = dsc;
    lm.qs_row_bytes = qs_rb; lm.d_row_bytes = d_rb;
    std::vector<int32_t> hci(K);
    std::vector<float> hcv(K), hwb(E), hb(E);
    for (int c = 0; c < K; ++c) { hci[c] = (c * 61 + 7) % V; hcv[c] = 20.0f + 4.0f * dist(rng); }
    for (auto& v : hwb) v = 2.0f * dist(rng);
    for (auto& v : hb) v = 0.5f * dist(rng);
    std::vector<float> hdelta(E);
    for (int k = 0; k < E; ++k) hdelta[k] = hwb[k] + hb[k];
    int32_t* dci = dev_upload(hci); float* dcv = dev_upload(hcv); float* dwb = dev_upload(hdelta); float* db = dev_upload(hb);
    int32_t *dtok, *dids; float *dq, *dconf, *dsc2;
    CUDA_CHECK(cudaMalloc(&dsc2, K * 4));
    CUDA_CHECK(cudaMalloc(&dtok, 4)); CUDA_CHECK(cudaMalloc(&dids, K * 4)); CUDA_CHECK(cudaMalloc(&dq, K * 4)); CUDA_CHECK(cudaMalloc(&dconf, 4));
    cuda::DraftCtl* dctl; CUDA_CHECK(cudaMalloc(&dctl, sizeof(cuda::DraftCtl)));
    // CPU reference scores
    std::vector<float> sc(K);
    for (int c = 0; c < K; ++c) {
        double acc = 0.0;
        for (int b = 0; b < nb; ++b) {
            const float d = host_fp16_to_fp32(hw[static_cast<size_t>(hci[c]) * nb + b].d);
            for (int i = 0; i < 32; ++i) acc += d * hw[static_cast<size_t>(hci[c]) * nb + b].qs[i] * (hwb[b * 32 + i] + hb[b * 32 + i]);
        }
        sc[c] = 30.0f * std::tanh((hcv[c] + static_cast<float>(acc)) / 30.0f);
    }
    std::vector<int> order(K);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sc[a] > sc[b]; });
    // greedy: argmax + T=1 softmax
    cuda::DraftCtl c;
    cuda::launch_set_draft_ctl(dctl, c, st);
    cuda::launch_rescore_finalize(lm, dci, dcv, K, dwb, true, 30.0f, dctl, 0, dsc2, dtok, dids, dq, dconf, st);
    CUDA_CHECK(cudaDeviceSynchronize());
    const int32_t tok = dev_download(dtok, 1)[0];
    auto gids = dev_download(dids, K);
    auto gq = dev_download(dq, K);
    double z = 0.0;
    for (int c2 = 0; c2 < K; ++c2) z += std::exp(sc[c2] - sc[order[0]]);
    float qerr = 0.0f;
    bool ids_ok = true;
    for (int j = 0; j < K; ++j) {
        ids_ok &= gids[j] == hci[order[j]];
        qerr = std::max(qerr, std::fabs(gq[j] - static_cast<float>(std::exp(sc[order[j]] - sc[order[0]]) / z)));
    }
    printf("[Test DSpark rescore_finalize greedy] tok_ok=%d ids_sorted=%d q_err=%.2e %s\n", (int)(tok == hci[order[0]]),
           (int)ids_ok, qerr, pass_fail(tok == hci[order[0]] && ids_ok && qerr < 1e-4f));
    // sampled: temperature / top_k / top_p / min_p on the candidates, empirical frequencies vs q
    c.temperature = 1.5f; c.top_k = 40; c.top_p = 0.9f; c.min_p = 0.01f;
    std::vector<double> freq(K, 0.0);
    const int N = 20000;
    std::vector<float> q_ref;
    for (int n = 0; n < N; ++n) {
        c.seed_lo = static_cast<uint32_t>(n * 2654435761u);
        c.seed_hi = static_cast<uint32_t>(n);
        cuda::launch_set_draft_ctl(dctl, c, st);
        cuda::launch_rescore_finalize(lm, dci, dcv, K, dwb, true, 30.0f, dctl, 3, dsc2, dtok, dids, dq, dconf, st);
        if (n == 0) q_ref = dev_download(dq, K);
        const int32_t t = dev_download(dtok, 1)[0];
        for (int j = 0; j < K; ++j) if (gids[j] == t) freq[j] += 1.0;
    }
    std::vector<float> lg(K);
    for (int j = 0; j < K; ++j) lg[j] = sc[order[j]];
    SamplerParams sp; sp.temperature = 1.5f; sp.top_k = 40; sp.top_p = 0.9f; sp.min_p = 0.01f;
    std::vector<int32_t> rid; std::vector<double> rpr;
    ref_target_dist(lg, sp, rid, rpr);
    std::vector<double> rq(K, 0.0);
    for (size_t i = 0; i < rid.size(); ++i) rq[rid[i]] = rpr[i];
    double tv = 0.0, qd = 0.0;
    for (int j = 0; j < K; ++j) { tv += std::fabs(freq[j] / N - rq[j]); qd = std::max(qd, std::fabs(q_ref[j] - rq[j])); }
    tv *= 0.5;
    printf("[Test DSpark rescore_finalize sampled N=%d] q_vs_ref=%.2e tv=%.4f %s\n", N, qd, tv, pass_fail(qd < 1e-4 && tv < 0.02));
    for (void* p : std::initializer_list<void*>{draw, dqs, dsc, dci, dcv, dwb, db, dtok, dids, dq, dconf, dctl, dsc2}) cudaFree(p);
}

// DFlash2 ring SWA: head_post into a 4096-slot ring equals the linear cache slot for slot (bitwise), and the
// per-row-window attention over the ring equals a CPU reference over linear positions, with windows past
// n_swa = 2048, a block straddling slot 4095 -> 0 and a window wrapping the ring. n_q = 7 is rows 1..7 (q_row0 = 1).
static void test_dflash2_ring_swa(std::mt19937& rng, std::uniform_real_distribution<float>& dist) {
    cudaStream_t st = 0;
    const int B = 8, nq = 32, nkv = 8, HD = 128, qd = nq * HD, kvd = nkv * HD, stride = qd + 2 * kvd;
    const int ring = 4096, mask = ring - 1, n_swa = 2048;
    for (int pos0 : {100, 3000, 4093, 9000}) {
        const int n_pos = pos0 + B;
        // head_post: ring vs linear (rope_mode 0, the DFlash2 RoPE)
        std::vector<float> hin(B * stride), hqn(HD), hkn(HD);
        for (auto& v : hin) v = dist(rng);
        for (auto& v : hqn) v = 1.0f + 0.3f * dist(rng);
        for (auto& v : hkn) v = 1.0f + 0.3f * dist(rng);
        float* din = dev_upload(hin);
        float* dqn = dev_upload(hqn);
        float* dkn = dev_upload(hkn);
        float *dq1, *dq2;
        half *kr, *vr, *kl, *vl;
        CUDA_CHECK(cudaMalloc(&dq1, B * qd * 4)); CUDA_CHECK(cudaMalloc(&dq2, B * qd * 4));
        CUDA_CHECK(cudaMalloc(&kr, static_cast<size_t>(ring) * kvd * 2)); CUDA_CHECK(cudaMalloc(&vr, static_cast<size_t>(ring) * kvd * 2));
        CUDA_CHECK(cudaMalloc(&kl, static_cast<size_t>(n_pos) * kvd * 2)); CUDA_CHECK(cudaMalloc(&vl, static_cast<size_t>(n_pos) * kvd * 2));
        cuda::DraftCtl c; c.pos0 = pos0;
        cuda::DraftCtl* dctl; CUDA_CHECK(cudaMalloc(&dctl, sizeof(c)));
        cuda::launch_set_draft_ctl(dctl, c, st);
        // context positions: random K/V, the ring holding the newest position of every slot
        std::vector<float> lk(static_cast<size_t>(n_pos) * kvd), lv(lk.size());
        for (auto& v : lk) v = dist(rng);
        for (auto& v : lv) v = dist(rng);
        std::vector<uint16_t> lk16(lk.size()), lv16(lv.size()), rk16(static_cast<size_t>(ring) * kvd, 0), rv16(rk16.size(), 0);
        for (size_t i = 0; i < lk.size(); ++i) { lk16[i] = f32_to_f16(lk[i]); lv16[i] = f32_to_f16(lv[i]); }
        for (int p = std::max(0, n_pos - ring); p < pos0; ++p) {
            std::copy_n(lk16.begin() + static_cast<size_t>(p) * kvd, kvd, rk16.begin() + static_cast<size_t>(p & mask) * kvd);
            std::copy_n(lv16.begin() + static_cast<size_t>(p) * kvd, kvd, rv16.begin() + static_cast<size_t>(p & mask) * kvd);
        }
        CUDA_CHECK(cudaMemcpy(kr, rk16.data(), rk16.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(vr, rv16.data(), rv16.size() * 2, cudaMemcpyHostToDevice));
        cuda::launch_head_post(din, B, stride, nq, nkv, dqn, dkn, 1e-6f, 1e4f, 0, dctl, 0, dq1, kr, vr, st, mask);
        cuda::launch_head_post(din, B, stride, nq, nkv, dqn, dkn, 1e-6f, 1e4f, 0, dctl, 0, dq2, kl, vl, st);
        CUDA_CHECK(cudaDeviceSynchronize());
        // the block rows' keys / values (from head_post) join the linear reference arrays
        auto kl_h = dev_download(reinterpret_cast<uint16_t*>(kl), static_cast<size_t>(n_pos) * kvd);
        auto vl_h = dev_download(reinterpret_cast<uint16_t*>(vl), static_cast<size_t>(n_pos) * kvd);
        auto kr_h = dev_download(reinterpret_cast<uint16_t*>(kr), static_cast<size_t>(ring) * kvd);
        auto vr_h = dev_download(reinterpret_cast<uint16_t*>(vr), static_cast<size_t>(ring) * kvd);
        bool hp_ok = dev_download(dq1, B * qd) == dev_download(dq2, B * qd);
        for (int r = 0; r < B; ++r) {
            const size_t lo = static_cast<size_t>(pos0 + r) * kvd, ro = static_cast<size_t>((pos0 + r) & mask) * kvd;
            hp_ok &= std::equal(kl_h.begin() + lo, kl_h.begin() + lo + kvd, kr_h.begin() + ro) &&
                     std::equal(vl_h.begin() + lo, vl_h.begin() + lo + kvd, vr_h.begin() + ro);
            std::copy_n(kl_h.begin() + lo, kvd, lk16.begin() + lo);
            std::copy_n(vl_h.begin() + lo, kvd, lv16.begin() + lo);
        }
        const std::vector<float> q = dev_download(dq1, B * qd);
        for (int q_row0 : {0, 1}) {
            const int n_q = B - q_row0;
            float *o, *part; block_q8_1* oq; float2* meta;
            CUDA_CHECK(cudaMalloc(&o, n_q * qd * 4)); CUDA_CHECK(cudaMalloc(&oq, n_q * qd / 32 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&part, static_cast<size_t>(n_q) * qd * cuda::kDraftAttnSplits * 4));
            CUDA_CHECK(cudaMalloc(&meta, static_cast<size_t>(n_q) * nq * cuda::kDraftAttnSplits * sizeof(float2)));
            cuda::launch_draft_attn_dev(dq1 + q_row0 * qd, kr, vr, o, oq, part, meta, cuda::kDraftAttnSplits, n_q, B, nq, nkv,
                                        dctl, true, n_swa, st, q_row0, mask);
            CUDA_CHECK(cudaDeviceSynchronize());
            const std::vector<float> got = dev_download(o, n_q * qd);
            double err = 0.0;
            for (int qi = 0; qi < n_q; ++qi) {
                const int qpos = pos0 + q_row0 + qi, lo = std::max(0, qpos - n_swa + 1);
                for (int h = 0; h < nq; ++h) {
                    const int hk = h / (nq / nkv);
                    const float* qv = q.data() + (static_cast<size_t>(q_row0 + qi) * nq + h) * HD;
                    std::vector<double> s(n_pos - lo);
                    double mx = -1e300;
                    for (int j = lo; j < n_pos; ++j) {
                        double a = 0.0;
                        for (int d = 0; d < HD; ++d) a += qv[d] * host_fp16_to_fp32(lk16[(static_cast<size_t>(j) * nkv + hk) * HD + d]);
                        s[j - lo] = a / std::sqrt(static_cast<double>(HD));
                        mx = std::max(mx, s[j - lo]);
                    }
                    double z = 0.0;
                    for (double& x : s) { x = std::exp(x - mx); z += x; }
                    for (int d = 0; d < HD; ++d) {
                        double a = 0.0;
                        for (int j = lo; j < n_pos; ++j) a += s[j - lo] * host_fp16_to_fp32(lv16[(static_cast<size_t>(j) * nkv + hk) * HD + d]);
                        err = std::max(err, std::fabs(a / z - got[(static_cast<size_t>(qi) * nq + h) * HD + d]));
                    }
                }
            }
            const bool ok = hp_ok && err < 1e-4;
            printf("[Test DFlash2 ring SWA pos0=%d q_row0=%d] head_post ring==linear=%d attn max_abs=%.2e %s\n", pos0, q_row0,
                   (int)hp_ok, err, pass_fail(ok));
            for (void* p : std::initializer_list<void*>{o, oq, part, meta}) cudaFree(p);
        }
        for (void* p : std::initializer_list<void*>{din, dqn, dkn, dq1, dq2, kr, vr, kl, vl, dctl}) cudaFree(p);
    }
}

// GroupedDynamicCausalConv (prepare and finish stages) vs a CPU FP32 reference, Q8_1 output bitwise equal to
// quantize_q8_1 of its f32 output
static void test_dflash2_dyn_conv(std::mt19937& rng, std::uniform_real_distribution<float>& dist) {
    cudaStream_t st = 0;
    const int B = 8, E = 2304, group = 16, G = E / group, G4 = 4 * G;
    std::vector<float> hin(B * E), hdyn(B * G4), hbase(4 * E);
    for (auto& v : hin) v = 2.0f * dist(rng);
    for (auto& v : hdyn) v = 0.5f * dist(rng);
    for (auto& v : hbase) v = 0.5f * dist(rng);
    float* din = dev_upload(hin);
    float* ddyn = dev_upload(hdyn);
    float* dbase = dev_upload(hbase);
    float* dout; block_q8_1 *q1, *q2;
    CUDA_CHECK(cudaMalloc(&dout, B * E * 4));
    CUDA_CHECK(cudaMalloc(&q1, B * E / 32 * sizeof(block_q8_1))); CUDA_CHECK(cudaMalloc(&q2, B * E / 32 * sizeof(block_q8_1)));
    for (int stage = 0; stage < 2; ++stage) {
        cuda::launch_dyn_conv(din, ddyn + stage * 2 * G, G4, dbase + stage * 2 * E, B, E, group, dout, q1, st);
        cuda::launch_quantize_q8_1(dout, q2, E, B, st);
        CUDA_CHECK(cudaDeviceSynchronize());
        const std::vector<float> got = dev_download(dout, B * E);
        double err = 0.0;
        for (int r = 0; r < B; ++r) {
            for (int e = 0; e < E; ++e) {
                double o = 0.0;
                for (int tap = 0; tap < 2; ++tap) {
                    if (r - tap < 0) continue;
                    const double k = hbase[(stage * 2 + tap) * E + e] + hdyn[r * G4 + stage * 2 * G + tap * G + e / group];
                    o += k * hin[(r - tap) * E + e];
                }
                err = std::max(err, std::fabs(o - got[r * E + e]));
            }
        }
        auto b1 = dev_download(reinterpret_cast<uint8_t*>(q1), B * E / 32 * sizeof(block_q8_1));
        auto b2 = dev_download(reinterpret_cast<uint8_t*>(q2), B * E / 32 * sizeof(block_q8_1));
        printf("[Test DFlash2 dyn_conv %s] max_abs=%.2e q8_bitwise=%d %s\n", stage ? "finish" : "prepare", err, (int)(b1 == b2),
               pass_fail(err < 1e-5 && b1 == b2));
    }
    for (void* p : std::initializer_list<void*>{din, ddyn, dbase, dout, q1, q2}) cudaFree(p);
}

// Exact top-16 over the real vocab (rows padded to 201024) vs a CPU sort, with the winners crowded into one segment
// (where the per-slice top-4 launch_topk_rows loses most of them) and tied values; then the CandidateSelector walk
// (after_correction, softcap 30) over 7 slots, each slot's predecessor being the previous slot's pick, vs CPU.
static void test_dflash2_topk16_selector(std::mt19937& rng, std::uniform_real_distribution<float>& dist) {
    cudaStream_t st = 0;
    const int rows = 7, V = 200058, stride = 201024, K = 16, R = 256, nseg = cuda::kTopk16Seg;
    std::vector<float> lg(static_cast<size_t>(rows) * stride, 0.0f);
    for (int r = 0; r < rows; ++r) {
        float* x = lg.data() + static_cast<size_t>(r) * stride;
        for (int i = 0; i < V; ++i) x[i] = 8.0f * dist(rng);
        for (int i = V; i < stride; ++i) x[i] = 1000.0f; // padding beyond n must never be picked
        if (r % 2 == 0) for (int i = 0; i < 20; ++i) x[5000 + 7 * i] = 20.0f + 0.25f * i;  // one crowded segment
        if (r == 1) for (int i = 0; i < 6; ++i) x[100 + 31 * i * 1000] = 30.0f;               // ties across segments
        if (r == 3) x[V - 1] = 40.0f;                                                        // last valid id
    }
    float* dl = dev_upload(lg);
    float *cv, *ov, *cv4; int32_t *ci, *oi, *ci4, *oi4; float* ov4;
    CUDA_CHECK(cudaMalloc(&cv, rows * nseg * 16 * 4)); CUDA_CHECK(cudaMalloc(&ci, rows * nseg * 16 * 4));
    CUDA_CHECK(cudaMalloc(&ov, rows * K * 4)); CUDA_CHECK(cudaMalloc(&oi, rows * K * 4));
    CUDA_CHECK(cudaMalloc(&cv4, rows * 512 * 4)); CUDA_CHECK(cudaMalloc(&ci4, rows * 512 * 4));
    CUDA_CHECK(cudaMalloc(&ov4, rows * K * 4)); CUDA_CHECK(cudaMalloc(&oi4, rows * K * 4));
    cuda::launch_topk16_rows(dl, stride, rows, V, K, cv, ci, oi, ov, st);
    cuda::launch_topk_rows(dl, stride, rows, V, K, cv4, ci4, oi4, ov4, st);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto gi = dev_download(oi, rows * K), gi4 = dev_download(oi4, rows * K);
    const auto gv = dev_download(ov, rows * K);
    bool top_ok = true;
    int approx_miss = 0;
    std::vector<int32_t> ref_i(rows * K);
    for (int r = 0; r < rows; ++r) {
        std::vector<int32_t> ord(V);
        std::iota(ord.begin(), ord.end(), 0);
        const float* x = lg.data() + static_cast<size_t>(r) * stride;
        std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](int a, int b) { return x[a] > x[b] || (x[a] == x[b] && a < b); });
        for (int k = 0; k < K; ++k) {
            ref_i[r * K + k] = ord[k];
            top_ok &= gi[r * K + k] == ord[k] && gv[r * K + k] == x[ord[k]];
        }
        std::vector<int32_t> a(gi4.begin() + r * K, gi4.begin() + (r + 1) * K), b(ord.begin(), ord.begin() + K);
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        std::vector<int32_t> common;
        std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(common));
        approx_miss += K - static_cast<int>(common.size());
    }
    printf("[Test DFlash2 topk16 exact (7 rows of %d, crowded segment + ties)] exact=%d (per-slice top-4 topk_rows misses "
           "%d of %d) %s\n", V, (int)top_ok, approx_miss, rows * K, pass_fail(top_ok));

    // selector over a small codebook vocabulary (ids < Vc), unary = the rows' candidates rescaled into the softcap range
    const int Vc = 4096;
    std::vector<uint16_t> pc(static_cast<size_t>(Vc) * R), sc(pc.size());
    for (auto& v : pc) v = f32_to_f16(dist(rng));
    for (auto& v : sc) v = f32_to_f16(dist(rng));
    std::vector<float> hp(rows * R), unary(rows * K);
    std::vector<int32_t> cand(rows * K);
    for (auto& v : hp) v = 1.5f * dist(rng);
    for (int i = 0; i < rows * K; ++i) { cand[i] = (ref_i[i] * 7 + i) % Vc; unary[i] = 10.0f + 6.0f * dist(rng); }
    half* dpc = reinterpret_cast<half*>(dev_upload(pc));
    half* dsc = reinterpret_cast<half*>(dev_upload(sc));
    float* dhp = dev_upload(hp);
    float* dun = dev_upload(unary);
    int32_t* dcand = dev_upload(cand);
    const int32_t anchor = 1234;
    cuda::DraftCtl c; c.anchor = anchor;
    cuda::DraftCtl* dctl; CUDA_CHECK(cudaMalloc(&dctl, sizeof(c)));
    cuda::launch_set_draft_ctl(dctl, c, st);
    float *dscores, *dq, *dconf; int32_t *dtok, *dids;
    CUDA_CHECK(cudaMalloc(&dscores, K * 4)); CUDA_CHECK(cudaMalloc(&dq, rows * K * 4)); CUDA_CHECK(cudaMalloc(&dconf, rows * 4));
    CUDA_CHECK(cudaMalloc(&dtok, rows * 4)); CUDA_CHECK(cudaMalloc(&dids, rows * K * 4));
    PackedWeight unused;
    for (int s = 0; s < rows; ++s) {
        const int32_t* prev = s == 0 ? reinterpret_cast<const int32_t*>(dctl) : dtok + s - 1;
        cuda::launch_selector_scores(dpc, dsc, dhp + s * R, R, prev, dcand + s * K, dun + s * K, K, dscores, st);
        cuda::launch_rescore_finalize(unused, dcand + s * K, dscores, K, nullptr, true, 30.0f, dctl, s, nullptr, dtok + s,
                                      dids + s * K, dq + s * K, dconf + s, st);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto gtok = dev_download(dtok, rows), gids = dev_download(dids, rows * K);
    const auto gq = dev_download(dq, rows * K), gconf = dev_download(dconf, rows);
    bool sel_ok = true;
    double qerr = 0.0;
    int32_t prev = anchor;
    for (int s = 0; s < rows; ++s) {
        std::vector<double> score(K);
        for (int k = 0; k < K; ++k) {
            double corr = 0.0;
            for (int r = 0; r < R; ++r) {
                corr += static_cast<double>(host_fp16_to_fp32(pc[static_cast<size_t>(prev) * R + r])) * hp[s * R + r] *
                        host_fp16_to_fp32(sc[static_cast<size_t>(cand[s * K + k]) * R + r]);
            }
            score[k] = 30.0 * std::tanh((unary[s * K + k] + corr) / 30.0);
        }
        std::vector<int> ord(K);
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return score[a] > score[b]; });
        double z = 0.0;
        for (int k = 0; k < K; ++k) z += std::exp(score[k] - score[ord[0]]);
        const int32_t pick = cand[s * K + ord[0]];
        sel_ok &= gtok[s] == pick;
        for (int j = 0; j < K; ++j) {
            sel_ok &= gids[s * K + j] == cand[s * K + ord[j]];
            qerr = std::max(qerr, std::fabs(gq[s * K + j] - std::exp(score[ord[j]] - score[ord[0]]) / z));
        }
        qerr = std::max(qerr, std::fabs(gconf[s] - 1.0 / z));
        prev = gtok[s]; // the walk continues from the GPU's pick (equal to the reference's when sel_ok)
    }
    printf("[Test DFlash2 CandidateSelector after_correction softcap=30 (7-slot walk)] tokens+order=%d q/conf max_err=%.2e %s\n",
           (int)sel_ok, qerr, pass_fail(sel_ok && qerr < 1e-5));
    for (void* p : std::initializer_list<void*>{dl, cv, ci, ov, oi, cv4, ci4, ov4, oi4, dpc, dsc, dhp, dun, dcand, dctl, dscores,
                                                dq, dconf, dtok, dids}) {
        cudaFree(p);
    }
}

// build_target_dist == full-sort sample_host semantics
static void test_build_target_dist() {
    std::mt19937_64 r64(7);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    const int V = 200058;
    std::vector<float> lg(V);
    for (auto& v : lg) v = nd(r64);
    lg[123] = 25.0f; lg[456] = 24.0f; lg[789] = 23.5f;
    const SamplerParams cases[] = {
        {0.7f, 0, 0.9f, 0.0f, 1}, {1.0f, 40, 1.0f, 0.0f, 1}, {0.8f, 0, 1.0f, 0.05f, 1},
        {1.2f, 100, 0.95f, 0.02f, 1}, {3.0f, 0, 0.5f, 0.0f, 1}, {0.0f, 0, 1.0f, 0.0f, 1}};
    bool ok = true;
    double worst = 0.0;
    for (const auto& sp : cases) {
        SparseDist d;
        build_target_dist(lg.data(), V, sp, d);
        if (sp.temperature <= 0.0f) { ok &= d.ids.size() == 1 && d.ids[0] == 123; continue; }
        std::vector<int32_t> rid; std::vector<double> rpr;
        ref_target_dist(lg, sp, rid, rpr);
        ok &= d.ids == rid;
        for (size_t i = 0; i < std::min(rid.size(), d.ids.size()); ++i) worst = std::max(worst, std::fabs(d.probs[i] - rpr[i]));
    }
    printf("[Test build_target_dist vs sample_host (6 configs)] max_prob_err=%.2e %s\n", worst, pass_fail(ok && worst < 1e-6));
}

// Vectorized prefill dequant / f32 -> f16 conversion: bitwise equal to the scalar kernels
static void test_vectorized_dequant() {
    std::mt19937 rq(5);
    const int64_t M = 384, K = 2304;
    const int64_t qrb = K, drb_q8 = (K / 32) * 2;
    std::vector<int8_t> q8(M * qrb);
    for (auto& v : q8) v = static_cast<int8_t>(rq() & 0xFF);
    std::vector<uint16_t> d8(M * drb_q8 / 2);
    for (auto& v : d8) v = f32_to_f16(std::ldexp(static_cast<float>(rq() % 2000) / 1000.0f - 1.0f, -static_cast<int>(rq() % 20)));
    const int64_t qrb4 = K / 2, drb4 = K / 16;
    std::vector<uint8_t> q4(M * qrb4), d4(M * drb4);
    for (auto& v : q4) v = static_cast<uint8_t>(rq() & 0xFF);
    for (auto& v : d4) v = static_cast<uint8_t>(rq() & 0xFF);
    auto* dq8 = dev_upload(q8);
    auto* dd8 = dev_upload(d8);
    auto* dq4 = dev_upload(q4);
    auto* dd4 = dev_upload(d4);
    half *o1 = nullptr, *o2 = nullptr;
    CUDA_CHECK(cudaMalloc(&o1, M * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&o2, M * K * sizeof(half)));
    PackedWeight w;
    w.M = M; w.K = K;
    dim3 rg(static_cast<unsigned int>(M), static_cast<unsigned int>((K + 255) / 256));
    bool ok8, ok4, okc = true;
    {
        w.type = QuantType::SOA_Q8_0; w.qs = dq8; w.scales = dd8; w.qs_row_bytes = qrb; w.d_row_bytes = drb_q8;
        cuda::launch_dequantize_to_f16(w, 0, o1, nullptr);
        ref_dequant_q8_0<<<rg, 256>>>(dq8, reinterpret_cast<const half*>(dd8), o2, M, K, qrb, drb_q8 / 2);
        ok8 = dev_download(reinterpret_cast<uint16_t*>(o1), M * K) == dev_download(reinterpret_cast<uint16_t*>(o2), M * K);
    }
    {
        w.type = QuantType::SOA_NVFP4; w.qs = dq4; w.scales = dd4; w.qs_row_bytes = qrb4; w.d_row_bytes = drb4;
        cuda::launch_dequantize_to_f16(w, 0, o1, nullptr);
        ref_dequant_nvfp4<<<rg, 256>>>(dq4, dd4, o2, M, K, qrb4, drb4);
        ok4 = dev_download(reinterpret_cast<uint16_t*>(o1), M * K) == dev_download(reinterpret_cast<uint16_t*>(o2), M * K);
    }
    for (int64_t n : {M * K, int64_t(1001), int64_t(3)}) {
        std::vector<float> xf(n);
        std::normal_distribution<float> nd(0.0f, 30.0f);
        for (auto& v : xf) v = nd(rq);
        xf[0] = 70000.0f; if (n > 1) xf[1] = 1e-7f;
        float* dx = dev_upload(xf);
        cuda::launch_f32_to_f16(dx, o1, n, nullptr);
        ref_f32_to_f16<<<static_cast<unsigned int>((n + 255) / 256), 256>>>(dx, o2, n);
        okc &= dev_download(reinterpret_cast<uint16_t*>(o1), n) == dev_download(reinterpret_cast<uint16_t*>(o2), n);
        cudaFree(dx);
    }
    printf("[Test vectorized dequant] q8_0_bitwise=%d nvfp4_bitwise=%d f32_to_f16_bitwise=%d %s\n", (int)ok8, (int)ok4,
           (int)okc, pass_fail(ok8 && ok4 && okc));
    for (void* p : std::initializer_list<void*>{dq8, dd8, dq4, dd4, o1, o2}) cudaFree(p);
}

// Multi-CTA GPU stochastic sampler vs build_target_dist (empirical TV over N draws, position-seeded RNG)
static void test_gpu_stochastic_sampler() {
    const int V = 200058;
    std::mt19937_64 r64(11);
    std::normal_distribution<float> nd(0.0f, 3.0f), nd1(0.0f, 1.0f);
    std::vector<float> peaked(V), flat(V);
    for (int i = 0; i < V; ++i) { peaked[i] = nd(r64); flat[i] = nd(r64); }
    for (int j = 0; j < 60; ++j) peaked[(j * 3331 + 17) % V] = 18.0f + 1.6f * nd1(r64);
    struct Case { const char* name; SamplerParams sp; const std::vector<float>* lg; bool binned; };
    const Case cases[] = {
        {"t0.7 p0.9 minp0.05", {0.7f, 0, 0.9f, 0.05f, 99}, &peaked, false},
        {"t1.0 k40", {1.0f, 40, 1.0f, 0.0f, 99}, &peaked, false},
        {"t0.8 full softmax", {0.8f, 0, 1.0f, 0.0f, 99}, &peaked, false},
        {"t0.8 minp0.05", {0.8f, 0, 1.0f, 0.05f, 99}, &peaked, false},
        {"t1.2 k100 p0.95 minp0.02", {1.2f, 100, 0.95f, 0.02f, 99}, &peaked, false},
        {"t0.7 p0.9", {0.7f, 0, 0.9f, 0.0f, 99}, &peaked, false},
        {"t5.0 p0.9 flat (fallback)", {5.0f, 0, 0.9f, 0.0f, 99}, &flat, true},
        {"t2.0 k8000 p0.9 flat (fallback)", {2.0f, 8000, 0.9f, 0.0f, 99}, &flat, true},
    };
    float* dl = nullptr;
    int32_t *dtok = nullptr, *dpos = nullptr;
    void* dss = nullptr;
    CUDA_CHECK(cudaMalloc(&dl, V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dtok, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dpos, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dss, cuda::gpu_sampler_scratch_bytes()));
    CUDA_CHECK(cudaMemset(dss, 0, cuda::gpu_sampler_scratch_bytes()));
    CUDA_CHECK(cudaMemset(dpos, 0, sizeof(int32_t)));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (const auto& c : cases) {
        const SamplerParams& sp = c.sp;
        SparseDist ref;
        build_target_dist(c.lg->data(), V, sp, ref);
        CUDA_CHECK(cudaMemcpy(dl, c.lg->data(), V * sizeof(float), cudaMemcpyHostToDevice));
        // bucket of each token: support index (or rank bin when binned), last bucket = outside the support
        const int nb = c.binned ? 5 : static_cast<int>(ref.ids.size()); // 5 rank bins: binomial noise of TV ~0.006 at N=20k
        std::vector<int> bucket(V, nb);
        std::vector<double> pref(nb + 1, 0.0);
        for (size_t i = 0; i < ref.ids.size(); ++i) {
            const int b = c.binned ? static_cast<int>(i * nb / ref.ids.size()) : static_cast<int>(i);
            bucket[ref.ids[i]] = b;
            pref[b] += ref.probs[i];
        }
        const int N = c.binned ? 20000 : 100000;
        std::vector<int32_t> toks(N);
        cudaEventRecord(e0);
        for (int it = 0; it < N; ++it) {
            cuda::launch_softcap_and_sample(dl, V, 1, 0.0f, sp.temperature, sp.top_k, sp.top_p, sp.min_p, sp.seed,
                                            dtok, dpos, true, nullptr, nullptr, dss);
            CUDA_CHECK(cudaMemcpyAsync(&toks[it], dtok, sizeof(int32_t), cudaMemcpyDeviceToHost, nullptr));
        }
        cudaEventRecord(e1);
        CUDA_CHECK(cudaDeviceSynchronize());
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        // kernel-only time of the 4 launches
        const int NT = 200;
        cudaEventRecord(e0);
        for (int it = 0; it < NT; ++it) {
            cuda::launch_softcap_and_sample(dl, V, 1, 0.0f, sp.temperature, sp.top_k, sp.top_p, sp.min_p, sp.seed,
                                            dtok, dpos, true, nullptr, nullptr, dss);
        }
        cudaEventRecord(e1);
        CUDA_CHECK(cudaDeviceSynchronize());
        float ms2 = 0.0f;
        cudaEventElapsedTime(&ms2, e0, e1);
        const double us = 1000.0 * ms2 / NT;
        std::vector<double> f(nb + 1, 0.0);
        for (int32_t t : toks) f[bucket[t]] += 1.0;
        double tv = 0.0;
        for (int b = 0; b <= nb; ++b) tv += std::fabs(f[b] / N - pref[b]);
        tv *= 0.5;
        const bool fast = c.binned || us < 100.0;
        printf("[Test GPU sampler %s] support=%zu N=%d tv=%.4f %.1f us/sample %s\n", c.name, ref.ids.size(), N, tv,
               us, pass_fail(tv < 0.015 && fast));
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    for (void* p : std::initializer_list<void*>{dl, dtok, dpos, dss}) cudaFree(p);
}

// launch_speculative_verify on one logits row replicated over the block's rows (padding columns poisoned): every
// row r < d is an independent accept / residual trial of a draft x ~ q, row d a bonus sample. Each trial's output
// must be distributed as build_target_dist's p, the acceptance rate must be sum_x min(q(x), p(x)).
struct SpecVerifyBench {
    static constexpr int kV = 200058;
    static constexpr int64_t kStride = 201024;
    static constexpr int kRows = cuda::kSpecVerifyMaxRows;
    float* dl = nullptr;
    int32_t* darg = nullptr;
    cuda::SpecVerifyRequest* dreq = nullptr;
    cuda::SpecVerifyResult* dres = nullptr;
    void* dscr = nullptr;
    cuda::SpecVerifyRequest req{};
    cuda::SpecVerifyResult res{};
    SpecVerifyBench() {
        const size_t sb = cuda::gpu_spec_verify_scratch_bytes(kRows);
        CUDA_CHECK(cudaMalloc(&dl, kRows * kStride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&darg, kRows * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dreq, sizeof(req)));
        CUDA_CHECK(cudaMalloc(&dres, sizeof(res)));
        CUDA_CHECK(cudaMalloc(&dscr, sb));
        CUDA_CHECK(cudaMemset(dscr, 0, sb));
    }
    ~SpecVerifyBench() {
        for (void* p : std::initializer_list<void*>{dl, darg, dreq, dres, dscr}) cudaFree(p);
    }
    // rows[r] (kV values) at row r; columns kV..kStride get a huge logit the kernels must never read
    void set_rows(const std::vector<const std::vector<float>*>& rows) {
        std::vector<float> h(kStride, 1e9f);
        std::vector<int32_t> am(kRows, 0);
        for (int r = 0; r < kRows; ++r) {
            const std::vector<float>& src = *rows[std::min<size_t>(r, rows.size() - 1)];
            std::copy(src.begin(), src.end(), h.begin());
            CUDA_CHECK(cudaMemcpy(dl + r * kStride, h.data(), kStride * sizeof(float), cudaMemcpyHostToDevice));
            am[r] = static_cast<int32_t>(std::max_element(src.begin(), src.end()) - src.begin());
        }
        CUDA_CHECK(cudaMemcpy(darg, am.data(), kRows * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    void run(int d, const SamplerParams& sp, bool given_argmax, cudaStream_t st = nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(dreq, &req, sizeof(req), cudaMemcpyHostToDevice, st));
        cuda::launch_speculative_verify(dl, kV, kStride, given_argmax ? darg : nullptr, d, sp.temperature, sp.top_k,
                                        sp.top_p, sp.min_p, dreq, dres, dscr, st);
        CUDA_CHECK(cudaMemcpyAsync(&res, dres, sizeof(res), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
    }
};

// TV between the sampled tokens and p over buckets: the first 64 support ids (score order) one each, the rest of
// the support in 4 rank bins, and one bucket for everything outside the support.
static SparseDist spec_verify_by_prob(const SparseDist& p) {
    std::vector<size_t> ord(p.ids.size());
    std::iota(ord.begin(), ord.end(), size_t{0});
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return p.probs[a] > p.probs[b]; });
    SparseDist o;
    for (size_t i : ord) { o.ids.push_back(p.ids[i]); o.probs.push_back(p.probs[i]); }
    return o;
}

static double spec_verify_tv(const SparseDist& p_any, const std::vector<int32_t>& toks) {
    const SparseDist p = spec_verify_by_prob(p_any);
    const int head = std::min<int>(32, static_cast<int>(p.ids.size()));
    const int tail = static_cast<int>(p.ids.size()) - head;
    const int nb = head + (tail > 0 ? 4 : 0);
    std::unordered_map<int32_t, int> bucket;
    std::vector<double> pref(nb + 1, 0.0), f(nb + 1, 0.0);
    for (size_t i = 0; i < p.ids.size(); ++i) {
        const int ii = static_cast<int>(i);
        const int b = ii < head ? ii : head + static_cast<int>(static_cast<int64_t>(ii - head) * 4 / tail);
        bucket[p.ids[i]] = b;
        pref[b] += p.probs[i];
    }
    for (int32_t t : toks) {
        auto it = bucket.find(t);
        f[it == bucket.end() ? nb : it->second] += 1.0;
    }
    double tv = 0.0;
    for (int b = 0; b <= nb; ++b) tv += std::fabs(f[b] / static_cast<double>(toks.size()) - pref[b]);
    return 0.5 * tv;
}

// q of a target p: the most likely support ids flattened (q ~ sqrt p) plus n_out tokens of the row the target never emits
static SparseDist spec_verify_q(const SparseDist& p_any, const std::vector<float>& row, int head_max, int n_out) {
    const SparseDist p = spec_verify_by_prob(p_any);
    SparseDist q;
    const int head = std::min<int>(head_max, static_cast<int>(p.ids.size()));
    for (int i = 0; i < head; ++i) { q.ids.push_back(p.ids[i]); q.probs.push_back(std::sqrt(p.probs[i])); }
    std::vector<int32_t> by_logit(row.size());
    std::iota(by_logit.begin(), by_logit.end(), 0);
    std::partial_sort(by_logit.begin(), by_logit.begin() + n_out, by_logit.end(),
                      [&](int32_t a, int32_t b) { return row[a] < row[b]; });
    for (int i = 0; i < n_out; ++i) { q.ids.push_back(by_logit[i]); q.probs.push_back(0.01f); }
    double tot = 0.0;
    for (float v : q.probs) tot += v;
    for (float& v : q.probs) v = static_cast<float>(v / tot);
    return q;
}

struct SpecVerifyTrials {
    std::vector<int32_t> draft_out, bonus_out;
    int accepted = 0, fallbacks = 0;
    int bad = 0; // accepted rows whose sample_tok is not x, or accepted tokens outside p's support
};

// n_launch blocks of d drafts x ~ q (the same q on every row); the outputs of the draft rows and of the bonus row
static SpecVerifyTrials spec_verify_trials(SpecVerifyBench& bench, std::mt19937_64& rng, const SamplerParams& sp,
                                           const SparseDist& q, int d, int n_launch, bool given_argmax,
                                           const SparseDist* p_support) {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    SpecVerifyTrials t;
    for (int it = 0; it < n_launch; ++it) {
        for (int r = 0; r < d; ++r) {
            bench.req.draft_tok[r] = q.sample(uni(rng));
            bench.req.q_len[r] = static_cast<int32_t>(q.ids.size());
            std::copy(q.ids.begin(), q.ids.end(), bench.req.q_ids[r]);
            std::copy(q.probs.begin(), q.probs.end(), bench.req.q_probs[r]);
        }
        for (int r = 0; r <= d; ++r) bench.req.row_seeds[r] = rng();
        bench.run(d, sp, given_argmax);
        for (int r = 0; r <= d; ++r) {
            if (bench.res.fallback[r]) { ++t.fallbacks; continue; }
            const bool acc = r < d && bench.res.accepted_flag[r];
            const int32_t out = bench.res.sample_tok[r];
            if (acc && (out != bench.req.draft_tok[r] || (p_support && p_support->prob_of(out) == 0.0f))) ++t.bad;
            (r < d ? t.draft_out : t.bonus_out).push_back(out);
            t.accepted += acc;
        }
    }
    return t;
}

static void test_gpu_speculative_verify() {
    using B = SpecVerifyBench;
    const int V = B::kV;
    SpecVerifyBench bench;
    std::mt19937_64 r64(2026);
    std::normal_distribution<float> nd(0.0f, 3.0f), nd1(0.0f, 1.0f);
    // sparse: 60 strong tokens over a N(0, 3) floor; fat tail: 400 mid-strength tokens and no clear winner
    std::vector<float> sparse(V), fat(V), flat(V);
    for (int i = 0; i < V; ++i) { sparse[i] = nd(r64); fat[i] = nd(r64); flat[i] = 0.3f * nd(r64); }
    for (int j = 0; j < 60; ++j) sparse[(j * 3331 + 17) % V] = 18.0f + 1.6f * nd1(r64);
    for (int j = 0; j < 400; ++j) fat[(j * 487 + 5) % V] = 11.0f + 1.2f * nd1(r64);

    struct Case { const char* name; SamplerParams sp; };
    const Case cases[] = {
        {"t0.7 p0.9 (sorted)", {0.7f, 0, 0.9f, 0.0f, 1}},
        {"t0.8 k20 minp0.02 (sorted)", {0.8f, 20, 1.0f, 0.02f, 1}},
        {"t0.9 full vocab (full)", {0.9f, 0, 1.0f, 0.0f, 1}},
        {"t0.8 minp0.05 (full)", {0.8f, 0, 1.0f, 0.05f, 1}},
    };
    const int d = 15;
    const int n_launch = 60000 / d + 1; // >= 60000 draft trials per case
    for (const std::vector<float>* row : {&sparse, &fat}) {
        bench.set_rows({row});
        for (const Case& c : cases) {
            SparseDist p;
            build_target_dist(row->data(), V, c.sp, p);
            const SparseDist q = spec_verify_q(p, *row, 56, 8);
            double exp_acc = 0.0;
            for (size_t i = 0; i < q.ids.size(); ++i) exp_acc += std::min<double>(q.probs[i], p.prob_of(q.ids[i]));
            const SpecVerifyTrials t = spec_verify_trials(bench, r64, c.sp, q, d, n_launch, row == &sparse, &p);
            const double tv = spec_verify_tv(p, t.draft_out);
            const double acc = static_cast<double>(t.accepted) / static_cast<double>(t.draft_out.size());
            const bool ok = tv < 0.015 && std::fabs(acc - exp_acc) < 0.01 && t.fallbacks == 0 && t.bad == 0;
            printf("[Test GPU speculative verify %s %s] support=%zu N=%zu tv=%.4f accept=%.4f (expected %.4f) "
                   "fallbacks=%d %s\n", row == &sparse ? "sparse" : "fat-tail", c.name, p.ids.size(), t.draft_out.size(),
                   tv, acc, exp_acc, t.fallbacks, pass_fail(ok));
        }
    }

    // Bonus row marginal: d = 0 blocks, one sample of p each
    bench.set_rows({&fat});
    for (const Case& c : {cases[0], cases[2]}) {
        SparseDist p;
        build_target_dist(fat.data(), V, c.sp, p);
        const SpecVerifyTrials t = spec_verify_trials(bench, r64, c.sp, SparseDist{}, 0, 40000, true, nullptr);
        const double tv = spec_verify_tv(p, t.bonus_out);
        printf("[Test GPU speculative verify bonus row %s] N=%zu tv=%.4f %s\n", c.name, t.bonus_out.size(), tv,
               pass_fail(tv < 0.015 && t.fallbacks == 0));
    }

    // Edge cases on the sparse row (sorted and full path each):
    //   px == 0: a draft the target cannot emit (dropped by min_p / top_k) is never accepted, the output is p
    //   empty residual: q >= p on the whole support and x outside it, so every row rejects with r == 0 -> sample p
    bench.set_rows({&sparse});
    for (const SamplerParams& sp : {SamplerParams{0.7f, 5, 1.0f, 0.0f, 1}, SamplerParams{0.8f, 0, 1.0f, 0.3f, 1}}) {
        SparseDist p;
        build_target_dist(sparse.data(), V, sp, p);
        const int32_t outside = static_cast<int32_t>(std::min_element(sparse.begin(), sparse.end()) - sparse.begin());
        SparseDist q_out;
        q_out.ids = {outside};
        q_out.probs = {1.0f};
        const SpecVerifyTrials a = spec_verify_trials(bench, r64, sp, q_out, d, 400, true, &p);
        const double tva = spec_verify_tv(p, a.draft_out);
        SparseDist q_cover = p;
        for (float& v : q_cover.probs) v = std::min(1.0f, 2.0f * v);
        q_cover.ids.push_back(outside);
        q_cover.probs.push_back(1.0f); // x is always drawn from the last, p = 0 candidate
        SpecVerifyTrials b;
        for (int it = 0; it < 400; ++it) {
            for (int r = 0; r < d; ++r) {
                bench.req.draft_tok[r] = outside;
                bench.req.q_len[r] = static_cast<int32_t>(q_cover.ids.size());
                std::copy(q_cover.ids.begin(), q_cover.ids.end(), bench.req.q_ids[r]);
                std::copy(q_cover.probs.begin(), q_cover.probs.end(), bench.req.q_probs[r]);
            }
            for (int r = 0; r <= d; ++r) bench.req.row_seeds[r] = r64();
            bench.run(d, sp, false);
            for (int r = 0; r < d; ++r) {
                b.accepted += bench.res.accepted_flag[r];
                b.fallbacks += bench.res.fallback[r];
                b.draft_out.push_back(bench.res.sample_tok[r]);
            }
        }
        const double tvb = spec_verify_tv(p, b.draft_out);
        const char* path = sp.top_k > 0 ? "sorted k5" : "full minp0.3";
        printf("[Test GPU speculative verify px==0 guard %s] support=%zu accepted=%d tv=%.4f %s\n", path, p.ids.size(),
               a.accepted, tva, pass_fail(a.accepted == 0 && a.fallbacks == 0 && a.bad == 0 && tva < 0.02));
        printf("[Test GPU speculative verify empty residual %s] accepted=%d tv=%.4f %s\n", path, b.accepted, tvb,
               pass_fail(b.accepted == 0 && b.fallbacks == 0 && tvb < 0.02));
    }

    // Rows the candidate set cannot cut exactly report fallback (and nothing else); the full path never does.
    bench.set_rows({&flat});
    {
        int fb_sorted = 0, fb_full = 0;
        for (int r = 0; r <= d; ++r) {
            bench.req.row_seeds[r] = r64();
            bench.req.q_len[r] = 0;
        }
        for (const SamplerParams& sp : {SamplerParams{5.0f, 0, 0.9f, 0.0f, 1}, SamplerParams{2.0f, 8000, 0.9f, 0.0f, 1}}) {
            bench.run(d, sp, true);
            for (int r = 0; r <= d; ++r) fb_sorted += bench.res.fallback[r] == 1;
        }
        bench.run(d, SamplerParams{5.0f, 0, 1.0f, 0.0f, 1}, true);
        for (int r = 0; r <= d; ++r) fb_full += bench.res.fallback[r];
        // the scratch re-arms: the next sorted launch on a peaked row cuts on the GPU again
        bench.set_rows({&sparse});
        bench.run(d, cases[0].sp, true);
        int fb_after = 0;
        for (int r = 0; r <= d; ++r) fb_after += bench.res.fallback[r];
        printf("[Test GPU speculative verify flat-row fallback] sorted=%d/%d full=%d after=%d %s\n", fb_sorted, 2 * (d + 1),
               fb_full, fb_after, pass_fail(fb_sorted == 2 * (d + 1) && fb_full == 0 && fb_after == 0));
    }

    // Given argmax and the in-kernel max give the same verdicts; kernel time of one B = 8 block
    {
        bench.set_rows({&sparse, &fat});
        bool same = true;
        for (const Case& c : cases) {
            for (int r = 0; r < d; ++r) {
                bench.req.draft_tok[r] = bench.req.q_ids[r][0] = (r * 7919) % V;
                bench.req.q_len[r] = 1;
                bench.req.q_probs[r][0] = 0.5f;
            }
            for (int r = 0; r <= d; ++r) bench.req.row_seeds[r] = r64();
            bench.run(d, c.sp, true);
            const cuda::SpecVerifyResult a = bench.res;
            bench.run(d, c.sp, false);
            same &= std::memcmp(&a, &bench.res, sizeof(a)) == 0;
        }
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        const int NT = 200, d8 = 7;
        printf("[Test GPU speculative verify argmax given == in-kernel] %s\n", pass_fail(same));
        for (const Case& c : cases) {
            cudaEventRecord(e0);
            for (int it = 0; it < NT; ++it) {
                cuda::launch_speculative_verify(bench.dl, V, B::kStride, bench.darg, d8, c.sp.temperature, c.sp.top_k,
                                                c.sp.top_p, c.sp.min_p, bench.dreq, bench.dres, bench.dscr, nullptr);
            }
            cudaEventRecord(e1);
            CUDA_CHECK(cudaDeviceSynchronize());
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            const double us = 1000.0 * ms / NT;
            printf("[Test GPU speculative verify microbench B=8 %s] %.1f us/block %s\n", c.name, us, pass_fail(us < 1000.0));
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
}

// Exact speculative sampling: x ~ q, accept/residual must reproduce p (tokens with p > 0, q = 0 and q > 0, p = 0)
static void test_speculative_rejection_sampling() {
    SparseDist p, q;
    p.ids = {0, 1, 2, 3, 4, 5};
    p.probs = {0.30f, 0.25f, 0.20f, 0.15f, 0.07f, 0.03f};   // 4, 5 never drafted
    q.ids = {1, 0, 2, 6, 3};
    q.probs = {0.40f, 0.10f, 0.25f, 0.15f, 0.10f};          // 6 has p = 0
    std::mt19937_64 r(12345);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const int N = 100000;
    std::vector<double> freq(8, 0.0);
    int acc = 0;
    for (int i = 0; i < N; ++i) {
        const int32_t x = q.sample(uni(r));
        int32_t out = -1;
        acc += speculative_accept_token(p, q, x, r, &out);
        freq[out] += 1.0;
    }
    double tv = 0.0;
    for (int v = 0; v < 8; ++v) tv += std::fabs(freq[v] / N - p.prob_of(v));
    tv *= 0.5;
    double exp_acc = 0.0;
    for (size_t i = 0; i < q.ids.size(); ++i) exp_acc += std::min(q.probs[i], p.prob_of(q.ids[i]));
    printf("[Test speculative rejection sampling N=%d] tv=%.4f accept=%.4f (expected %.4f) %s\n", N, tv,
           static_cast<double>(acc) / N, exp_acc, pass_fail(tv < 0.015 && std::fabs(static_cast<double>(acc) / N - exp_acc) < 0.01));
    // block version over real-sized rows: first-token marginal must equal p_0
    const int V = 5000, d = 2;
    std::vector<float> rows(static_cast<size_t>(d + 1) * V);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : rows) v = -10.0f + nd(r);
    for (int row = 0; row <= d; ++row) {
        for (int j = 0; j < 20; ++j) rows[static_cast<size_t>(row) * V + (j * 241 + row * 17) % V] = 4.0f + 1.5f * nd(r);
    }
    SamplerParams sp; sp.temperature = 0.8f; sp.top_p = 0.95f;
    SparseDist p0;
    build_target_dist(rows.data(), V, sp, p0);
    SparseDist qs[2];
    for (int i = 0; i < d; ++i) { // a deliberately different proposal: top-8 of p_i, flattened
        SparseDist pi;
        build_target_dist(rows.data() + static_cast<size_t>(i) * V, V, sp, pi);
        for (int j = 0; j < 8 && j < static_cast<int>(pi.ids.size()); ++j) { qs[i].ids.push_back(pi.ids[j]); qs[i].probs.push_back(0.125f); }
    }
    std::vector<double> f0(V, 0.0);
    const int NB = 40000;
    for (int it = 0; it < NB; ++it) {
        int32_t dr[2] = {qs[0].sample(uni(r)), qs[1].sample(uni(r))};
        int32_t next = -1;
        const int n = speculative_accept_block(rows.data(), V, dr, qs, d, sp, r, &next);
        f0[n >= 1 ? dr[0] : next] += 1.0;
    }
    double tv0 = 0.0;
    for (int v = 0; v < V; ++v) tv0 += std::fabs(f0[v] / NB - p0.prob_of(v));
    tv0 *= 0.5;
    printf("[Test speculative_accept_block first-token marginal N=%d] tv=%.4f %s\n", NB, tv0, pass_fail(tv0 < 0.03));
}

// Masked (grammar / TokenPolicy) rows: -inf ids and ids outside `allowed` get exactly 0 mass, and one-slot
// rejection against a draft that puts most of its mass on masked ids still reproduces the masked target.
static void test_masked_speculative_rejection() {
    const int V = 3000;
    std::mt19937_64 r(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<float> row(V);
    for (auto& v : row) v = -8.0f + nd(r);
    for (int j = 0; j < 40; ++j) row[(j * 73) % V] = 3.0f + nd(r);
    const float ninf = -std::numeric_limits<float>::infinity();
    for (int j = 0; j < 10; ++j) row[(j * 73) % V] = ninf; // the 10 strongest-looking candidates are blocked
    std::vector<int32_t> allowed;
    for (int id = 0; id < V; id += 3) allowed.push_back(id); // grammar restriction: every third id
    const int N = 50000;
    for (int variant = 0; variant < 3; ++variant) {
        SamplerParams sp;
        sp.temperature = 0.7f;
        if (variant == 1) sp.top_p = 0.9f;
        if (variant == 2) { sp.top_k = 20; sp.min_p = 0.02f; }
        const std::vector<int32_t>* al = variant == 0 ? nullptr : &allowed;
        SparseDist p;
        std::vector<float> scratch;
        build_masked_target_dist(row.data(), V, al, sp, scratch, p);
        // reference: the same sampler over a row with masked ids removed (finite only)
        std::vector<float> ref_row(V, -1e30f);
        for (int id = 0; id < V; ++id) {
            const bool in = !al || id % 3 == 0;
            if (in && row[id] != ninf) ref_row[id] = row[id];
        }
        std::vector<double> pref(V, 0.0);
        {
            std::vector<int32_t> live;
            for (int id = 0; id < V; ++id) if (ref_row[id] > -1e29f) live.push_back(id);
            std::vector<float> sub(live.size());
            for (size_t k = 0; k < live.size(); ++k) sub[k] = ref_row[live[k]];
            std::vector<int32_t> rid;
            std::vector<double> rpr;
            ref_target_dist(sub, sp, rid, rpr);
            for (size_t k = 0; k < rid.size(); ++k) pref[live[rid[k]]] = rpr[k];
        }
        bool masked_zero = true;
        for (size_t k = 0; k < p.ids.size(); ++k) masked_zero &= pref[p.ids[k]] > 0.0 || p.probs[k] == 0.0f;
        for (size_t k = 0; k < p.ids.size(); ++k) masked_zero &= ref_row[p.ids[k]] > -1e29f;
        // draft: 70% on blocked / disallowed ids, 30% spread over the target's top ids
        SparseDist q;
        for (int j = 0; j < 10; ++j) { q.ids.push_back((j * 73) % V); q.probs.push_back(0.05f); }
        for (int j = 0; j < 20; ++j) { q.ids.push_back(1 + 3 * j); q.probs.push_back(0.01f); }
        for (int j = 0; j < 6 && j < static_cast<int>(p.ids.size()); ++j) {
            if (std::find(q.ids.begin(), q.ids.end(), p.ids[j]) == q.ids.end()) { q.ids.push_back(p.ids[j]); q.probs.push_back(0.05f); }
        }
        double qs = 0.0;
        for (float x : q.probs) qs += x;
        for (float& x : q.probs) x = static_cast<float>(x / qs);
        std::vector<double> f(V, 0.0);
        int masked_hits = 0;
        for (int i = 0; i < N; ++i) {
            const int32_t x = q.sample(uni(r));
            int32_t out = -1;
            speculative_accept_token(p, q, x, r, &out);
            f[out] += 1.0;
            masked_hits += pref[out] == 0.0;
        }
        double tv = 0.0;
        for (int v = 0; v < V; ++v) tv += std::fabs(f[v] / N - pref[v]);
        tv *= 0.5;
        printf("[Test masked speculative rejection variant=%d support=%zu N=%d] masked_hits=%d tv=%.4f %s\n", variant,
               p.ids.size(), N, masked_hits, tv, pass_fail(masked_zero && masked_hits == 0 && tv < 0.015));
    }
    // all-masked row: point mass on allowed[0], never NaN
    std::vector<float> dead(V, ninf);
    SparseDist pd;
    std::vector<float> scratch;
    SamplerParams sp; sp.temperature = 0.9f;
    const std::vector<int32_t> one = {42};
    build_masked_target_dist(dead.data(), V, &one, sp, scratch, pd);
    printf("[Test masked target dist all -inf] point_mass=%d %s\n", (int)(pd.ids.size() == 1 && pd.ids[0] == 42),
           pass_fail(pd.ids.size() == 1 && pd.ids[0] == 42 && pd.probs[0] == 1.0f));
}

// 4b'. Presence / frequency penalties: softcap_only -> apply_penalties -> sample(softcap 0) vs an FP32 host
//      reference of TokenPolicy::sample's arithmetic on the GPU-softcapped row (bitwise), host-value and
//      device-value (graph) launches, and a captured graph replayed with new n / params.
static void test_penalty_kernels() {
    const int V = 50000;
    const float cap = 30.0f;
    std::mt19937 rng(321);
    std::normal_distribution<float> nd(0.0f, 8.0f);
    std::vector<float> raw(V);
    for (auto& v : raw) v = nd(rng);
    // ids: repeated counts, an id < 0, an id >= V and a zero count (all ignored by the kernel)
    std::vector<int32_t> ids, cnts;
    std::uniform_int_distribution<int> ud(0, V - 1);
    for (int i = 0; i < 700; ++i) { ids.push_back(ud(rng)); cnts.push_back(1 + i % 5); }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    cnts.resize(ids.size());
    // the raw argmax gets a large count so the greedy pick moves
    const int32_t top = static_cast<int32_t>(std::max_element(raw.begin(), raw.end()) - raw.begin());
    if (std::find(ids.begin(), ids.end(), top) == ids.end()) { ids.push_back(top); cnts.push_back(7); }
    ids.push_back(-1); cnts.push_back(3);
    ids.push_back(V + 5); cnts.push_back(3);
    ids.push_back((top + 1) % V); cnts.push_back(0);
    const int n = static_cast<int>(ids.size());

    float *dl = nullptr, *dref = nullptr, *dscr = nullptr;
    int32_t *dtok = nullptr, *dpos = nullptr, *dn = nullptr;
    float2* dpar = nullptr;
    void* dss = nullptr;
    CUDA_CHECK(cudaMalloc(&dl, V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dref, V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dscr, 256 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dtok, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dpos, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dn, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dpar, sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&dss, cuda::gpu_sampler_scratch_bytes()));
    CUDA_CHECK(cudaMemset(dss, 0, cuda::gpu_sampler_scratch_bytes()));
    int32_t* did = dev_upload(ids);
    int32_t* dcnt = dev_upload(cnts);
    // Blocking stream: ordered after the legacy-stream cudaMemcpy uploads (a pageable H2D copy may still be in
    // flight when cudaMemcpy returns), yet capturable unlike the legacy stream itself.
    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreate(&st));

    // GPU-softcapped row (the bitwise base both paths start from)
    CUDA_CHECK(cudaMemcpy(dl, raw.data(), V * sizeof(float), cudaMemcpyHostToDevice));
    cuda::launch_softcap_only(dl, V, cap, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const std::vector<float> capped = dev_download(dl, V);
    // softcap_only must equal the softcap the unpenalized sampler applies in place
    CUDA_CHECK(cudaMemcpy(dl, raw.data(), V * sizeof(float), cudaMemcpyHostToDevice));
    cuda::launch_softcap_and_sample(dl, V, 1, cap, 0.0f, 0, 1.0f, 0.0f, 0, dtok, nullptr, false, st, dscr);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const bool cap_same = std::memcmp(dev_download(dl, V).data(), capped.data(), V * 4) == 0;

    auto host_pen = [&](float pres, float freq, int nn) {
        std::vector<float> r = capped;
        for (int i = 0; i < nn; ++i) {
            if (ids[i] >= 0 && ids[i] < V && cnts[i] > 0) r[ids[i]] -= freq * static_cast<float>(cnts[i]) + pres;
        }
        return r;
    };
    auto host_argmax = [](const std::vector<float>& r) {
        int32_t b = 0;
        for (int32_t i = 1; i < static_cast<int32_t>(r.size()); ++i) if (r[i] > r[b]) b = i;
        return b;
    };
    // one penalized sample from raw; device_vals: n / params read from dn / dpar
    auto run_pen = [&](float pres, float freq, int nn, const SamplerParams& sp, bool device_vals, std::vector<float>& row) {
        CUDA_CHECK(cudaMemcpy(dl, raw.data(), V * sizeof(float), cudaMemcpyHostToDevice));
        const float2 par = make_float2(pres, freq);
        CUDA_CHECK(cudaMemcpy(dn, &nn, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dpar, &par, sizeof(float2), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(dpos, 0, sizeof(int32_t)));
        cuda::launch_softcap_only(dl, V, cap, st);
        cuda::launch_apply_penalties(dl, V, did, dcnt, device_vals ? dn : nullptr, device_vals ? dpar : nullptr,
                                     nn, pres, freq, st);
        cuda::launch_softcap_and_sample(dl, V, 1, 0.0f, sp.temperature, sp.top_k, sp.top_p, sp.min_p, sp.seed,
                                        dtok, dpos, true, st, dscr, dss);
        CUDA_CHECK(cudaStreamSynchronize(st));
        row = dev_download(dl, V);
        return dev_download(dtok, 1)[0];
    };
    // reference sample: the host-penalized row through the unpenalized sampler
    auto run_ref = [&](const std::vector<float>& r, const SamplerParams& sp) {
        CUDA_CHECK(cudaMemcpy(dref, r.data(), V * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(dpos, 0, sizeof(int32_t)));
        cuda::launch_softcap_and_sample(dref, V, 1, 0.0f, sp.temperature, sp.top_k, sp.top_p, sp.min_p, sp.seed,
                                        dtok, dpos, true, st, dscr, dss);
        CUDA_CHECK(cudaStreamSynchronize(st));
        return dev_download(dtok, 1)[0];
    };
    const float pens[][2] = {{0.0f, 0.0f}, {0.6f, 0.4f}, {2.0f, 2.0f}, {-2.0f, -2.0f}, {1.3f, -0.7f}, {-0.25f, 1.75f}, {0.0f, 1.0f}};
    bool all_ok = cap_same;
    int greedy_moved = 0;
    for (const auto& pf : pens) {
        const std::vector<float> ref = host_pen(pf[0], pf[1], n);
        for (int mode = 0; mode < 3; ++mode) {
            SamplerParams sp;
            if (mode == 1) { sp.temperature = 0.8f; sp.top_p = 0.95f; sp.seed = 77; }
            if (mode == 2) { sp.temperature = 1.1f; sp.top_k = 40; sp.min_p = 0.02f; sp.seed = 5; }
            for (int dv = 0; dv < 2; ++dv) {
                std::vector<float> row;
                const int32_t t = run_pen(pf[0], pf[1], n, sp, dv == 1, row);
                const bool row_ok = std::memcmp(row.data(), ref.data(), V * 4) == 0;
                const int32_t want = mode == 0 ? host_argmax(ref) : run_ref(ref, sp);
                all_ok &= row_ok && t == want;
                if (mode == 0 && dv == 0 && t != top) ++greedy_moved;
            }
        }
    }
    // zero penalties leave the softcapped row untouched
    {
        std::vector<float> row;
        run_pen(0.0f, 0.0f, n, SamplerParams{}, true, row);
        all_ok &= std::memcmp(row.data(), capped.data(), V * 4) == 0;
    }
    // CUDA Graph: capture once with device n / params, replay with changed values
    bool graph_ok = true;
    {
        CUDA_CHECK(cudaMemcpy(dl, raw.data(), V * sizeof(float), cudaMemcpyHostToDevice));
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        cuda::launch_softcap_only(dl, V, cap, st);
        cuda::launch_apply_penalties(dl, V, did, dcnt, dn, dpar, 0, 0.0f, 0.0f, st);
        cuda::launch_softcap_and_sample(dl, V, 1, 0.0f, 0.0f, 0, 1.0f, 0.0f, 0, dtok, nullptr, false, st, dscr);
        CUDA_CHECK(cudaStreamEndCapture(st, &g));
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        const struct { int nn; float pres, freq; } reps[] = {{n, 0.6f, 0.4f}, {n / 3, -1.5f, 2.0f}, {0, 2.0f, 2.0f}, {n, 0.0f, 0.0f}, {n - 3, 0.9f, 0.1f}};
        for (const auto& r : reps) {
            CUDA_CHECK(cudaMemcpy(dl, raw.data(), V * sizeof(float), cudaMemcpyHostToDevice));
            const float2 par = make_float2(r.pres, r.freq);
            CUDA_CHECK(cudaMemcpy(dn, &r.nn, sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dpar, &par, sizeof(float2), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaGraphLaunch(ge, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            const std::vector<float> ref = host_pen(r.pres, r.freq, r.nn);
            graph_ok &= std::memcmp(dev_download(dl, V).data(), ref.data(), V * 4) == 0 &&
                        dev_download(dtok, 1)[0] == host_argmax(ref);
        }
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
    }
    printf("[Test GPU penalties (7 pres/freq pairs x greedy/2 stochastic x host/device params, n=%d incl. ignored ids)] "
           "softcap_only==sampler softcap=%d rows+tokens bitwise=%d greedy moved %d/6 graph replay=%d %s\n", n,
           (int)cap_same, (int)all_ok, greedy_moved, (int)graph_ok, pass_fail(all_ok && graph_ok && greedy_moved >= 4));
    cudaStreamDestroy(st);
    for (void* p : std::initializer_list<void*>{dl, dref, dscr, dtok, dpos, dn, dpar, dss, did, dcnt}) cudaFree(p);
}

// 4c. Stage 4B multi-sequence kernels: B tokens of distinct slots at heterogeneous positions (incl. SWA ring
//     wrap) must equal the single-sequence kernel run once per token on that slot's state, bit for bit.
static void test_multi_sequence_kernels() {
    auto upf = [](const std::vector<float>& h) { return dev_upload(h); };
    auto bits_eq = [](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
    };
    auto down_raw = [](const void* d, size_t bytes) {
        std::vector<uint8_t> h(bytes);
        CUDA_CHECK(cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost));
        return h;
    };
    const int n_head = 24, n_head_kv = 8, hd = 128, n_rel = 16, n_conv = 4, n_past = 3, n_embd = 2304;
    const int q_dim = n_head * hd, r_dim = n_head * n_rel, kv_dim = n_head_kv * hd;
    const int n_slots = 6, B = 5;
    const std::vector<int32_t> slot_ids = {3, 0, 5, 1, 4};
    std::mt19937 rs(4242);
    std::uniform_real_distribution<float> du(-1.0f, 1.0f);
    auto rnd = [&](size_t n, float scale = 1.0f) { std::vector<float> v(n); for (auto& x : v) x = scale * du(rs); return v; };
    int32_t* d_slots = dev_upload(slot_ids);

    // (a) k_qkv_post_proj_slots (fused sink / tap prologue and plain), SWA and full attention layers, every K/V format
    for (KVCacheType kvt : kAllKV) for (int swa = 0; swa < 2; ++swa) {
        for (int fuse = 0; fuse < 2; ++fuse) {
            const int cache_len = swa ? 64 : 2048;
            const std::vector<int32_t> pos = swa ? std::vector<int32_t>{5, 70, 130, 63, 200}
                                                 : std::vector<int32_t>{5, 700, 1300, 63, 2000};
            const int64_t qs = q_dim + 8, rs_ = r_dim + 4, ks = kv_dim + 12, vs = kv_dim + 20;
            const int64_t sc_stride = kv_dim * n_past + 17;            // slot conv stride (not packed)
            const int64_t slot_bytes = static_cast<int64_t>(cache_len) * kv_row_bytes(kvt, kv_dim);
            std::vector<float> hq = rnd(B * qs), hr = rnd(B * rs_), hk = rnd(B * ks), hv = rnd(B * vs);
            std::vector<float> hqc(q_dim), hrc(r_dim);
            for (auto& x : hqc) x = 1.0f + 0.2f * du(rs);
            for (auto& x : hrc) x = 1.0f + 0.2f * du(rs);
            std::vector<float> hkw = rnd(kv_dim * n_conv), hvw = rnd(kv_dim * n_conv);
            std::vector<float> htaps = rnd(B * n_head_kv * n_conv), hst = rnd(n_slots * sc_stride);
            std::vector<uint8_t> hcache(n_slots * slot_bytes);  // never read: any bytes do
            for (auto& x : hcache) x = static_cast<uint8_t>(rs());
            std::vector<uint16_t> hws(n_head * n_embd), hwk(n_conv * n_head_kv * n_embd), hwv(hwk.size());
            for (auto* w : {&hws, &hwk, &hwv}) for (auto& x : *w) x = f32_to_f16(0.05f * du(rs));
            std::vector<float> hx = rnd(3 * B * n_embd);
            float *dq = upf(hq), *dr = upf(hr), *dk = upf(hk), *dv = upf(hv), *dqc = upf(hqc), *drc = upf(hrc);
            float *dkw = upf(hkw), *dvw = upf(hvw), *dx = upf(hx);
            uint16_t *dws = dev_upload(hws), *dwk = dev_upload(hwk), *dwv = dev_upload(hwv);
            int32_t* dp = dev_upload(pos);
            float *st[2][2], *taps[2][2], *sinks[2], *qo[2], *ro[2];
            uint8_t* cache[2][2];
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 2; ++j) {
                    st[i][j] = upf(hst);
                    taps[i][j] = upf(htaps);
                    cache[i][j] = dev_upload(hcache);
                }
                sinks[i] = upf(std::vector<float>(B * n_head, 0.0f));
                qo[i] = upf(std::vector<float>(B * q_dim, 0.0f));
                ro[i] = upf(std::vector<float>(B * r_dim, 0.0f));
            }
            auto pw = [&](void* d, int rows) {
                PackedWeight w; w.type = QuantType::F16; w.K = n_embd; w.M = rows; w.data = d; return w;
            };
            const PackedWeight w_sink = pw(dws, n_head), w_kc = pw(dwk, n_conv * n_head_kv), w_vc = pw(dwv, n_conv * n_head_kv);
            bool launched = true;
            for (int b = 0; b < B; ++b) {
                const int s = slot_ids[b];
                launched &= cuda::launch_qkv_post_proj(
                    dq + b * qs, dr + b * rs_, qo[0] + b * q_dim, ro[0] + b * r_dim, dk + b * ks, dv + b * vs, qs, rs_, ks, vs,
                    dqc, drc, dkw, dvw, swa ? nullptr : taps[0][0] + b * n_head_kv * n_conv,
                    swa ? nullptr : taps[0][1] + b * n_head_kv * n_conv, st[0][0] + s * sc_stride, st[0][1] + s * sc_stride,
                    cache[0][0] + s * slot_bytes, cache[0][1] + s * slot_bytes,
                    dp + b, 1, cache_len, swa != 0, 1024, n_head, n_head_kv, hd, n_rel, n_conv, 5.0f, 3.0f, 1e-6f, 128, 0.1f, 0,
                    fuse ? &w_sink : nullptr, fuse ? &w_kc : nullptr, fuse ? &w_vc : nullptr,
                    dx + b * n_embd, dx + (B + b) * n_embd, dx + (2 * B + b) * n_embd, sinks[0] + b * n_head, nullptr, nullptr, kvt);
            }
            // the slot kernel reads x0/x1/x2 rows b of [B, n_embd] blocks
            launched &= cuda::launch_qkv_post_proj_slots(
                dq, dr, qo[1], ro[1], dk, dv, qs, rs_, ks, vs, dqc, drc, dkw, dvw,
                swa ? nullptr : taps[1][0], swa ? nullptr : taps[1][1], st[1][0], st[1][1],
                cache[1][0], cache[1][1], dp, d_slots, sc_stride, slot_bytes,
                B, cache_len, swa != 0, n_head, n_head_kv, hd, n_rel, n_conv, 5.0f, 3.0f, 1e-6f, 128, 0.1f, 0,
                fuse ? &w_sink : nullptr, fuse ? &w_kc : nullptr, fuse ? &w_vc : nullptr,
                dx, dx + B * n_embd, dx + 2 * B * n_embd, sinks[1], kvt);
            CUDA_CHECK(cudaDeviceSynchronize());
            bool eq = launched;
            eq &= bits_eq(dev_download(qo[0], B * q_dim), dev_download(qo[1], B * q_dim));
            eq &= bits_eq(dev_download(ro[0], B * r_dim), dev_download(ro[1], B * r_dim));
            for (int j = 0; j < 2; ++j) {
                eq &= bits_eq(dev_download(st[0][j], hst.size()), dev_download(st[1][j], hst.size()));
                eq &= down_raw(cache[0][j], hcache.size()) == down_raw(cache[1][j], hcache.size());
                if (fuse && !swa) eq &= bits_eq(dev_download(taps[0][j], htaps.size()), dev_download(taps[1][j], htaps.size()));
            }
            if (fuse) eq &= bits_eq(dev_download(sinks[0], B * n_head), dev_download(sinks[1], B * n_head));
            printf("[Test k_qkv_post_proj_slots kv=%s %s fuse=%d B=%d] bitwise vs per-slot single-token=%d %s\n",
                   kv_cache_type_name(kvt), swa ? "SWA(wrap)" : "Full", fuse, B, (int)eq, pass_fail(eq));
            for (float* p : {dq, dr, dk, dv, dqc, drc, dkw, dvw, dx, sinks[0], sinks[1], qo[0], qo[1], ro[0], ro[1]}) cudaFree(p);
            for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) { cudaFree(st[i][j]); cudaFree(taps[i][j]); cudaFree(cache[i][j]); }
            cudaFree(dws); cudaFree(dwk); cudaFree(dwv); cudaFree(dp);
        }
    }

    // (b) slot-aware k_attn_gqa with the per-position split policy (decode_batch) vs one launch per token
    for (KVCacheType kvt : kAllKV) for (int swa = 0; swa < 2; ++swa) {
        const int n_swa = 1024, cache_len = swa ? 1088 : 2048;
        const std::vector<int32_t> pos = swa ? std::vector<int32_t>{3, 1500, 300, 1087, 2047}
                                             : std::vector<int32_t>{3, 1500, 300, 1087, 2047};
        const int64_t row_b = kv_row_bytes(kvt, kv_dim), slot_bytes = cache_len * row_b;
        std::vector<uint8_t> hK(n_slots * slot_bytes), hV(n_slots * slot_bytes);
        {
            std::vector<float> xr(kv_dim);
            for (int64_t r = 0; r < n_slots * cache_len; ++r) {
                for (auto& x : xr) x = du(rs);
                host_kv_quant_row(kvt, xr.data(), kv_dim, hK.data() + r * row_b);
                for (auto& x : xr) x = du(rs);
                host_kv_quant_row(kvt, xr.data(), kv_dim, hV.data() + r * row_b);
            }
        }
        std::vector<float> hQ = rnd(B * q_dim), hR = rnd(B * r_dim), hS = rnd(B * n_head), hG = rnd(B * q_dim),
                           hRB = rnd(1024 * n_rel, 0.3f);
        uint8_t *dK = dev_upload(hK), *dV = dev_upload(hV);
        float *dQ = upf(hQ), *dR = upf(hR), *dS = upf(hS), *dG = upf(hG), *dRB = upf(hRB);
        int32_t* dp = dev_upload(pos);
        const int max_splits = 8;
        float *dOut[2], *dPart;
        float2* dMeta;
        unsigned int* dCnt;
        block_q8_1* dQ8[2];
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaMalloc(&dOut[i], B * q_dim * 4));
            CUDA_CHECK(cudaMalloc(&dQ8[i], B * (q_dim / 32) * sizeof(block_q8_1)));
        }
        CUDA_CHECK(cudaMalloc(&dPart, static_cast<size_t>(B) * n_head * max_splits * hd * 4));
        CUDA_CHECK(cudaMalloc(&dMeta, static_cast<size_t>(B) * n_head * max_splits * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&dCnt, B * n_head * sizeof(unsigned int)));
        CUDA_CHECK(cudaMemset(dCnt, 0, B * n_head * sizeof(unsigned int)));
        cuda::AttnSplitPolicy pol;
        pol.enabled = true;
        pol.n_bounds = 4;
        const int bounds[4] = {256, 1024, 4096, 16384};
        for (int i = 0; i < 4; ++i) pol.bounds[i] = bounds[i];
        pol.full_len = 2048;
        pol.kv_type = kvt;
        for (int b = 0; b < B; ++b) {
            const int64_t off = slot_ids[b] * slot_bytes;
            cuda::launch_attn_gqa_gated(dQ + b * q_dim, dR + b * r_dim, dS + b * n_head, dK + off, dV + off, dRB,
                                        dG + b * q_dim, q_dim, dOut[0] + b * q_dim, dQ8[0] + b * (q_dim / 32), dPart, dMeta, dCnt,
                                        dp + b, 1, max_splits, false, cache_len, swa != 0, n_swa, n_head, n_head_kv,
                                        swa ? n_swa : 1024, 0, pol, nullptr, 0, kvt);
        }
        for (int rep = 0; rep < 2; ++rep) {  // twice: ticket counters re-arm
            cuda::launch_attn_gqa_gated(dQ, dR, dS, dK, dV, dRB, dG, q_dim,
                                        dOut[1], dQ8[1], dPart, dMeta, dCnt, dp, B, max_splits, false, cache_len, swa != 0,
                                        n_swa, n_head, n_head_kv, swa ? n_swa : 1024, 0, pol, d_slots, slot_bytes, kvt);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        const bool eq = bits_eq(dev_download(dOut[0], B * q_dim), dev_download(dOut[1], B * q_dim)) &&
                        down_raw(dQ8[0], B * (q_dim / 32) * sizeof(block_q8_1)) ==
                            down_raw(dQ8[1], B * (q_dim / 32) * sizeof(block_q8_1));
        printf("[Test k_attn_gqa slots kv=%s %s B=%d pos=3..2047] bitwise vs per-slot single-token=%d %s\n",
               kv_cache_type_name(kvt), swa ? "SWA(wrap)" : "Full", B, (int)eq, pass_fail(eq));
        for (void* p : {(void*)dK, (void*)dV, (void*)dQ, (void*)dR, (void*)dS, (void*)dG, (void*)dRB, (void*)dp, (void*)dPart,
                        (void*)dMeta, (void*)dCnt, (void*)dOut[0], (void*)dOut[1], (void*)dQ8[0], (void*)dQ8[1]}) cudaFree(p);
    }

    // (b2) long context: B=1 decode takes attn_gqa_plan of its KV bucket (quantized past kAttnQuantLongCtx: the
    //      GQA-shared kernel with 16 splits), verify takes the per-position policy with one head per CTA; both
    //      must agree bit for bit, or speculative decoding drifts from plain decoding.
    for (KVCacheType kvt : kAllKV) {
        const int cache_len = 32768, n_swa = 1024, Bv = 9;
        const int bounds[4] = {256, 1024, 4096, 16384};
        const std::vector<int32_t> pos = {100, 4095, 5000, 8191, 9000, 16383, 16384, 25000, 32767};
        const int64_t row_b = kv_row_bytes(kvt, kv_dim);
        std::mt19937 rl(99);
        std::vector<uint8_t> hK(cache_len * row_b), hV(cache_len * row_b);
        {
            std::vector<float> xr(kv_dim);
            for (int r = 0; r < cache_len; ++r) {
                for (auto& x : xr) x = du(rl);
                host_kv_quant_row(kvt, xr.data(), kv_dim, hK.data() + r * row_b);
                for (auto& x : xr) x = du(rl);
                host_kv_quant_row(kvt, xr.data(), kv_dim, hV.data() + r * row_b);
            }
        }
        auto rndl = [&](size_t n, float scale = 1.0f) { std::vector<float> v(n); for (auto& x : v) x = scale * du(rl); return v; };
        std::vector<float> hQ = rndl(Bv * q_dim, 3.0f), hR = rndl(Bv * r_dim), hS = rndl(Bv * n_head), hG = rndl(Bv * q_dim),
                           hRB = rndl(1024 * n_rel, 0.3f);
        uint8_t *dK = dev_upload(hK), *dV = dev_upload(hV);
        float *dQ = upf(hQ), *dR = upf(hR), *dS = upf(hS), *dG = upf(hG), *dRB = upf(hRB);
        int32_t* dp = dev_upload(pos);
        const int grid_splits = cuda::attn_decode_split_cap(cache_len, kvt);
        float *dOut[2], *dPart;
        float2* dMeta;
        unsigned int* dCnt;
        block_q8_1* dQ8[2];
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaMalloc(&dOut[i], Bv * q_dim * 4));
            CUDA_CHECK(cudaMalloc(&dQ8[i], Bv * (q_dim / 32) * sizeof(block_q8_1)));
        }
        CUDA_CHECK(cudaMalloc(&dPart, static_cast<size_t>(Bv) * n_head * 16 * hd * 4));
        CUDA_CHECK(cudaMalloc(&dMeta, static_cast<size_t>(Bv) * n_head * 16 * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&dCnt, Bv * n_head * sizeof(unsigned int)));
        CUDA_CHECK(cudaMemset(dCnt, 0, Bv * n_head * sizeof(unsigned int)));
        int n_shared = 0;
        for (int b = 0; b < Bv; ++b) {
            int hint = cache_len;
            for (int bd : bounds) if (pos[b] < bd) { hint = bd; break; }
            const cuda::AttnPlan plan = cuda::attn_gqa_plan(hint, false, n_swa, 1, n_head, n_head_kv, 32, 128, kvt);
            n_shared += plan.share_kv;
            cuda::launch_attn_gqa_gated(dQ + b * q_dim, dR + b * r_dim, dS + b * n_head, dK, dV, dRB,
                                        dG + b * q_dim, q_dim, dOut[0] + b * q_dim, dQ8[0] + b * (q_dim / 32), dPart, dMeta, dCnt,
                                        dp + b, 1, plan.n_splits, plan.share_kv, cache_len, false, n_swa, n_head, n_head_kv,
                                        1024, 0, cuda::AttnSplitPolicy{}, nullptr, 0, kvt);
        }
        cuda::AttnSplitPolicy pol;
        pol.enabled = true;
        pol.n_bounds = 4;
        for (int i = 0; i < 4; ++i) pol.bounds[i] = bounds[i];
        pol.full_len = cache_len;
        pol.kv_type = kvt;
        for (int rep = 0; rep < 2; ++rep) {
            cuda::launch_attn_gqa_gated(dQ, dR, dS, dK, dV, dRB, dG, q_dim, dOut[1], dQ8[1], dPart, dMeta, dCnt, dp, Bv,
                                        grid_splits, false, cache_len, false, n_swa, n_head, n_head_kv, 1024, 0, pol,
                                        nullptr, 0, kvt);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        const bool eq = bits_eq(dev_download(dOut[0], Bv * q_dim), dev_download(dOut[1], Bv * q_dim)) &&
                        down_raw(dQ8[0], Bv * (q_dim / 32) * sizeof(block_q8_1)) ==
                            down_raw(dQ8[1], Bv * (q_dim / 32) * sizeof(block_q8_1));
        const bool plan_ok = n_shared == (kvt == KVCacheType::F16 ? 0 : 7); // pos >= 4096 -> buckets of 16384+ keys
        printf("[Test k_attn_gqa long-ctx decode plan vs verify policy kv=%s pos=100..32767 shared=%d grid=%d] "
               "bitwise=%d %s\n", kv_cache_type_name(kvt), n_shared, grid_splits, (int)eq, pass_fail(eq && plan_ok));
        for (void* p : {(void*)dK, (void*)dV, (void*)dQ, (void*)dR, (void*)dS, (void*)dG, (void*)dRB, (void*)dp, (void*)dPart,
                        (void*)dMeta, (void*)dCnt, (void*)dOut[0], (void*)dOut[1], (void*)dQ8[0], (void*)dQ8[1]}) cudaFree(p);
    }

    // (c) k_conv_residual_add_slots vs one-token launch_conv_residual_add per slot (with / without residual)
    for (int with_res = 0; with_res < 2; ++with_res) {
        const int64_t stride = n_embd * n_past + 5;
        std::vector<float> hx = rnd(B * n_embd), hres = rnd(B * n_embd), hw = rnd(n_embd * n_conv, 0.5f), hs = rnd(n_slots * stride);
        float *dx = upf(hx), *dres = upf(hres), *dw = upf(hw), *ds0 = upf(hs), *ds1 = upf(hs);
        float *o0 = upf(std::vector<float>(B * n_embd)), *o1 = upf(std::vector<float>(B * n_embd));
        for (int b = 0; b < B; ++b) {
            cuda::launch_conv_residual_add(dx + b * n_embd, dw, ds0 + slot_ids[b] * stride, with_res ? dres + b * n_embd : nullptr,
                                           o0 + b * n_embd, n_embd, 1, n_conv, 0);
        }
        cuda::launch_conv_residual_add_slots(dx, dw, ds1, with_res ? dres : nullptr, o1, n_embd, B, n_conv, d_slots, stride, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        const bool eq = bits_eq(dev_download(o0, B * n_embd), dev_download(o1, B * n_embd)) &&
                        bits_eq(dev_download(ds0, hs.size()), dev_download(ds1, hs.size()));
        printf("[Test k_conv_residual_add_slots residual=%d B=%d] bitwise vs per-slot single-token=%d %s\n", with_res, B,
               (int)eq, pass_fail(eq));
        for (float* p : {dx, dres, dw, ds0, ds1, o0, o1}) cudaFree(p);
    }
    cudaFree(d_slots);
}

// 4d. Quantized K/V caches. (a) k_qkv_post_proj writes INT8 / INT4 rows whose dequantized values are within half a
//     quantization step of the F16 rows of the same launch (plus the F16 reference's own rounding), and its
//     token-parallel prefill form writes the same codes up to the FP32 reordering both forms already have.
//     (b) attention over quantized caches vs the F16 cache of the same values (round-trip accuracy bound).
static void test_quantized_kv_caches() {
    const int n_head = 24, n_head_kv = 8, hd = 128, n_rel = 16, n_conv = 4, n_past = 3;
    const int q_dim = n_head * hd, r_dim = n_head * n_rel, kv_dim = n_head_kv * hd;
    std::mt19937 rq(9001);
    std::normal_distribution<float> nq(0.0f, 1.0f);
    auto rnd = [&](size_t n, float sc) { std::vector<float> v(n); for (auto& x : v) x = sc * nq(rq); return v; };
    for (int swa = 0; swa < 2; ++swa) {
        const int T = 40, p0 = 37, cache_len = swa ? 64 : 1024;  // SWA: positions 37..76 wrap the 64-row ring
        const int64_t qs = q_dim + 8, rs = r_dim + 4, ks = kv_dim + 12, vs = kv_dim + 20;
        std::vector<float> hq = rnd(T * qs, 1.0f), hr = rnd(T * rs, 1.0f), hk = rnd(T * ks, 1.0f), hv = rnd(T * vs, 1.0f);
        std::vector<float> hqc(q_dim, 1.0f), hrc(r_dim, 1.0f), hkw = rnd(kv_dim * n_conv, 0.3f), hvw = rnd(kv_dim * n_conv, 0.3f);
        std::vector<float> hkt = rnd(T * n_head_kv * n_conv, 0.3f), hvt = rnd(hkt.size(), 0.3f);
        std::vector<float> hks = rnd(kv_dim * n_past, 1.0f), hvs = rnd(kv_dim * n_past, 1.0f);
        std::vector<int32_t> hp(T);
        for (int t = 0; t < T; ++t) hp[t] = p0 + t;
        float *dq = dev_upload(hq), *dr = dev_upload(hr), *dk = dev_upload(hk), *dv = dev_upload(hv);
        float *dqc = dev_upload(hqc), *drc = dev_upload(hrc), *dkw = dev_upload(hkw), *dvw = dev_upload(hvw);
        float *dkt = dev_upload(hkt), *dvt = dev_upload(hvt);
        int32_t* dp = dev_upload(hp);
        float *qo = nullptr, *ro = nullptr;
        CUDA_CHECK(cudaMalloc(&qo, T * q_dim * 4));
        CUDA_CHECK(cudaMalloc(&ro, T * r_dim * 4));
        // [kv type][0 = sequential 16-token launches, 1 = one token-parallel launch][K, V] cache bytes
        std::vector<uint8_t> cache[3][2][2];
        for (int ti = 0; ti < 3; ++ti) {
            const KVCacheType kvt = kAllKV[ti];
            const size_t bytes = static_cast<size_t>(cache_len) * kv_row_bytes(kvt, kv_dim);
            for (int mode = 0; mode < 2; ++mode) {
                float *sk = dev_upload(hks), *sv = dev_upload(hvs);
                uint8_t *kc = nullptr, *vc = nullptr;
                CUDA_CHECK(cudaMalloc(&kc, bytes));
                CUDA_CHECK(cudaMalloc(&vc, bytes));
                CUDA_CHECK(cudaMemset(kc, 0, bytes));
                CUDA_CHECK(cudaMemset(vc, 0, bytes));
                const int step = mode == 0 ? 16 : T;
                for (int t0 = 0; t0 < T; t0 += step) {
                    const int n = std::min(step, T - t0);
                    cuda::launch_qkv_post_proj(
                        dq + t0 * qs, dr + t0 * rs, qo + t0 * q_dim, ro + t0 * r_dim, dk + t0 * ks, dv + t0 * vs,
                        qs, rs, ks, vs, dqc, drc, dkw, dvw,
                        swa ? nullptr : dkt + t0 * n_head_kv * n_conv, swa ? nullptr : dvt + t0 * n_head_kv * n_conv,
                        sk, sv, kc, vc, dp + t0, n, cache_len, swa != 0, 512,
                        n_head, n_head_kv, hd, n_rel, n_conv, 5.0f, 3.0f, 1e-6f, 128, 0.1f, 0,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, kvt);
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                cache[ti][mode][0] = dev_download(kc, bytes);
                cache[ti][mode][1] = dev_download(vc, bytes);
                for (void* ptr : {(void*)sk, (void*)sv, (void*)kc, (void*)vc}) cudaFree(ptr);
            }
        }
        const int64_t row16 = kv_row_bytes(KVCacheType::F16, kv_dim);
        for (int ti = 1; ti < 3; ++ti) {
            const KVCacheType kvt = kAllKV[ti];
            const int64_t row_b = kv_row_bytes(kvt, kv_dim);
            double worst = 0.0, se = 0.0, sr = 0.0, tp_worst = 0.0;
            size_t byte_diff = 0, n_bytes = 0;
            for (int kv = 0; kv < 2; ++kv) {
                for (int t = 0; t < T; ++t) {
                    const int slot = (p0 + t) % cache_len;
                    const uint8_t* rref = cache[0][0][kv].data() + slot * row16;
                    const uint8_t* rq0 = cache[ti][0][kv].data() + slot * row_b;
                    const uint8_t* rq1 = cache[ti][1][kv].data() + slot * row_b;
                    for (int g = 0; g < kv_dim / 32; ++g) {
                        float gmax = 0.0f;
                        for (int i = 32 * g; i < 32 * g + 32; ++i) gmax = std::max(gmax, std::fabs(host_kv_dequant(KVCacheType::F16, rref, kv_dim, i)));
                        for (int i = 32 * g; i < 32 * g + 32; ++i) {
                            const float ref = host_kv_dequant(KVCacheType::F16, rref, kv_dim, i);
                            float st = 0.0f;
                            const float q0 = host_kv_dequant(kvt, rq0, kv_dim, i, &st);
                            const float q1 = host_kv_dequant(kvt, rq1, kv_dim, i);
                            // allowance: half a step + the F16 rounding of the reference and of the INT4 min
                            const double err = std::fabs(q0 - ref) - 2e-3 * gmax;
                            worst = std::max(worst, st > 0.0f ? err / st : (err > 0.0 ? 1e9 : 0.0));
                            tp_worst = std::max(tp_worst, st > 0.0f ? std::fabs(q1 - q0) / st : 0.0);
                            se += double(q0 - ref) * (q0 - ref);
                            sr += double(ref) * ref;
                        }
                    }
                    for (int64_t b = 0; b < row_b; ++b) byte_diff += rq0[b] != rq1[b];
                    n_bytes += row_b;
                }
            }
            const double rel_rms = std::sqrt(se / sr);
            const bool ok = worst <= 0.5 + 1e-3 && tp_worst <= 1.01 && byte_diff * 100 <= n_bytes;
            printf("[Test KV writer kv=%s %s T=%d] max_err=%.3f step rel_rms=%.4f | token-parallel vs sequential: "
                   "%zu/%zu bytes differ, max %.2f step %s\n", kv_cache_type_name(kvt), swa ? "SWA(wrap)" : "Full", T, worst,
                   rel_rms, byte_diff, n_bytes, tp_worst, pass_fail(ok));
        }
        for (void* ptr : {(void*)dq, (void*)dr, (void*)dk, (void*)dv, (void*)dqc, (void*)drc, (void*)dkw, (void*)dvw,
                          (void*)dkt, (void*)dvt, (void*)dp, (void*)qo, (void*)ro}) cudaFree(ptr);
    }

    // (b) N(0, 1) K / V rows (the V of the model is RMS-normalized) quantized from the same floats
    {
        const int cache_len = 2048, n_tok = 3, n_swa = 1024, n_extent = 1024;
        const int32_t poss[n_tok] = {600, 1500, 2047};
        std::vector<float> Kf = rnd(static_cast<size_t>(cache_len) * kv_dim, 1.0f), Vf = rnd(Kf.size(), 1.0f);
        std::vector<float> Q = rnd(n_tok * q_dim, 2.0f), R = rnd(n_tok * r_dim, 1.0f), S = rnd(n_tok * n_head, 1.0f);
        std::vector<float> RB = rnd(n_extent * n_rel, 0.3f);
        float *dQ = dev_upload(Q), *dR = dev_upload(R), *dS = dev_upload(S), *dRB = dev_upload(RB);
        int32_t* dPos = dev_upload(std::vector<int32_t>(poss, poss + n_tok));
        float* dO = nullptr;
        CUDA_CHECK(cudaMalloc(&dO, n_tok * q_dim * 4));
        for (int swa = 0; swa < 2; ++swa) {
            std::vector<float> out[3];
            for (int ti = 0; ti < 3; ++ti) {
                const KVCacheType kvt = kAllKV[ti];
                const int64_t row_b = kv_row_bytes(kvt, kv_dim);
                std::vector<uint8_t> hK(cache_len * row_b), hV(hK.size());
                for (int r = 0; r < cache_len; ++r) {
                    host_kv_quant_row(kvt, Kf.data() + static_cast<size_t>(r) * kv_dim, kv_dim, hK.data() + r * row_b);
                    host_kv_quant_row(kvt, Vf.data() + static_cast<size_t>(r) * kv_dim, kv_dim, hV.data() + r * row_b);
                }
                uint8_t *dK = dev_upload(hK), *dV = dev_upload(hV);
                cuda::launch_attn_gqa_gated(dQ, dR, dS, dK, dV, dRB, nullptr, 0, dO, nullptr, nullptr, nullptr, nullptr,
                                            dPos, n_tok, 1, true, cache_len, swa != 0, n_swa, n_head, n_head_kv, n_extent, 0,
                                            cuda::AttnSplitPolicy{}, nullptr, 0, kvt);
                CUDA_CHECK(cudaDeviceSynchronize());
                out[ti] = dev_download(dO, n_tok * q_dim);
                cudaFree(dK);
                cudaFree(dV);
            }
            for (int ti = 1; ti < 3; ++ti) {
                double dot = 0, na = 0, nb = 0, se = 0;
                for (size_t i = 0; i < out[0].size(); ++i) {
                    dot += double(out[0][i]) * out[ti][i];
                    na += double(out[0][i]) * out[0][i];
                    nb += double(out[ti][i]) * out[ti][i];
                    se += double(out[0][i] - out[ti][i]) * (out[0][i] - out[ti][i]);
                }
                const double cosv = dot / std::sqrt(na * nb), rel = std::sqrt(se / na);
                // measured: INT8 cos 0.99995, INT4 0.988 (4-bit Gaussian rows); the bounds keep a small margin
                const bool ok = ti == 1 ? cosv > 0.9999 : cosv > 0.98;
                printf("[Test KV round-trip attention kv=%s vs f16 %s pos=600/1500/2047] cos=%.6f rel_l2=%.4f %s\n",
                       kv_cache_type_name(kAllKV[ti]), swa ? "SWA" : "Full", cosv, rel, pass_fail(ok));
            }
        }
        for (void* ptr : {(void*)dQ, (void*)dR, (void*)dS, (void*)dRB, (void*)dPos, (void*)dO}) cudaFree(ptr);
    }
}

// 5. Quick smoke check of GGUF + Config + Tokenizer on real local model
static void test_gguf_config_tokenizer() {
    if (const std::string gguf_path = inkling_test::test_model_path(); !inkling_test::test_file_exists(gguf_path)) {
        print_skip("Tokenizer", "model", gguf_path);
    } else {
        GGUFFile gf(gguf_path);
        InklingConfig cfg = InklingConfig::from_gguf(gf);
        printf("[Config] %s\n", cfg.summary().c_str());
        InklingTokenizer tok = InklingTokenizer::from_gguf(gf);
        auto ids = tok.encode("Hello! 日本語でこんにちは。1+2=345");
        auto dec = tok.decode(ids);
        printf("[Tokenizer] vocab=%d encoded=%zu tokens roundtrip_ok=%s\n",
               tok.vocab_size(), ids.size(), pass_fail(dec == "Hello! 日本語でこんにちは。1+2=345"));
    }
}

// 7. Engine integration on the real model: multi-chunk prefill race, verify logits, DSpark graphs.
// RealModelFixture loads the model once per run; every engine integration test below reads it from here.
struct RealModel {
    GGUFFile mg;
    InklingConfig mc;
    InklingTokenizer mt;
    InklingWeights mw;
    std::string text;
    std::vector<int32_t> toks;
    int nv = 0;
    std::string draft_path;
    std::string dflash2_path = inkling_test::test_dflash2_path();

    RealModel(const std::string& model_path, const std::string& draft) : mg(model_path), draft_path(draft) {
        mc = InklingConfig::from_gguf(mg);
        mc.recompute_logical_layers();
        mt = InklingTokenizer::from_gguf(mg);
        LoadOptions lo;
        lo.ctrl_dtype = ScalarDType::F16;
        mw = InklingWeights::load_from_gguf(mg, mc, lo);
        for (int i = 0; i < 12; ++i) {
            text += "Paragraph " + std::to_string(i) + ": looped transformers reuse a core block several times, "
                    "and speculative decoding verifies drafted tokens in one batch. ループ型の変換器は計算を再利用する。";
        }
        toks = mt.encode(text);
        nv = mc.n_vocab_unpadded;
    }
};

static auto argmax(const std::vector<float>& v) { return std::max_element(v.begin(), v.end()) - v.begin(); }

// Block 7's own cosine: no epsilon or size guard, unlike cosine() above.
static double logits_cosine(const std::vector<float>& x, const std::vector<float>& y) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        dot += double(x[i]) * y[i]; na += double(x[i]) * x[i]; nb += double(y[i]) * y[i];
    }
    return dot / std::sqrt(na * nb);
}

// (a) 8-token prefill chunks (B <= 8 GEMV kernels, the same as decode) vs token-by-token decode:
//     bitwise equal only if every chunk sees its own positions (the old pinned d_pos_ copy raced).
static void test_multi_chunk_prefill(const RealModel& m) {
    const InklingWeights& mw = m.mw;
    const std::vector<int32_t>& toks = m.toks;
    EngineOptions eo;
    eo.max_context = 4096;
    eo.prefill_chunk = 8;
    InklingEngine eng(mw, eo);
    std::vector<float> pf, dc;
    eng.prefill(toks, &pf);
    eng.reset();
    for (size_t i = 0; i < toks.size(); ++i) eng.decode_step(toks[i], SamplerParams{}, i + 1 == toks.size() ? &dc : nullptr);
    const float e = max_abs_diff(pf, dc);
    printf("[Test multi-chunk prefill (%zu tokens, chunk 8) == decode] max_abs=%.3e %s\n", toks.size(), e, pass_fail(e == 0.0f));
}

// (s) Stage 4B: 4 sequences decoded together (continuous batching: admitted at different steps, prompt
//     lengths across chunk boundaries and the SWA ring wrap, greedy and temp 0.7 rows) == each one alone
//     on a max_batch = 1 engine, token for token, with bitwise-equal last-prefill logits. Every K/V format.
static void test_continuous_batching_vs_solo(const RealModel& m) {
    const InklingWeights& mw = m.mw;
    const std::vector<int32_t>& toks = m.toks;
    for (KVCacheType kvt : kAllKV) {
        const int n_seq = 4, n_gen = 24;
        const int plen[n_seq] = {37, 530, 1100, 1700};
        const int admit[n_seq] = {0, 3, 5, 9};
        std::vector<std::vector<int32_t>> prompts(n_seq);
        for (int q = 0; q < n_seq; ++q) {
            for (int i = 0; static_cast<int>(prompts[q].size()) < plen[q]; ++i) prompts[q].push_back(toks[(i * (q + 1) + q * 7) % toks.size()]);
        }
        std::vector<SamplerParams> sp(n_seq);
        sp[1].temperature = 0.7f; sp[1].top_p = 0.9f; sp[1].seed = 11;
        sp[3].temperature = 0.7f; sp[3].top_p = 0.9f; sp[3].seed = 29;
        auto seed_at = [&](int q, int step) { SamplerParams p = sp[q]; p.seed += static_cast<uint64_t>(step) * 1315423911ULL; return p; };
        std::vector<std::vector<int32_t>> solo(n_seq), multi(n_seq);
        std::vector<std::vector<float>> solo_lg(n_seq), multi_lg(n_seq);
        {
            EngineOptions eo1;
            eo1.max_context = 2048;
            eo1.kv_type = kvt;
            InklingEngine e1(mw, eo1);
            for (int q = 0; q < n_seq; ++q) {
                e1.reset();
                e1.prefill(prompts[q], &solo_lg[q]);
                int32_t t = static_cast<int32_t>(std::max_element(solo_lg[q].begin(), solo_lg[q].end()) - solo_lg[q].begin());
                for (int g = 0; g < n_gen; ++g) {
                    solo[q].push_back(t);
                    t = e1.decode_step(t, seed_at(q, g), nullptr);
                }
            }
        }
        {
            EngineOptions eo4;
            eo4.max_context = 2048;
            eo4.max_batch = n_seq;
            eo4.kv_type = kvt;
            InklingEngine e4(mw, eo4);
            std::vector<int32_t> cur(n_seq);
            std::vector<int> started(n_seq, 0);
            for (int step = 0; ; ++step) {
                for (int q = 0; q < n_seq; ++q) {
                    if (!started[q] && step >= admit[q]) {
                        e4.reset_slot(q);
                        // interleaved chunked prefill: one 512-token chunk per call
                        for (int off = 0; off < plen[q]; off += e4.prefill_chunk()) {
                            const int n = std::min(e4.prefill_chunk(), plen[q] - off);
                            e4.prefill_slot_chunk(q, prompts[q].data() + off, n, off + n == plen[q] ? &multi_lg[q] : nullptr);
                        }
                        cur[q] = static_cast<int32_t>(std::max_element(multi_lg[q].begin(), multi_lg[q].end()) - multi_lg[q].begin());
                        started[q] = 1;
                    }
                }
                std::vector<int> sl;
                std::vector<int32_t> tk, out;
                std::vector<SamplerParams> ps;
                for (int q = n_seq - 1; q >= 0; --q) {  // reversed row order: rows != slot ids
                    if (!started[q] || static_cast<int>(multi[q].size()) >= n_gen) continue;
                    multi[q].push_back(cur[q]);
                    if (static_cast<int>(multi[q].size()) == n_gen) continue;
                    sl.push_back(q);
                    tk.push_back(cur[q]);
                    ps.push_back(seed_at(q, static_cast<int>(multi[q].size()) - 1));
                }
                if (sl.empty()) {
                    bool all = true;
                    for (int q = 0; q < n_seq; ++q) all &= started[q] && static_cast<int>(multi[q].size()) >= n_gen;
                    if (all) break;
                    continue;
                }
                e4.decode_batch(sl, tk, ps, out);
                for (size_t i = 0; i < sl.size(); ++i) cur[sl[i]] = out[i];
            }
        }
        bool ok = true;
        int matched = 0;
        for (int q = 0; q < n_seq; ++q) {
            ok &= solo_lg[q].size() == multi_lg[q].size() &&
                  std::memcmp(solo_lg[q].data(), multi_lg[q].data(), solo_lg[q].size() * 4) == 0;
            for (int g = 0; g < n_gen; ++g) matched += solo[q][g] == multi[q][g];
        }
        ok &= matched == n_seq * n_gen;
        printf("[Test 4-slot continuous batching vs solo kv=%s (prompts 37/530/1100/1700, greedy+temp0.7)] tokens %d/%d, "
               "prefill logits bitwise=%d %s\n", kv_cache_type_name(kvt), matched, n_seq * n_gen, (int)ok, pass_fail(ok));
    }
}

// (q) GPU presence / frequency penalties on the real model. decode_step with penalties: CUDA Graph on ==
//     off bitwise (tokens and penalized logits), greedy == the host TokenPolicy reference token for token
//     with bitwise-equal penalized rows; the zero-penalty graph afterwards is unchanged. decode_batch with
//     penalized and unpenalized slots == each sequence's solo decode_step, bit for bit.
static void test_real_model_penalties(const RealModel& m) {
    const InklingTokenizer& mt = m.mt;
    const InklingWeights& mw = m.mw;
    const std::vector<int32_t>& toks = m.toks;
    const int n_gen = 64;
    const std::vector<int32_t> prompt(toks.begin(), toks.begin() + 120);
    const float pres = 1.5f, freq = 2.0f; // the prompt-copying continuation needs a strong push to move
    // gen: tokens; lgs: per-step logits rows returned by decode_step
    auto run_gpu = [&](InklingEngine& eng, SamplerParams sp, std::vector<int32_t>& gen, std::vector<std::vector<float>>& lgs) {
        eng.reset();
        std::vector<float> lg;
        eng.prefill(prompt, &lg);
        int32_t t = static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
        const uint64_t seed0 = sp.seed;
        gen.assign(1, t);
        lgs.clear();
        for (int g = 1; g < n_gen; ++g) {
            if ((sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f) && !mt.is_special(t)) {
                eng.record_penalty_token(0, t);
            }
            sp.seed = seed0 + static_cast<uint64_t>(g) * 1315423911ULL;
            lgs.emplace_back();
            t = eng.decode_step(t, sp, &lgs.back());
            gen.push_back(t);
        }
    };
    SamplerParams pg;
    pg.presence_penalty = pres;
    pg.frequency_penalty = freq;
    SamplerParams ps = pg;
    ps.temperature = 0.7f; ps.top_p = 0.9f; ps.seed = 17;
    std::vector<int32_t> g_on, g_off, s_on, s_off, plain0, plain1, ref;
    std::vector<std::vector<float>> l_on, l_off, ls_on, ls_off, l_tmp, l_ref;
    {
        EngineOptions eo;
        eo.max_context = 2048;
        InklingEngine eng(mw, eo);
        run_gpu(eng, SamplerParams{}, plain0, l_tmp);
        run_gpu(eng, pg, g_on, l_on);
        run_gpu(eng, ps, s_on, ls_on);
        run_gpu(eng, SamplerParams{}, plain1, l_tmp);
        // host reference: unpenalized GPU rows, TokenPolicy penalties + greedy on the host
        eng.reset();
        std::vector<float> lg;
        eng.prefill(prompt, &lg);
        TokenPolicy pol(mt, pres, freq, nullptr, false);
        GenParams gp;
        gp.temperature = 0.0f;
        int32_t t = pol.sample(lg, gp, 0);
        ref.assign(1, t);
        for (int g = 1; g < n_gen; ++g) {
            l_ref.emplace_back();
            eng.decode_step(t, SamplerParams{}, &l_ref.back());
            t = pol.sample(l_ref.back(), gp, 0); // penalizes l_ref.back() in place
            ref.push_back(t);
        }
    }
    {
        EngineOptions eo;
        eo.max_context = 2048;
        eo.use_cuda_graph = false;
        InklingEngine eng(mw, eo);
        run_gpu(eng, pg, g_off, l_off);
        run_gpu(eng, ps, s_off, ls_off);
    }
    auto rows_eq = [](const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i].size() != b[i].size() || std::memcmp(a[i].data(), b[i].data(), a[i].size() * 4) != 0) return false;
        }
        return true;
    };
    int differs = 0;
    for (int g = 0; g < n_gen; ++g) differs += g_on[g] != plain0[g];
    const bool graph_eq = g_on == g_off && rows_eq(l_on, l_off) && s_on == s_off && rows_eq(ls_on, ls_off);
    const bool ref_eq = g_on == ref && rows_eq(l_on, l_ref);
    const bool plain_eq = plain0 == plain1;
    printf("[Test decode_step GPU penalties (pres %.1f freq %.1f, %d tokens)] graph on==off bitwise=%d, greedy == host "
           "TokenPolicy tokens+rows=%d, differs from unpenalized at %d steps, zero-penalty graph unchanged=%d %s\n",
           pres, freq, n_gen, (int)graph_eq, (int)ref_eq, differs, (int)plain_eq,
           pass_fail(graph_eq && ref_eq && plain_eq && differs > 0));

    // decode_batch: slots {0: penalized greedy, 1: unpenalized greedy, 2: penalized greedy / temp 0.7}
    for (int variant = 0; variant < 2; ++variant) {
        const int n_seq = 3;
        std::vector<std::vector<int32_t>> prompts(n_seq);
        for (int q = 0; q < n_seq; ++q) prompts[q].assign(toks.begin() + q * 40, toks.begin() + q * 40 + 90 + q * 17);
        std::vector<SamplerParams> sp(n_seq);
        sp[0] = pg;
        sp[2] = variant == 0 ? pg : ps;
        sp[2].presence_penalty = 1.2f;
        sp[2].frequency_penalty = -0.3f;
        auto at = [&](int q, int g) { SamplerParams p = sp[q]; p.seed += static_cast<uint64_t>(g) * 1315423911ULL; return p; };
        auto pen = [&](int q) { return sp[q].presence_penalty != 0.0f || sp[q].frequency_penalty != 0.0f; };
        std::vector<std::vector<int32_t>> solo(n_seq), multi(n_seq);
        std::vector<std::vector<std::vector<float>>> solo_l(n_seq), multi_l(n_seq);
        {
            EngineOptions eo;
            eo.max_context = 2048;
            InklingEngine e1(mw, eo);
            for (int q = 0; q < n_seq; ++q) {
                e1.reset();
                std::vector<float> lg;
                e1.prefill(prompts[q], &lg);
                int32_t t = static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
                solo[q].push_back(t);
                for (int g = 1; g < 32; ++g) {
                    if (pen(q) && !mt.is_special(t)) e1.record_penalty_token(0, t);
                    solo_l[q].emplace_back();
                    t = e1.decode_step(t, at(q, g), &solo_l[q].back());
                    solo[q].push_back(t);
                }
            }
        }
        {
            EngineOptions eo;
            eo.max_context = 2048;
            eo.max_batch = n_seq;
            InklingEngine e3(mw, eo);
            // stale counts from a previous request on slot 2 must be cleared by reset_slot
            e3.record_penalty_token(2, 42);
            std::vector<int32_t> cur(n_seq);
            for (int q = 0; q < n_seq; ++q) {
                e3.reset_slot(q);
                std::vector<float> lg;
                e3.prefill_slot(q, prompts[q], &lg);
                cur[q] = static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
                multi[q].push_back(cur[q]);
            }
            for (int g = 1; g < 32; ++g) {
                std::vector<int> sl;
                std::vector<int32_t> tk, out;
                std::vector<SamplerParams> sps;
                for (int q = n_seq - 1; q >= 0; --q) {  // rows != slot ids
                    if (pen(q) && !mt.is_special(cur[q])) e3.record_penalty_token(q, cur[q]);
                    sl.push_back(q);
                    tk.push_back(cur[q]);
                    sps.push_back(at(q, g));
                }
                const std::vector<bool> want(n_seq, true);
                std::vector<std::vector<float>> rows;
                e3.decode_batch(sl, tk, sps, out, &want, &rows);
                for (size_t i = 0; i < sl.size(); ++i) {
                    cur[sl[i]] = out[i];
                    multi[sl[i]].push_back(out[i]);
                    multi_l[sl[i]].push_back(rows[i]);
                }
            }
        }
        bool ok = true;
        int matched = 0;
        for (int q = 0; q < n_seq; ++q) {
            ok &= rows_eq(solo_l[q], multi_l[q]);
            for (int g = 0; g < 32; ++g) matched += solo[q][g] == multi[q][g];
        }
        ok &= matched == n_seq * 32;
        printf("[Test decode_batch GPU penalties mixed slots (%s)] tokens %d/%d, logits rows bitwise=%d %s\n",
               variant == 0 ? "all greedy" : "greedy + temp0.7", matched, n_seq * 32, (int)ok, pass_fail(ok));
    }
}

// (p) prefix checkpoint at a chunk boundary (1536, past the SWA ring wrap): snapshot, decode on, capture,
//     clobber the engine, restore, prefill the suffix == cold prefill of the whole prompt, bit for bit
static void test_prefix_checkpoint_at_chunk_boundary(const RealModel& m, InklingEngine& eng) {
    const std::vector<int32_t>& toks = m.toks;
    std::vector<int32_t> lt;
    while (lt.size() < 1700) lt.insert(lt.end(), toks.begin(), toks.end());
    lt.resize(1700);
    const int Lc = 1536;
    std::vector<float> cold, warm;
    eng.reset();
    eng.prefill(lt, &cold);
    eng.reset();
    eng.prefill(std::vector<int32_t>(lt.begin(), lt.begin() + Lc));
    eng.snapshot_conv();
    for (int i = 0; i < 100; ++i) eng.decode_step(1000 + i);
    const bool intact = eng.kept_kv_intact(Lc, eng.current_pos());
    PrefixCheckpoint cp;
    eng.capture_checkpoint(std::vector<int32_t>(lt.begin(), lt.begin() + Lc), cp, true);
    eng.reset();
    eng.prefill(std::vector<int32_t>(lt.rbegin(), lt.rend()));  // overwrite every cache row in use
    eng.restore_checkpoint(cp);
    eng.prefill(std::vector<int32_t>(lt.begin() + Lc, lt.end()), &warm);
    const float e = max_abs_diff(cold, warm);
    printf("[Test prefix checkpoint restore kv=%s (L=%d of %zu, %.1f MB) == cold prefill] intact=%d max_abs=%.3e %s\n",
           kv_cache_type_name(eng.kv_type()), Lc, lt.size(), cp.bytes() / 1048576.0, (int)intact, e,
           pass_fail(intact && e == 0.0f && cp.kv_type == eng.kv_type()));
    eng.reset();
}

// (p2) prefix checkpoint at an arbitrary position (700 of 850, not a chunk multiple), captured both live
//      and from a conv snapshot after decoding on: restore + suffix prefill is bit for bit the
//      uninterrupted prefill split at 700. Against the cold prefill only chunk shapes differ, and this
//      repetitive prompt is that sensitive to them: the cold 512-token chunking itself is at cos ~0.976
//      from token-by-token decode, and splits at 256..849 land at cos 0.96..0.996 from it (0.996+ on
//      natural text) for every KV format, with or without --prefill-fp32-accum; argmax always agrees.
static void test_prefix_checkpoint_at_arbitrary_position(const RealModel& m, InklingEngine& eng) {
    const std::vector<int32_t>& toks = m.toks;
    std::vector<int32_t> lt;
    while (lt.size() < 850) lt.insert(lt.end(), toks.begin(), toks.end());
    lt.resize(850);
    const int K = 700;
    const std::vector<int32_t> head(lt.begin(), lt.begin() + K), tail(lt.begin() + K, lt.end());
    std::vector<float> cold, split, warm_live, warm_snap;
    eng.reset();
    eng.prefill(lt, &cold);
    eng.reset();
    eng.prefill(head);
    PrefixCheckpoint live, snap;
    eng.capture_checkpoint(head, live);
    eng.snapshot_conv();
    eng.prefill(tail, &split);
    for (int i = 0; i < 20; ++i) eng.decode_step(1000 + i);
    const bool intact = eng.kept_kv_intact(K, eng.current_pos());
    eng.capture_checkpoint(head, snap, true);
    const bool same_bytes = live.kv.size() == snap.kv.size() &&
                            std::memcmp(live.kv.data(), snap.kv.data(), live.kv.size()) == 0 &&
                            live.conv.size() == snap.conv.size() &&
                            std::memcmp(live.conv.data(), snap.conv.data(), live.conv.size()) == 0;
    for (int v = 0; v < 2; ++v) {
        eng.reset();
        eng.prefill(std::vector<int32_t>(lt.rbegin(), lt.rend()));  // overwrite every cache row in use
        eng.restore_checkpoint(v == 0 ? live : snap);
        eng.prefill(tail, v == 0 ? &warm_live : &warm_snap);
    }
    const float e_split = std::max(max_abs_diff(split, warm_live), max_abs_diff(split, warm_snap));
    const double c = logits_cosine(cold, warm_live);
    const bool ok = intact && same_bytes && e_split == 0.0f && c > 0.95 && argmax(cold) == argmax(warm_live);
    printf("[Test prefix checkpoint restore kv=%s at arbitrary L=%d of %zu (%.1f MB)] live==snapshot=%d "
           "vs split prefill max_abs=%.3e, vs cold cos=%.7f argmax %ld/%ld %s\n",
           kv_cache_type_name(eng.kv_type()), K, lt.size(), live.bytes() / 1048576.0, (int)same_bytes, e_split, c,
           (long)argmax(warm_live), (long)argmax(cold), pass_fail(ok));
    eng.reset();
}

// (q) quantized caches on the real model: checkpoints, and the prefill logits vs the F16 cache
static void test_quantized_kv_real_model(const RealModel& m) {
    const InklingWeights& mw = m.mw;
    const std::vector<int32_t>& toks = m.toks;
    std::vector<float> lg[3];
    for (int ti = 0; ti < 3; ++ti) {
        EngineOptions eq;
        eq.max_context = 4096;
        eq.kv_type = kAllKV[ti];
        InklingEngine e(mw, eq);
        if (ti > 0) {
            test_prefix_checkpoint_at_chunk_boundary(m, e);
            test_prefix_checkpoint_at_arbitrary_position(m, e);
        }
        e.reset();
        e.prefill(toks, &lg[ti]);
    }
    for (int ti = 1; ti < 3; ++ti) {
        double dot = 0, na = 0, nb = 0;
        for (size_t i = 0; i < lg[0].size(); ++i) {
            dot += double(lg[0][i]) * lg[ti][i]; na += double(lg[0][i]) * lg[0][i]; nb += double(lg[ti][i]) * lg[ti][i];
        }
        const double cosv = dot / std::sqrt(na * nb);
        const auto am = [](const std::vector<float>& v) { return std::max_element(v.begin(), v.end()) - v.begin(); };
        // Any perturbation of all 48 layers' K/V moves the last logits to cos ~0.994 here (both formats); the
        // quality metric is the teacher-forced NLL (README), this only guards against a broken format.
        printf("[Test real-model prefill logits kv=%s vs f16 (%zu tokens)] cos=%.6f argmax %ld/%ld %s\n",
               kv_cache_type_name(kAllKV[ti]), toks.size(), cosv, (long)am(lg[ti]), (long)am(lg[0]),
               pass_fail(cosv > 0.99 && am(lg[ti]) == am(lg[0])));
    }
}

// (p4) final-hidden tap (engine final_hidden_ptr): the rows after output depth attention + output_norm of every
//      prefill path. Tap off or on, the logits do not change. With the same chunk shapes the tapped rows of the
//      no-logits and last-logits paths equal, bit for bit, the rows the LM-head path writes (all-logits prefill,
//      chunk 64 == logits rows); chunk 8 equals decode_step; chunk 512, a 100-token prompt and packed segments
//      track decode_step row by row (cublas prefill GEMMs, not bitwise).
static void test_final_hidden_tap(const RealModel& m, InklingEngine& eng) {
    const int E = m.mc.n_embd;
    std::vector<int32_t> lt;
    while (lt.size() < 600) lt.insert(lt.end(), m.toks.begin(), m.toks.end());
    lt.resize(600);
    const std::vector<int32_t> t100(lt.begin(), lt.begin() + 100);
    auto read_rows = [&](InklingEngine& e, int n, float* dst) {
        CUDA_CHECK(cudaStreamSynchronize(e.stream()));
        CUDA_CHECK(cudaMemcpy(dst, e.final_hidden_ptr(), static_cast<size_t>(n) * E * sizeof(float), cudaMemcpyDeviceToHost));
    };
    // every chunk's rows, read by the chunk callback while they are resident
    auto prefill_rows = [&](InklingEngine& e, const std::vector<int32_t>& t, std::vector<float>* last,
                            std::vector<float>* all) {
        std::vector<float> rows(t.size() * E, std::numeric_limits<float>::quiet_NaN());
        e.set_chunk_callback([&](int pos0, int n) { read_rows(e, n, rows.data() + static_cast<size_t>(pos0) * E); });
        e.reset();
        e.prefill(t, last, all);
        e.set_chunk_callback(nullptr);
        return rows;
    };
    auto decode_rows = [&](InklingEngine& e, const std::vector<int32_t>& t) {
        std::vector<float> rows(t.size() * E);
        e.reset();
        for (size_t i = 0; i < t.size(); ++i) {
            e.decode_step(t[i], SamplerParams{}, nullptr);
            read_rows(e, 1, rows.data() + i * E);
        }
        return rows;
    };
    struct RowCmp {
        double min_cos = 1.0, mean_cos = 0.0;
        float max_abs = 0.0f;
        bool argmax_ok = true;
    };
    // rows [a0, a0 + n) of a against rows [b0, b0 + n) of b
    auto cmp_rows = [&](const std::vector<float>& a, size_t a0, const std::vector<float>& b, size_t b0, size_t n) {
        RowCmp r;
        for (size_t i = 0; i < n; ++i) {
            const std::vector<float> x(a.begin() + (a0 + i) * E, a.begin() + (a0 + i + 1) * E);
            const std::vector<float> y(b.begin() + (b0 + i) * E, b.begin() + (b0 + i + 1) * E);
            float mabs = 0.0f;
            const double c = cosine(x, y, &mabs);
            const bool finite = std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); });
            r.min_cos = std::min(r.min_cos, finite ? c : -1.0);
            r.mean_cos += c / static_cast<double>(n);
            r.max_abs = finite ? std::max(r.max_abs, mabs) : std::numeric_limits<float>::infinity();
            r.argmax_ok = r.argmax_ok && argmax(x) == argmax(y);
        }
        return r;
    };
    // Bitwise (chunk 64 / 8) is what proves the tap rows are the LM-head input. Against decode_step the other chunk
    // shapes drift on this repetitive prompt no matter the tap: the untapped all-logits path at chunk 64 is itself at
    // min/mean cos 0.767/0.969 over 600 tokens (chunk 256: 0.788/0.969), so those bounds only catch garbage or
    // misplaced rows. Measured (RTX 2080 Ti): 600 tokens 0.800/0.967, 100 tokens 0.886/0.9945, packed seg0
    // 0.920/0.9942, seg1 0.985/0.9973.
    auto report = [](const char* what, const RowCmp& r, bool bitwise, double min_lo = 0.0, double mean_lo = 0.0) {
        const bool ok = bitwise ? (r.max_abs == 0.0f) : (r.min_cos > min_lo && r.mean_cos > mean_lo);
        printf("[Test final hidden tap %s] min_cos=%.7f mean_cos=%.7f max_abs=%.3e argmax_all=%d%s %s\n", what, r.min_cos,
               r.mean_cos, r.max_abs, (int)r.argmax_ok, bitwise ? " (bitwise)" : "", pass_fail(ok));
    };

    // fixture engine (chunk 512): logits unchanged by the tap; 600 = a full no-logits chunk + an 88-row last-logits
    // chunk; 100 = one last-logits chunk
    {
        const bool tap0 = eng.final_hidden_tap();
        std::vector<float> lg_off, lg_on, lg100;
        eng.set_final_hidden_tap(false);
        eng.reset();
        eng.prefill(lt, &lg_off);
        eng.set_final_hidden_tap(true);
        const std::vector<float> r600 = prefill_rows(eng, lt, &lg_on, nullptr);
        const std::vector<float> r100 = prefill_rows(eng, t100, &lg100, nullptr);
        eng.set_final_hidden_tap(false);
        const std::vector<float> dec = decode_rows(eng, lt);
        const float e_lg = max_abs_diff(lg_off, lg_on);
        printf("[Test final hidden tap: prefill logits tap off == on (600 tokens)] tap0=%d max_abs=%.3e %s\n", (int)tap0,
               e_lg, pass_fail(!tap0 && lg_off.size() == lg_on.size() && e_lg == 0.0f));
        report("chunk 512, 600 tokens vs decode_step", cmp_rows(r600, 0, dec, 0, lt.size()), false, 0.75, 0.95);
        report("chunk 512, 100 tokens vs decode_step", cmp_rows(r100, 0, dec, 0, t100.size()), false, 0.85, 0.99);
        eng.reset();
    }
    // chunk 64 (== logits rows): tapped no-logits / last-logits rows == the all-logits LM-head path rows
    {
        EngineOptions eo;
        eo.max_context = 1024;
        eo.prefill_chunk = 64;
        InklingEngine e(m.mw, eo);
        std::vector<float> all;
        const std::vector<float> r_main = prefill_rows(e, t100, nullptr, &all);
        e.set_final_hidden_tap(true);
        std::vector<float> last;
        const std::vector<float> r_tap = prefill_rows(e, t100, &last, nullptr);
        e.set_final_hidden_tap(false);
        report("chunk 64, 100 tokens, tap == LM-head path", cmp_rows(r_tap, 0, r_main, 0, t100.size()), true);
    }
    // chunk 8: 12 no-logits chunks + a 4-row last-logits chunk == decode_step
    {
        EngineOptions eo;
        eo.max_context = 1024;
        eo.prefill_chunk = 8;
        InklingEngine e(m.mw, eo);
        e.set_final_hidden_tap(true);
        std::vector<float> last;
        const std::vector<float> r8 = prefill_rows(e, t100, &last, nullptr);
        e.set_final_hidden_tap(false);
        const std::vector<float> dec = decode_rows(e, t100);
        report("chunk 8, 100 tokens vs decode_step", cmp_rows(r8, 0, dec, 0, t100.size()), true);
    }
    // packed: segment rows are row_off .. row_off + n_tokens - 1 of the batch, whichever segment wants logits
    {
        EngineOptions eo;
        eo.max_context = 1024;
        eo.max_batch = 2;
        InklingEngine e(m.mw, eo);
        const std::vector<int32_t> s0(lt.begin() + 3, lt.begin() + 40), s1(lt.begin() + 200, lt.begin() + 250);
        auto slot_decode_rows = [&](int slot, const std::vector<int32_t>& t) {
            std::vector<float> rows(t.size() * E);
            for (size_t i = 0; i < t.size(); ++i) {
                std::vector<int32_t> out;
                e.decode_batch({slot}, {t[i]}, {SamplerParams{}}, out);
                read_rows(e, 1, rows.data() + i * E);
            }
            return rows;
        };
        e.reset();
        const std::vector<float> d0 = slot_decode_rows(0, s0);
        const std::vector<float> d1 = slot_decode_rows(1, s1);
        e.set_final_hidden_tap(true);
        for (int variant = 0; variant < 2; ++variant) {
            const bool want0 = variant == 0; // variant 0: packed logits path; 1: no segment wants logits
            std::vector<PrefillSegment> segs(2);
            segs[0].slot = 0; segs[0].tokens = s0.data(); segs[0].n_tokens = static_cast<int>(s0.size());
            segs[0].want_last_logits = want0;
            segs[1].slot = 1; segs[1].tokens = s1.data(); segs[1].n_tokens = static_cast<int>(s1.size());
            segs[1].want_last_logits = false;
            e.reset();
            std::vector<std::vector<float>> lg;
            e.prefill_slots_packed(segs, &lg);
            std::vector<float> rows((s0.size() + s1.size()) * E);
            read_rows(e, static_cast<int>(s0.size() + s1.size()), rows.data());
            report(want0 ? "packed seg0 (logits) vs decode" : "packed seg0 (no logits) vs decode",
                   cmp_rows(rows, 0, d0, 0, s0.size()), false, 0.9, 0.99);
            report(want0 ? "packed seg1 (no logits, logits batch) vs decode" : "packed seg1 (no-logits batch) vs decode",
                   cmp_rows(rows, s0.size(), d1, 0, s1.size()), false, 0.9, 0.99);
        }
        e.set_final_hidden_tap(false);
    }
}

// (p3b) DSpark (layer 48 feature = final hidden) with the DSpark-head extra (joint_extra 0): the draft turns the tap on
//       while it lives, context checkpoints restore the same drafts and extra feature as (p3), and clear_extra()
//       zeroes the extra feature.
static void test_dspark_final_hidden_checkpoint(const RealModel& m, InklingEngine& eng) {
    const std::vector<int32_t>& toks = m.toks;
    const std::string& draft_path = m.draft_path;
    if (!std::ifstream(draft_path).good()) {
        print_skip("Test DSpark final-hidden context checkpoint", "draft", draft_path);
        return;
    }
    std::vector<int32_t> lt;
    while (lt.size() < 850) lt.insert(lt.end(), toks.begin(), toks.end());
    lt.resize(850);
    const int K = 700;
    const std::vector<int32_t> head(lt.begin(), lt.begin() + K), tail(lt.begin() + K, lt.end());
    eng.set_final_hidden_tap(false);
    bool tap_on = false, extra_nonzero = false, cleared = false;
    bool ok = false;
    {
        DSparkOptions o;
        o.max_draft = 3;
        o.joint_extra = 0;
        DSparkDraft dsp(draft_path, eng, o);
        tap_on = eng.final_hidden_tap();
        eng.set_chunk_callback([&](int pos0, int n) { dsp.inject(pos0, 0, n); });
        auto draft_after = [&](const std::vector<float>& lg) {
            const int32_t a = static_cast<int32_t>(argmax(lg));
            return dsp.draft_block(a, eng.current_pos()).tokens;
        };
        std::vector<float> lg_cold, lg_split, lg_warm;
        eng.reset();
        eng.prefill(lt, &lg_cold);
        const auto d_cold = draft_after(lg_cold);
        eng.reset();
        eng.prefill(head);
        PrefixCheckpoint cp;
        eng.capture_checkpoint(head, cp);
        dsp.capture_context(K, cp.draft, nullptr);
        eng.prefill(tail, &lg_split);
        const auto d_split = draft_after(lg_split);
        const auto extra_split = dsp.extra_feature();
        eng.reset();
        eng.prefill(std::vector<int32_t>(lt.rbegin(), lt.rend()));  // clobbers the draft context too
        eng.restore_checkpoint(cp);
        dsp.restore_context(K, cp.draft);
        eng.prefill(tail, &lg_warm);
        const auto d_warm = draft_after(lg_warm);
        const auto extra_warm = dsp.extra_feature();
        extra_nonzero = std::any_of(extra_warm.begin(), extra_warm.end(), [](float v) { return v != 0.0f; });
        dsp.clear_extra();
        const auto extra_cleared = dsp.extra_feature();
        cleared = std::all_of(extra_cleared.begin(), extra_cleared.end(), [](float v) { return v == 0.0f; });
        eng.set_chunk_callback(nullptr);
        eng.reset();
        ok = d_warm == d_split && max_abs_diff(extra_split, extra_warm) == 0.0f && max_abs_diff(lg_split, lg_warm) == 0.0f &&
             d_warm == d_cold && argmax(lg_warm) == argmax(lg_cold);
        printf("[Test DSpark final-hidden context checkpoint at L=%d of %zu (extra 0)] draft==split=%d extra max_abs=%.3e "
               "draft==cold=%d (%zu tokens) %s\n",
               K, lt.size(), (int)(d_warm == d_split), max_abs_diff(extra_split, extra_warm), (int)(d_warm == d_cold),
               d_warm.size(), pass_fail(ok));
    }
    const bool tap_off = !eng.final_hidden_tap();
    printf("[Test DSpark final-hidden tap ownership + clear_extra] tap on while drafting=%d off after=%d extra nonzero=%d "
           "cleared=%d %s\n",
           (int)tap_on, (int)tap_off, (int)extra_nonzero, (int)cleared, pass_fail(tap_on && tap_off && extra_nonzero && cleared));
}

// (p3) DSpark context checkpoint at an arbitrary position: draft K/V + extra feature captured live at 700
//      (as the server's shared-prefix split does), restored after clobbering both models
static void test_dspark_context_checkpoint(const RealModel& m, InklingEngine& eng) {
    const std::vector<int32_t>& toks = m.toks;
    const std::string& draft_path = m.draft_path;
    if (std::ifstream(draft_path).good()) {
        std::vector<int32_t> lt;
        while (lt.size() < 850) lt.insert(lt.end(), toks.begin(), toks.end());
        lt.resize(850);
        const int K = 700;
        const std::vector<int32_t> head(lt.begin(), lt.begin() + K), tail(lt.begin() + K, lt.end());
        DSparkOptions o;
        o.max_draft = 3;
        DSparkDraft dsp(draft_path, eng, o);
        eng.set_chunk_callback([&](int pos0, int n) { dsp.inject(pos0, 0, n); });
        auto draft_after = [&](const std::vector<float>& lg) {
            const int32_t a = static_cast<int32_t>(argmax(lg));
            return dsp.draft_block(a, eng.current_pos()).tokens;
        };
        std::vector<float> lg_cold, lg_split, lg_warm;
        eng.reset();
        eng.prefill(lt, &lg_cold);
        const auto d_cold = draft_after(lg_cold);
        eng.reset();
        eng.prefill(head);
        PrefixCheckpoint cp;
        eng.capture_checkpoint(head, cp);
        dsp.capture_context(K, cp.draft, nullptr);
        eng.prefill(tail, &lg_split);
        const auto d_split = draft_after(lg_split);
        const auto extra_split = dsp.extra_feature();
        eng.reset();
        eng.prefill(std::vector<int32_t>(lt.rbegin(), lt.rend()));  // clobbers the draft context too
        eng.restore_checkpoint(cp);
        dsp.restore_context(K, cp.draft);
        eng.prefill(tail, &lg_warm);
        const auto d_warm = draft_after(lg_warm);
        const auto extra_warm = dsp.extra_feature();
        eng.set_chunk_callback(nullptr);
        eng.reset();
        const bool ok = d_warm == d_split && max_abs_diff(extra_split, extra_warm) == 0.0f &&
                        max_abs_diff(lg_split, lg_warm) == 0.0f && d_warm == d_cold &&
                        argmax(lg_warm) == argmax(lg_cold);
        printf("[Test DSpark context checkpoint at arbitrary L=%d of %zu (%.1f MB draft)] draft==split=%d "
               "extra max_abs=%.3e, draft==cold=%d (%zu tokens) %s\n",
               K, lt.size(), cp.draft.size() / 1048576.0, (int)(d_warm == d_split),
               max_abs_diff(extra_split, extra_warm), (int)(d_warm == d_cold), d_warm.size(), pass_fail(ok));
    } else {
        print_skip("Test DSpark context checkpoint at arbitrary L", "draft", draft_path);
    }
}

// (p3c) DFlash2 context checkpoint: the ring K/V of the last min(L, 2048) positions captured live at L (as the server's
//       shared-prefix split does) and restored after clobbering both models give the drafts (tokens and confidences,
//       bitwise) of the uninterrupted split prefill, and the tokens of the cold prefill. L = 700 (< window),
//       2500 (> window) and, on an 8192-context engine, 4300 (the saved window straddles ring slot 4095 -> 0).
//       context_intact follows the ring: positions overwritten by a later wrap (or that would be) are reported.
//       The CUDA Graph and eager draft paths agree bitwise.
static void test_dflash2_context_checkpoint(const RealModel& m, InklingEngine& eng) {
    const std::string& path = m.dflash2_path;
    if (!std::ifstream(path).good()) {
        print_skip("Test DFlash2 context checkpoint", "dflash2 draft", path);
        return;
    }
    auto run = [&](InklingEngine& e, int L) {
        std::vector<int32_t> lt;
        while (static_cast<int>(lt.size()) < L + 150) lt.insert(lt.end(), m.toks.begin(), m.toks.end());
        lt.resize(L + 150);
        const std::vector<int32_t> head(lt.begin(), lt.begin() + L), tail(lt.begin() + L, lt.end());
        e.set_final_hidden_tap(false);
        DSparkOptions o;
        o.probe_interval = 0;
        o.max_draft = DFlash2Draft::kDefaultMaxDraft;
        DFlash2Draft dsp(path, e, o);
        const bool tap_on = e.final_hidden_tap();
        e.set_chunk_callback([&](int pos0, int n) { dsp.inject(pos0, 0, n); });
        struct Out { std::vector<int32_t> t; std::vector<float> c; };
        auto draft_after = [&](const std::vector<float>& lg) {
            const DraftBlock& b = dsp.draft_block(static_cast<int32_t>(argmax(lg)), e.current_pos());
            return Out{b.tokens, b.conf};
        };
        std::vector<float> lg_cold, lg_split, lg_warm;
        e.reset();
        e.prefill(lt, &lg_cold);
        const Out d_cold = draft_after(lg_cold);
        e.reset();
        e.prefill(head);
        // The longer lt prefill wrote [L, L + 150); a fresh prefill must not count those slots as intact
        const bool fresh_trimmed = dsp.context_intact(L) && !dsp.context_intact(L + 50);
        PrefixCheckpoint cp;
        e.capture_checkpoint(head, cp);
        dsp.capture_context(L, cp.draft, nullptr);
        e.prefill(tail, &lg_split);
        const Out d_split = draft_after(lg_split);
        e.reset();
        e.prefill(std::vector<int32_t>(lt.rbegin(), lt.rend())); // clobbers the draft context too
        e.restore_checkpoint(cp);
        dsp.restore_context(L, cp.draft);
        const bool restored_trimmed = dsp.context_intact(L) && !dsp.context_intact(L + 50);
        e.prefill(tail, &lg_warm);
        const Out d_warm = draft_after(lg_warm);
        DSparkOptions eager = dsp.options();
        eager.use_graph = false;
        dsp.set_options(eager);
        const Out d_eager = draft_after(lg_warm);
        e.set_chunk_callback(nullptr);
        const int end = e.current_pos();
        // [L - 2048, L) is intact now (nothing wrapped onto it), not after writes reaching L - 2048 + 4096
        const int p0 = std::max(0, L - dsp.sliding_window());
        bool intact_ok = fresh_trimmed && restored_trimmed && dsp.context_intact(L) && dsp.context_intact(end) && !dsp.context_intact(L, p0 + dsp.ring_len());
        if (end > dsp.ring_len()) intact_ok &= !dsp.context_intact(end - dsp.ring_len() + 100); // its slots were rewritten
        e.reset();
        const size_t want_bytes = 2ull * 5 * std::min(L, dsp.sliding_window()) * 8 * 128 * sizeof(half);
        const bool same_split = d_warm.t == d_split.t && d_warm.c == d_split.c;
        const bool ok = tap_on && same_split && max_abs_diff(lg_split, lg_warm) == 0.0f && d_warm.t == d_cold.t &&
                        argmax(lg_warm) == argmax(lg_cold) && d_eager.t == d_warm.t && d_eager.c == d_warm.c &&
                        cp.draft.size() == want_bytes && intact_ok && d_warm.t.size() == 7;
        printf("[Test DFlash2 context checkpoint at L=%d of %zu (%.1f MB draft)] draft==split=%d (tokens+conf) draft==cold=%d "
               "graph==eager=%d context_intact=%d tap=%d %s\n",
               L, lt.size(), cp.draft.size() / 1048576.0, (int)same_split, (int)(d_warm.t == d_cold.t),
               (int)(d_eager.t == d_warm.t && d_eager.c == d_warm.c), (int)intact_ok, (int)tap_on, pass_fail(ok));
    };
    run(eng, 700);
    run(eng, 2500);
    EngineOptions eo;
    eo.max_context = 8192;
    InklingEngine big(m.mw, eo);
    run(big, 4300);
}

// load_draft_model picks the draft class from general.architecture: DSpark keeps its default D = 3, DFlash2 gets 7
// unless --draft-n was given, and anything else is refused before loading a tensor.
static void test_load_draft_model(const RealModel& m, InklingEngine& eng) {
    if (!std::ifstream(m.draft_path).good() || !std::ifstream(m.dflash2_path).good()) {
        print_skip("Test load_draft_model", "draft", m.draft_path + " / " + m.dflash2_path);
        return;
    }
    DSparkOptions o;
    bool ok = true;
    {
        auto d = load_draft_model(m.draft_path, eng, o);
        ok &= dynamic_cast<DSparkDraft*>(d.get()) != nullptr && d->max_draft() == 3;
    }
    {
        auto d = load_draft_model(m.dflash2_path, eng, o);
        auto* f = dynamic_cast<DFlash2Draft*>(d.get());
        ok &= f && d->max_draft() == 7 && d->adaptive() && d->conf_threshold() == 0.45f && f->ring_len() == 4096 &&
              f->sliding_window() == 2048 && f->block_size() == 8 && f->target_layers() == std::vector<int>{5, 23, 41, 48};
    }
    {
        o.max_draft = 4;
        o.conf_threshold = 0.3f;
        auto d = load_draft_model(m.dflash2_path, eng, o, true);
        ok &= d->max_draft() == 4 && d->conf_threshold() == 0.3f;
    }
    bool refused = false;
    try {
        (void)load_draft_model(inkling_test::test_model_path(), eng, o);
    } catch (const std::runtime_error& e) {
        refused = std::string(e.what()).find("unsupported general.architecture") != std::string::npos;
    }
    printf("[Test load_draft_model dspark / dflash2 / --draft-n / target GGUF refused] %s\n", pass_fail(ok && refused));
}

// (b) verify_tokens_logits: same argmax as verify_tokens, rows equal to decode_step logits
static void test_verify_tokens_logits(const RealModel& m, InklingEngine& eng) {
    const std::vector<int32_t>& toks = m.toks;
    const int nv = m.nv;
    std::vector<float> lg;
    eng.prefill(toks, &lg);
    const int p0 = eng.current_pos();
    std::vector<int32_t> blk = {static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin()), 1000, 2000, 3000};
    std::vector<float> rows;
    auto a1 = eng.verify_tokens_logits(blk, rows);
    eng.accept_verified(1);
    std::vector<float> d0;
    eng.restore_conv_state(p0);
    auto a0 = eng.verify_tokens(blk);
    eng.accept_verified(1);
    eng.restore_conv_state(p0);
    eng.decode_step(blk[0], SamplerParams{}, &d0);
    const float e = max_abs_diff(std::vector<float>(rows.begin(), rows.begin() + nv), d0);
    bool am = a0 == a1;
    for (int b = 0; b < 4; ++b) {
        am &= static_cast<int32_t>(std::max_element(rows.begin() + b * nv, rows.begin() + (b + 1) * nv) - (rows.begin() + b * nv)) == a1[b];
    }
    printf("[Test verify_tokens_logits] argmax_match=%d row0_vs_decode=%.3e %s\n", (int)am, e, pass_fail(am && e == 0.0f));

    // Every row of a B = 2..16 (kMaxVerify) verify == the decode at that position, on a greedy chain (all accepted) and on one
    // rejected half way, and after accept_verified(n_keep) for n_keep in {1, B/2, B} the next decode continues bit
    // for bit. Graphed slot 0, eager (CUDA Graph off), paged slot 0 and paged slot 1 of a two-slot engine.
    const std::vector<int32_t> prompt(toks.begin(), toks.begin() + std::min<size_t>(toks.size(), 256));
    auto sweep = [&](InklingEngine& en, int slot, const char* name) {
        auto start = [&](std::vector<float>* lg) {
            if (slot == 0) { en.reset(); en.prefill(prompt, lg); }
            else { en.reset_slot(slot); en.prefill_slot(slot, prompt, lg); }
        };
        // Slot 0 decodes with decode_step; other slots with a one-row decode_batch (same per-token arithmetic).
        auto step = [&](int32_t t, std::vector<float>& lg) {
            if (slot == 0) { en.decode_step(t, SamplerParams{}, &lg); return; }
            std::vector<int32_t> out;
            const std::vector<bool> want{true};
            std::vector<std::vector<float>> lgs;
            en.decode_batch({slot}, {t}, {SamplerParams{}}, out, &want, &lgs);
            lg = std::move(lgs[0]);
        };
        std::vector<float> lg;
        start(&lg);
        std::vector<int32_t> greedy{static_cast<int32_t>(argmax(lg))};
        for (int i = 0; i + 1 < InklingEngine::kMaxVerify; ++i) {
            step(greedy.back(), lg);
            greedy.push_back(static_cast<int32_t>(argmax(lg)));
        }
        int checked = 0, bad = 0, shape_bad = 0;
        float worst = 0.0f;
        for (int B = 2; B <= InklingEngine::kMaxVerify; ++B) {
            for (int kind = 0; kind < 2; ++kind) {
                const int m = kind == 0 ? B : B / 2;  // leading greedy tokens; the rest are rejected
                std::vector<int32_t> blk(greedy.begin(), greedy.begin() + m);
                for (int j = m; j < B; ++j) blk.push_back(1000 + 37 * j);
                std::vector<std::vector<float>> ref(B);
                start(nullptr);
                for (int b = 0; b < B; ++b) step(blk[b], ref[b]);
                std::vector<int> keeps{1};
                if (B / 2 > 1) keeps.push_back(B / 2);
                keeps.push_back(B);
                for (int n_keep : keeps) {
                    std::vector<float> rows;
                    start(nullptr);
                    const auto am_v = slot == 0 ? en.verify_tokens_logits(blk, rows) : en.verify_tokens_logits_slot(slot, blk, rows);
                    for (int b = 0; b < B; ++b) {
                        const std::vector<float> row(rows.begin() + b * nv, rows.begin() + (b + 1) * nv);
                        const float d = max_abs_diff(row, ref[b]);
                        worst = std::max(worst, d);
                        bad += d != 0.0f;
                        shape_bad += am_v[b] != static_cast<int32_t>(argmax(ref[b]));
                    }
                    // the chain really is accepted up to row m - 1 and rejected at row m (if any)
                    for (int b = 0; b + 1 < B && b + 1 <= m; ++b) shape_bad += (am_v[b] == blk[b + 1]) != (b + 1 < m);
                    if (slot == 0) en.accept_verified(n_keep); else en.accept_verified_slot(slot, n_keep);
                    const int32_t x = am_v[n_keep - 1];
                    std::vector<float> nxt, nxt_ref, tmp;
                    step(x, nxt);
                    start(nullptr);
                    for (int b = 0; b < n_keep; ++b) step(blk[b], tmp);
                    step(x, nxt_ref);
                    const float d = max_abs_diff(nxt, nxt_ref);
                    worst = std::max(worst, d);
                    bad += d != 0.0f;
                    ++checked;
                }
            }
        }
        printf("[Test verify_tokens_logits B=2..16 vs sequential decode %s] %d verify+accept cases, all rows + next "
               "decode max_abs=%.3e mismatched=%d accept-shape errors=%d %s\n",
               name, checked, worst, bad, shape_bad, pass_fail(bad == 0 && shape_bad == 0 && checked > 0));
    };
    sweep(eng, 0, "graphed slot 0");
    {
        EngineOptions eo;
        eo.max_context = 1024;
        eo.use_cuda_graph = false;
        InklingEngine en(m.mw, eo);
        sweep(en, 0, "graph off");
    }
    {
        EngineOptions eo;
        eo.max_context = 1024;
        eo.paged_kv = true;
        eo.kv_pool_mb = 512;
        InklingEngine en(m.mw, eo);
        sweep(en, 0, "paged slot 0");
    }
    {
        EngineOptions eo;
        eo.max_context = 1024;
        eo.max_batch = 2;
        eo.paged_kv = true;
        eo.kv_pool_mb = 512;
        eo.enable_speculative = true;
        InklingEngine en(m.mw, eo);
        sweep(en, 1, "paged slot 1 of 2");
    }
    eng.reset();
}

// verify_speculative_slot on the real model, graphed slot 0 and paged slot 1 of 2, with d = 4, 8, 12, 15 drafts
// (B = 1 + d up to kMaxVerify):
//   temperature 1e-6 with one-hot drafts is the greedy verify (verify_tokens_slot's n and next)
//   flat rows (t5 p0.95: every row falls back to the host) equal the host walk over verify_tokens_logits_slot's rows
//     (build_target_dist + speculative_accept_token, std::mt19937_64(row_seeds[r]) per row), token for token
//   t0.7 p0.9 / t0.9 repeat to the same verdicts for the same seeds
// and the flattest real verify row through the kernel reproduces p (TV) on the sorted and the full path.
static void test_verify_speculative_slot(const RealModel& m, InklingEngine& eng) {
    const std::vector<int32_t> prompt(m.toks.begin(), m.toks.begin() + std::min<size_t>(m.toks.size(), 200));
    std::vector<float> verify_rows;
    auto check = [&](InklingEngine& en, int slot, const char* name, int d_draft) {
        std::vector<float> lg;
        auto start = [&]() {
            if (slot == 0) { en.reset(); en.prefill(prompt, &lg); }
            else { en.reset_slot(slot); en.prefill_slot(slot, prompt, &lg); }
        };
        start();
        const int32_t anchor = static_cast<int32_t>(argmax(lg));
        std::vector<int32_t> blk{anchor, 1000, 2000, 3000, 4000};
        const std::vector<int32_t> tgt = en.verify_tokens_slot(slot, blk);
        en.accept_verified_slot(slot, 1);
        blk = {anchor, tgt[0]}; // accepted once, then rejected
        for (int j = 2; j <= d_draft; ++j) blk.push_back(500 + 1000 * j);
        const int d = static_cast<int>(blk.size()) - 1;
        auto spec = [&](const SamplerParams& sp, int K, const std::vector<int32_t>& ids, const std::vector<float>& qp,
                        const uint64_t* seeds, int32_t* next) {
            start();
            const int n = en.verify_speculative_slot(slot, blk, K, ids.data(), qp.data(), sp, seeds, next);
            en.accept_verified_slot(slot, n + 1);
            return n;
        };
        uint64_t seeds[InklingEngine::kMaxVerify];
        std::mt19937_64 sr(99);
        for (uint64_t& s : seeds) s = sr();

        start();
        const std::vector<int32_t> g = en.verify_tokens_slot(slot, blk);
        int n_ref = 0;
        while (n_ref < d && blk[1 + n_ref] == g[n_ref]) ++n_ref;
        en.accept_verified_slot(slot, n_ref + 1);
        std::vector<int32_t> ids1(blk.begin() + 1, blk.end());
        const std::vector<float> one(d, 1.0f);
        SamplerParams cold;
        cold.temperature = 1e-6f;
        int32_t next_cold = -1;
        const int n_cold = spec(cold, 1, ids1, one, seeds, &next_cold);
        const bool greedy_ok = n_cold == n_ref && next_cold == g[n_ref] && n_ref >= 1;

        // K = 4: the draft token plus three others
        const int K = 4;
        std::vector<int32_t> ids4;
        std::vector<float> q4;
        for (int r = 0; r < d; ++r) {
            for (int32_t id : {blk[1 + r], 7, 8, 9}) ids4.push_back(id);
            for (float v : {0.4f, 0.2f, 0.2f, 0.2f}) q4.push_back(v);
        }
        int fb_mismatch = 0;
        const SamplerParams flat{5.0f, 0, 0.95f, 0.0f, 1};
        for (int rep = 0; rep < 3; ++rep) {
            for (uint64_t& s : seeds) s = sr();
            start();
            std::vector<float> rows;
            en.verify_tokens_logits_slot(slot, blk, rows);
            en.accept_verified_slot(slot, 1);
            if (rep == 0 && slot == 0 && d == 4) verify_rows = rows;
            int n_h = d;
            int32_t next_h = -1;
            SparseDist p, q;
            for (int r = 0; r <= d; ++r) {
                build_target_dist(rows.data() + static_cast<size_t>(r) * m.nv, m.nv, flat, p);
                std::mt19937_64 rng(seeds[r]);
                if (r == d) { next_h = p.sample(std::uniform_real_distribution<double>(0.0, 1.0)(rng)); break; }
                q.ids.assign(ids4.begin() + r * K, ids4.begin() + (r + 1) * K);
                q.probs.assign(q4.begin() + r * K, q4.begin() + (r + 1) * K);
                if (!speculative_accept_token(p, q, blk[1 + r], rng, &next_h)) { n_h = r; break; }
            }
            int32_t next_s = -1;
            const int n_s = spec(flat, K, ids4, q4, seeds, &next_s);
            fb_mismatch += n_s != n_h || next_s != next_h;
        }
        int repeat_mismatch = 0;
        for (const SamplerParams& sp : {SamplerParams{0.7f, 0, 0.9f, 0.0f, 1}, SamplerParams{0.9f, 0, 1.0f, 0.0f, 1}}) {
            int32_t a = -1, b = -1;
            const int na = spec(sp, K, ids4, q4, seeds, &a), nb = spec(sp, K, ids4, q4, seeds, &b);
            repeat_mismatch += na != nb || a != b || a < 0 || a >= m.nv;
        }
        printf("[Test verify_speculative_slot %s d=%d] greedy n=%d next=%d (ref %d %d) flat-fallback mismatches=%d/3 "
               "repeat mismatches=%d %s\n", name, d, n_cold, next_cold, n_ref, g[n_ref], fb_mismatch, repeat_mismatch,
               pass_fail(greedy_ok && fb_mismatch == 0 && repeat_mismatch == 0));
    };
    for (int d : {4, 8, 12, 15}) check(eng, 0, "graphed slot 0", d);
    {
        EngineOptions eo;
        eo.max_context = 1024;
        eo.max_batch = 2;
        eo.paged_kv = true;
        eo.kv_pool_mb = 512;
        eo.enable_speculative = true;
        InklingEngine en(m.mw, eo);
        for (int d : {4, 8, 12, 15}) check(en, 1, "paged slot 1 of 2", d);
    }
    eng.reset();

    if (m.nv != SpecVerifyBench::kV) return;
    // the verify row with the widest t0.8 / p0.9 support
    std::vector<float> row0;
    size_t widest = 0;
    for (size_t r = 0; r * m.nv < verify_rows.size(); ++r) {
        SparseDist p;
        build_target_dist(verify_rows.data() + r * m.nv, m.nv, SamplerParams{0.8f, 0, 0.9f, 0.0f, 1}, p);
        if (row0.empty() || p.ids.size() > widest) {
            widest = p.ids.size();
            row0.assign(verify_rows.begin() + r * m.nv, verify_rows.begin() + (r + 1) * m.nv);
        }
    }
    SpecVerifyBench bench;
    bench.set_rows({&row0});
    std::mt19937_64 r64(5);
    for (const SamplerParams& sp : {SamplerParams{0.8f, 0, 0.9f, 0.0f, 1}, SamplerParams{1.0f, 0, 1.0f, 0.0f, 1}}) {
        SparseDist p;
        build_target_dist(row0.data(), m.nv, sp, p);
        const SparseDist q = spec_verify_q(p, row0, 16, 4);
        double exp_acc = 0.0;
        for (size_t i = 0; i < q.ids.size(); ++i) exp_acc += std::min<double>(q.probs[i], p.prob_of(q.ids[i]));
        const SpecVerifyTrials t = spec_verify_trials(bench, r64, sp, q, 15, 4000, true, &p);
        const double tv = spec_verify_tv(p, t.draft_out);
        const double acc = static_cast<double>(t.accepted) / static_cast<double>(t.draft_out.size());
        printf("[Test GPU speculative verify real row t%.1f p%.1f] support=%zu N=%zu tv=%.4f accept=%.4f (expected %.4f) "
               "fallbacks=%d %s\n", sp.temperature, sp.top_p, p.ids.size(), t.draft_out.size(), tv, acc, exp_acc, t.fallbacks,
               pass_fail(tv < 0.015 && std::fabs(acc - exp_acc) < 0.01 && t.fallbacks == 0 && t.bad == 0));
    }
}

// (c) DSpark CUDA Graph ON vs OFF: identical drafted tokens / candidates (greedy and sampled)
static void test_dspark_graph_on_off(const RealModel& m, InklingEngine& eng) {
    const std::vector<int32_t>& toks = m.toks;
    const std::string& draft_path = m.draft_path;
    if (std::ifstream(draft_path).good()) {
        bool ok = true;
        int checked = 0;
        for (int D = 1; D <= 3; ++D) {
            std::vector<DraftBlock> res[2];
            for (int g = 0; g < 2; ++g) {
                DSparkOptions o;
                o.max_draft = D;
                o.use_graph = g == 0;
                DSparkDraft dsp(draft_path, eng, o);
                eng.reset();
                eng.set_chunk_callback([&](int pos0, int n) { dsp.inject(pos0, 0, n); });
                std::vector<float> lg;
                eng.prefill(toks, &lg);
                eng.set_chunk_callback(nullptr);
                int32_t a = static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
                SamplerParams sp; sp.temperature = 0.8f; sp.top_p = 0.9f;
                for (int step = 0; step < 6; ++step) {
                    const int p = eng.current_pos();
                    res[g].push_back(dsp.draft_block(a, p));
                    res[g].push_back(dsp.draft_block(a, p, &sp, 99 + step));
                    a = eng.decode_step(a, SamplerParams{}, nullptr);
                    dsp.inject(p, 0, 1);
                }
            }
            for (size_t i = 0; i < res[0].size(); ++i) {
                ok &= res[0][i].tokens == res[1][i].tokens && res[0][i].cand_ids == res[1][i].cand_ids &&
                      res[0][i].cand_q == res[1][i].cand_q;
                ++checked;
            }
        }
        printf("[Test DSpark CUDA Graph ON vs OFF (D=1..3, %d blocks)] identical=%d %s\n", checked, (int)ok, pass_fail(ok));
    } else {
        print_skip("Test DSpark CUDA Graph ON vs OFF", "draft", draft_path);
    }
}

// Without the fallback every step drafts, so the step counts these tests compare do not depend on the gate (SpecGate,
// tested on the host). Only the json_schema greedy parity test keeps it on, to cover the fallback.
static DSparkOptions dspark_without_speed_gate() {
    DSparkOptions o;
    o.probe_interval = 0;
    return o;
}

// (e) DSpark with host rows (server_generator.cpp Generator::decode_speculative): penalties, logprobs and a json_schema
//     TokenPolicy run speculatively; greedy output must equal the plain decode loop token for token.
static void test_dspark_host_rows(const RealModel& m, InklingEngine& eng) {
    const InklingTokenizer& mt = m.mt;
    const std::string& draft_path = m.draft_path;
    if (std::ifstream(draft_path).good()) {
        DSparkDraft dsp(draft_path, eng, dspark_without_speed_gate());
        const ChatTokenIds cids = ChatTokenIds::from(mt);
        struct PolicyRowsT final : SpecRowPolicy { // = server_common.hpp PolicyRows
            const GenParams& gp;
            explicit PolicyRowsT(const GenParams& g) : gp(g) {}
            int32_t pick(std::vector<float>& row, int32_t g, uint64_t seed) override {
                return gp.policy->try_accept(g) ? g : gp.policy->sample(row, gp, seed);
            }
            const std::vector<int32_t>* prepare(float* row, int n) override { return gp.policy->prepare_row(row, n); }
            void commit(int32_t t) override { gp.policy->record(t); }
        };
        struct Run { std::vector<int32_t> toks; std::vector<TokenLogprob> lps; DSparkStats st; };
        auto run = [&](const std::vector<int32_t>& prompt, const GenParams& gp, bool spec, int max_new) {
            Run r;
            eng.reset();
            eng.set_chunk_callback([&](int pos0, int n) { dsp.inject(pos0, 0, n); });
            std::vector<float> lg;
            eng.prefill(prompt, &lg);
            eng.set_chunk_callback(nullptr);
            SamplerParams sp;
            sp.temperature = gp.temperature; sp.top_k = gp.top_k; sp.top_p = gp.top_p; sp.min_p = gp.min_p;
            const bool gpu_pen = !gp.policy && (gp.presence_penalty != 0.0f || gp.frequency_penalty != 0.0f);
            sp.presence_penalty = gpu_pen ? gp.presence_penalty : 0.0f;
            sp.frequency_penalty = gpu_pen ? gp.frequency_penalty : 0.0f;
            int32_t tok = gp.policy ? gp.policy->sample(lg, gp, gp.seed) : sample_host(lg, gp, gp.seed);
            std::optional<TokenLogprob> lp;
            if (gp.logprobs) lp = compute_token_logprob(lg, tok, gp.top_logprobs);
            auto is_end = [&](int32_t t) { return t == mt.eos_id() || t == mt.eot_id(); };
            if (spec) {
                PolicyRowsT rows(gp);
                SpecOptions so;
                so.policy = gp.policy ? &rows : nullptr;
                so.is_special = [&](int32_t t) { return mt.is_special(t); };
                so.top_logprobs = gp.logprobs ? gp.top_logprobs : -1;
                so.first_lp = lp ? &*lp : nullptr;
                sp.seed = gp.seed;
                r.st = speculative_generate(eng, dsp, tok, max_new, sp, so, [&](int32_t t, const TokenLogprob* l) {
                    if (is_end(t)) return false;
                    r.toks.push_back(t);
                    if (l) r.lps.push_back(*l);
                    return true;
                });
                return r;
            }
            std::vector<float> row;
            for (int step = 0; step < max_new; ++step) {
                if (is_end(tok)) break;
                r.toks.push_back(tok);
                if (lp) r.lps.push_back(*lp);
                if (step + 1 == max_new) break;
                if (gpu_pen && !mt.is_special(tok)) eng.record_penalty_token(0, tok);
                sp.seed = gp.seed + static_cast<uint64_t>(step) * 1315423911ULL;
                if (gp.policy || gp.logprobs) {
                    const int32_t g = eng.decode_step(tok, sp, &row);
                    tok = gp.policy ? (gp.policy->try_accept(g) ? g : gp.policy->sample(row, gp, sp.seed)) : g;
                    if (gp.logprobs) lp = compute_token_logprob(row, tok, gp.top_logprobs);
                } else {
                    tok = eng.decode_step(tok, sp, nullptr);
                }
            }
            return r;
        };
        auto chat = [&](const std::string& body) {
            ChatRequest cr = parse_chat_request(parse_json(body));
            cr.gp.policy = make_token_policy(mt, cr);
            return cr;
        };
        auto prompt_of = [&](const ChatRequest& cr) { return mt.encode(mt.format_chat(cr.messages, cr.fmt)); };
        auto same_prefix = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
            size_t i = 0;
            while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
            return i;
        };
        // logprob agreement: same top ids, max |diff| over the chosen and top entries
        auto lp_diff = [](const std::vector<TokenLogprob>& a, const std::vector<TokenLogprob>& b, bool& ids_ok) {
            float m = 0.0f;
            ids_ok = a.size() == b.size();
            for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
                ids_ok &= a[i].token_id == b[i].token_id && a[i].top.size() == b[i].top.size();
                m = std::max(m, std::fabs(a[i].logprob - b[i].logprob));
                for (size_t k = 0; k < a[i].top.size() && k < b[i].top.size(); ++k) {
                    ids_ok &= a[i].top[k].token_id == b[i].top[k].token_id;
                    m = std::max(m, std::fabs(a[i].top[k].logprob - b[i].top[k].logprob));
                }
            }
            return m;
        };
        // JSON content of a response: the bytes after the last <|content_text|> up to the end of the message
        auto json_content = [&](const std::vector<int32_t>& t) {
            size_t start = t.size();
            for (size_t i = 0; i < t.size(); ++i) if (t[i] == cids.text) start = i + 1;
            std::string out;
            for (size_t i = start; i < t.size(); ++i) {
                if (t[i] == cids.end_msg || t[i] == cids.end_sampling) break;
                out += mt.decode_token(t[i]);
            }
            return out;
        };
        const char* kSchema = R"("response_format":{"type":"json_schema","json_schema":{"name":"city","strict":true,"schema":{"type":"object","properties":{"name":{"type":"string"},"population":{"type":"integer"},"landmarks":{"type":"array","items":{"type":"string"}}},"required":["name","population","landmarks"],"additionalProperties":false}}})";
        auto json_ok = [&](const ChatRequest& cr, const std::string& content) {
            JsonMatcher m(cr.grammar);
            if (content.empty() || !m.advance(content) || !m.can_finish()) return false;
            try {
                const Json j = parse_json(content);
                return j.is_obj() && j.get("name") && j.get("population") && j.get("landmarks");
            } catch (const std::exception&) {
                return false;
            }
        };
        const std::string user = R"("messages":[{"role":"user","content":"Describe a small fictional harbor town: its name, population and a few landmarks. Repeat nothing."}])";
        // penalties, greedy, n = 96
        {
            ChatRequest a = chat("{" + user + R"(,"temperature":0,"presence_penalty":0.8,"frequency_penalty":0.6,"reasoning_effort":0)" + "}");
            ChatRequest b = chat("{" + user + R"(,"temperature":0,"presence_penalty":0.8,"frequency_penalty":0.6,"reasoning_effort":0)" + "}");
            ChatRequest c = chat("{" + user + R"(,"temperature":0,"reasoning_effort":0)" + "}");
            const auto pr = prompt_of(a);
            const Run ref = run(pr, a.gp, false, 96), sp = run(pr, b.gp, true, 96), nopen = run(pr, c.gp, true, 96);
            const bool ok = ref.toks == sp.toks && ref.toks.size() == 96 && sp.st.accepted > 0;
            printf("[Test DSpark penalties greedy parity (pres 0.8 freq 0.6, n=%zu)] identical=%d (prefix %zu) "
                   "differs_from_unpenalized=%d steps=%lld accepted=%lld/%lld %s\n", ref.toks.size(), (int)(ref.toks == sp.toks),
                   same_prefix(ref.toks, sp.toks), (int)(nopen.toks != ref.toks), (long long)sp.st.steps,
                   (long long)sp.st.accepted, (long long)sp.st.drafted, pass_fail(ok && nopen.toks != ref.toks));
        }
        // logprobs, greedy, n = 64
        {
            ChatRequest a = chat("{" + user + R"(,"temperature":0,"logprobs":true,"top_logprobs":5,"reasoning_effort":0)" + "}");
            const auto pr = prompt_of(a);
            const Run ref = run(pr, a.gp, false, 64), sp = run(pr, a.gp, true, 64);
            bool ids_ok = false;
            const float d = lp_diff(ref.lps, sp.lps, ids_ok);
            const bool ok = ref.toks == sp.toks && ref.toks.size() == 64 && ref.lps.size() == 64 && ids_ok &&
                            d <= 1e-5f && sp.st.accepted > 0;
            printf("[Test DSpark logprobs greedy parity (top 5, n=%zu)] identical=%d top_ids=%d max_lp_diff=%.3e "
                   "steps=%lld accepted=%lld/%lld %s\n", ref.toks.size(), (int)(ref.toks == sp.toks), (int)ids_ok, d,
                   (long long)sp.st.steps, (long long)sp.st.accepted, (long long)sp.st.drafted, pass_fail(ok));
        }
        // json_schema TokenPolicy (thinking + JSON content), greedy, with the speed gate on
        const int n_json = 384;
        {
            dsp.set_options(DSparkOptions{});
            const std::string body = "{" + user + R"(,"temperature":0,"reasoning_effort":0.5,)" + kSchema + "}";
            ChatRequest a = chat(body), b = chat(body);
            const auto pr = prompt_of(a);
            const Run ref = run(pr, a.gp, false, n_json), sp = run(pr, b.gp, true, n_json);
            dsp.set_options(dspark_without_speed_gate());
            const std::string ca = json_content(ref.toks), cb = json_content(sp.toks);
            const bool va = json_ok(a, ca), vb = json_ok(b, cb);
            const bool thought = std::find(sp.toks.begin(), sp.toks.end(), cids.thinking) != sp.toks.end();
            const bool ok = ref.toks == sp.toks && va && vb && sp.st.accepted > 0;
            printf("[Test DSpark json_schema greedy parity (effort 0.5, %zu/%zu tokens, thinking=%d)] identical=%d "
                   "(prefix %zu) valid_json plain=%d spec=%d masked_steps=%d %s\n  %s\n",
                   ref.toks.size(), sp.toks.size(), (int)thought, (int)(ref.toks == sp.toks), same_prefix(ref.toks, sp.toks),
                   (int)va, (int)vb, b.gp.policy->masked_steps(), pass_fail(ok), cb.c_str());
        }
        // combined: json_schema + presence penalty + logprobs, temperature 0.7
        {
            bool ok = true;
            for (uint64_t seed : {1ULL, 2ULL, 3ULL}) {
                const std::string body = "{" + user + R"(,"temperature":0.7,"presence_penalty":0.5,"logprobs":true,"top_logprobs":3,"reasoning_effort":0.5,"seed":)" +
                                         std::to_string(seed) + "," + kSchema + "}";
                ChatRequest a = chat(body);
                const auto pr = prompt_of(a);
                const Run sp = run(pr, a.gp, true, n_json);
                const std::string cb = json_content(sp.toks);
                bool finite = sp.lps.size() == sp.toks.size();
                for (const auto& l : sp.lps) {
                    finite &= std::isfinite(l.logprob) && l.logprob <= 0.0f && l.logprob > kMaskedLogprob;
                    for (const auto& e : l.top) finite &= std::isfinite(e.logprob);
                }
                const bool v = json_ok(a, cb);
                ok &= v && finite && sp.st.steps > 0;
                printf("[Test DSpark json_schema+presence+logprobs temp 0.7 seed=%llu] tokens=%zu valid_json=%d "
                       "finite_logprobs=%d steps=%lld decode_steps=%lld accepted=%lld/%lld\n  %s\n",
                       (unsigned long long)seed, sp.toks.size(), (int)v, (int)finite, (long long)sp.st.steps,
                       (long long)sp.st.decode_steps, (long long)sp.st.accepted, (long long)sp.st.drafted, cb.c_str());
            }
            printf("[Test DSpark json_schema+presence+logprobs temp 0.7 (3 seeds)] %s\n", pass_fail(ok));
        }
    } else {
        print_skip("Test DSpark host-row parity", "draft", draft_path);
    }
}

// (d) Multimodal prefill_multimodal: overriding tokens with exact tok_norm(tok_embd) matches text prefill;
//     overriding with perturbed embeddings changes logits without affecting subsequent text prefill.
static void test_multimodal_prefill(const RealModel& m) {
    const InklingConfig& mc = m.mc;
    const InklingWeights& mw = m.mw;
    const std::vector<int32_t> mm_toks = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
    EngineOptions meo;
    meo.max_context = 4096;
    meo.prefill_chunk = 8; // forces the override [3..10) to split across chunks [0..8) and [8..12)
    InklingEngine meng(mw, meo);
    std::vector<float> ref_lg;
    meng.prefill(mm_toks, &ref_lg);

    // Extract exact tok_norm(tok_embd(id)) on GPU for tokens [3..10)
    const int ov_off = 3, ov_len = 7;
    int32_t* d_ids = dev_upload(std::vector<int32_t>(mm_toks.begin() + ov_off, mm_toks.begin() + ov_off + ov_len));
    float *d_raw = nullptr, *d_nrm = nullptr;
    CUDA_CHECK(cudaMalloc(&d_raw, static_cast<size_t>(ov_len) * mc.n_embd * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nrm, static_cast<size_t>(ov_len) * mc.n_embd * sizeof(float)));
    cuda::launch_embedding_lookup(mw.tok_embd, d_ids, d_raw, ov_len, 0);
    cuda::launch_rms_norm(d_raw, mw.tok_norm, d_nrm, mc.n_embd, ov_len, mc.f_norm_rms_eps, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_exact = dev_download(d_nrm, static_cast<size_t>(ov_len) * mc.n_embd);
    cudaFree(d_ids); cudaFree(d_raw); cudaFree(d_nrm);

    std::vector<float> mm_lg;
    meng.reset();
    meng.prefill_multimodal(mm_toks, {{ov_off, ov_len, h_exact.data()}}, &mm_lg);
    const float exact_err = max_abs_diff(ref_lg, mm_lg);

    std::vector<float> h_pert = h_exact;
    for (float& x : h_pert) x = -x + 0.5f;
    std::vector<float> pert_lg, after_lg;
    meng.reset();
    meng.prefill_multimodal(mm_toks, {{ov_off, ov_len, h_pert.data()}}, &pert_lg);
    const float pert_diff = max_abs_diff(ref_lg, pert_lg);
    meng.reset();
    meng.prefill(mm_toks, &after_lg);
    const float after_err = max_abs_diff(ref_lg, after_lg);

    const bool mm_ok = exact_err == 0.0f && pert_diff > 1e-2f && after_err == 0.0f;
    printf("[Test prefill_multimodal chunk-split override] exact_err=%.3e pert_diff=%.3f post_text_err=%.3e %s\n",
           exact_err, pert_diff, after_err, pass_fail(mm_ok));
}

// (p) Packed prefill: several slots' chunks in one forward (prefill_slots_packed) vs each chunk alone
//     (prefill_slot_chunk). Slots start at non-zero positions, segments are listed out of slot order,
//     lengths straddle 16 (tiled vs GQA attention, token-parallel vs sequential conv) and the totals hit
//     the grouped (> 16), dedup (<= 16) and GEMV-Wo (<= 8) routes.
//     Exactness: one sequence packed twice (rows 0.. and a later row offset, other slots) gives bitwise
//     equal logits and decode rows. Against solo chunks the batch-size-dependent GEMM / MoE routes move
//     the logits by about as much as re-chunking a solo prefill does (cos 0.983-0.9999 for halves on this
//     model), so: same argmax, cos > 0.99, and the next decode_batch (which reads every slot's K/V +
//     conv state, including slots that asked for no logits) has cos > 0.99 rows and agrees on >= 90% of
//     8 teacher-forced greedy steps (near-tie argmaxes may flip).
static void test_packed_prefill(const RealModel& m) {
    const InklingConfig& mc = m.mc;
    const InklingWeights& mw = m.mw;
    const std::vector<int32_t>& toks = m.toks;
    const int nv = m.nv;
    auto cosine = [](const std::vector<float>& x, const std::vector<float>& y) {
        double xy = 0.0, xx = 0.0, yy = 0.0;
        for (size_t i = 0; i < x.size() && i < y.size(); ++i) { xy += double(x[i]) * y[i]; xx += double(x[i]) * x[i]; yy += double(y[i]) * y[i]; }
        return (x.size() == y.size() && xx > 0.0 && yy > 0.0) ? xy / std::sqrt(xx * yy) : -1.0;
    };
    auto argmax = [](const std::vector<float>& v) {
        return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
    };
    // Exact tok_norm(tok_embd) rows of ids, perturbed so the override visibly changes the logits.
    auto override_embeds = [&](const int32_t* ids, int n) {
        int32_t* d_ids = dev_upload(std::vector<int32_t>(ids, ids + n));
        float *d_raw = nullptr, *d_nrm = nullptr;
        CUDA_CHECK(cudaMalloc(&d_raw, static_cast<size_t>(n) * mc.n_embd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_nrm, static_cast<size_t>(n) * mc.n_embd * sizeof(float)));
        cuda::launch_embedding_lookup(mw.tok_embd, d_ids, d_raw, n, 0);
        cuda::launch_rms_norm(d_raw, mw.tok_norm, d_nrm, mc.n_embd, n, mc.f_norm_rms_eps, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h = dev_download(d_nrm, static_cast<size_t>(n) * mc.n_embd);
        cudaFree(d_ids); cudaFree(d_raw); cudaFree(d_nrm);
        for (float& x : h) x = -x + 0.5f;
        return h;
    };
    struct PackCase {
        const char* name;
        std::vector<int> slots, heads, lens;
        std::vector<bool> want;
        int ov_seg = -1; // segment index carrying an EmbedOverride (-1: none)
    };
    const std::vector<PackCase> cases = {
        {"13/37/128/250 B=428", {2, 0, 3, 1}, {64, 7, 300, 0}, {13, 37, 128, 250}, {true, true, false, true}},
        {"1/7/6 B=14", {1, 3, 0}, {40, 0, 5}, {1, 7, 6}, {true, true, true}},
        {"3/5 B=8", {3, 2}, {9, 0}, {3, 5}, {true, false}},
        {"20/37 +override B=57", {0, 2}, {11, 30}, {20, 37}, {true, true}, 1},
        {"4/9 +override B=13", {1, 0}, {0, 17}, {4, 9}, {true, true}, 1},
    };
    for (KVCacheType kvt : kAllKV) {
        // One engine (the weights leave room for one max_batch = 4 workspace): each case runs solo, then
        // again packed from the same reset state.
        EngineOptions peo;
        peo.max_context = 1024;
        peo.max_batch = 4;
        peo.kv_type = kvt;
        InklingEngine e(mw, peo);
        for (const PackCase& pc : cases) {
            if (pc.ov_seg >= 0 && kvt != KVCacheType::F16) continue;
            const size_t ns = pc.slots.size();
            std::vector<std::vector<int32_t>> head(ns), seg(ns);
            for (size_t i = 0; i < ns; ++i) {
                for (int k = 0; k < pc.heads[i]; ++k) head[i].push_back(toks[(k * 3 + i * 11 + 5) % toks.size()]);
                for (int k = 0; k < pc.lens[i]; ++k) seg[i].push_back(toks[(k * (i + 2) + i * 13 + pc.heads[i]) % toks.size()]);
            }
            std::vector<std::vector<EmbedOverride>> ovs(ns);
            std::vector<float> ov_emb;
            if (pc.ov_seg >= 0) {
                const int o = pc.ov_seg, off = 2, n = std::min(6, pc.lens[o] - off);
                ov_emb = override_embeds(seg[o].data() + off, n);
                ovs[o].push_back({off, n, ov_emb.data()});
            }
            auto setup = [&] {
                e.reset();
                for (size_t i = 0; i < ns; ++i) {
                    if (!head[i].empty()) e.prefill_slot_chunk(pc.slots[i], head[i].data(), static_cast<int>(head[i].size()));
                }
            };
            // Greedy decode_batch on every slot of the case, fed the solo run's tokens in both runs.
            const int n_dec = 8;
            std::vector<std::vector<int32_t>> feeds;
            auto decode = [&](std::vector<std::vector<int32_t>>& outs, std::vector<std::vector<float>>& rows0) {
                for (int step = 0; step < n_dec; ++step) {
                    std::vector<SamplerParams> sps(ns);
                    std::vector<bool> want_rows(ns, step == 0);
                    std::vector<int32_t> out;
                    std::vector<std::vector<float>> rows;
                    e.decode_batch(pc.slots, feeds[step], sps, out, &want_rows, &rows);
                    if (step == 0) rows0 = rows;
                    outs.push_back(out);
                    if (static_cast<int>(feeds.size()) == step + 1) feeds.push_back(out);
                }
            };
            // The override must actually reach the packed rows (else solo and packed agree trivially).
            std::vector<float> plain;
            if (pc.ov_seg >= 0) {
                setup();
                const int o = pc.ov_seg;
                e.prefill_slot_chunk(pc.slots[o], seg[o].data(), pc.lens[o], &plain);
            }
            setup();
            std::vector<std::vector<float>> solo_lg(ns), packed_lg, rows_s, rows_p;
            for (size_t i = 0; i < ns; ++i) {
                e.prefill_slot_chunk(pc.slots[i], seg[i].data(), pc.lens[i], pc.want[i] ? &solo_lg[i] : nullptr,
                                     ovs[i].empty() ? nullptr : &ovs[i]);
            }
            std::vector<int> solo_pos(ns);
            for (size_t i = 0; i < ns; ++i) solo_pos[i] = e.slot_pos(pc.slots[i]);
            feeds.assign(1, std::vector<int32_t>(ns));
            for (size_t i = 0; i < ns; ++i) feeds[0][i] = pc.want[i] ? argmax(solo_lg[i]) : seg[i].back();
            std::vector<std::vector<int32_t>> out_s, out_p;
            decode(out_s, rows_s);

            setup();
            std::vector<PrefillSegment> segs(ns);
            for (size_t i = 0; i < ns; ++i) {
                segs[i].slot = pc.slots[i];
                segs[i].tokens = seg[i].data();
                segs[i].n_tokens = pc.lens[i];
                segs[i].want_last_logits = pc.want[i];
                segs[i].overrides = ovs[i].empty() ? nullptr : &ovs[i];
            }
            e.prefill_slots_packed(segs, &packed_lg);
            bool ok = packed_lg.size() == ns;
            double min_cos = 1.0;
            int am_match = 0, am_total = 0;
            for (size_t i = 0; i < ns && ok; ++i) {
                ok &= e.slot_pos(pc.slots[i]) == solo_pos[i] && solo_pos[i] == pc.heads[i] + pc.lens[i];
                if (!pc.want[i]) { ok &= packed_lg[i].empty(); continue; }
                const double c = cosine(solo_lg[i], packed_lg[i]);
                min_cos = std::min(min_cos, c);
                ++am_total;
                am_match += argmax(solo_lg[i]) == argmax(packed_lg[i]);
            }
            ok &= am_match == am_total && min_cos > 0.99;
            double ov_cos = 1.0;
            if (pc.ov_seg >= 0 && ok) {
                ov_cos = cosine(plain, packed_lg[pc.ov_seg]);
                ok &= ov_cos < 0.999;
            }
            decode(out_p, rows_p);
            int dec_match = 0, dec_total = 0;
            double dec_cos = 1.0;
            for (size_t i = 0; i < ns; ++i) dec_cos = std::min(dec_cos, cosine(rows_s[i], rows_p[i]));
            for (int step = 0; step < n_dec; ++step) {
                for (size_t i = 0; i < ns; ++i) {
                    ++dec_total;
                    dec_match += out_s[step][i] == out_p[step][i];
                }
            }
            ok &= dec_cos > 0.99 && dec_match * 10 >= dec_total * 9;
            printf("[Test prefill_slots_packed vs solo chunks kv=%s (%s)] argmax %d/%d min_cos=%.6f%s, "
                   "decode tokens %d/%d step0_cos=%.6f %s\n",
                   kv_cache_type_name(kvt), pc.name, am_match, am_total, min_cos,
                   pc.ov_seg >= 0 ? (std::string(" override_vs_plain_cos=") + std::to_string(ov_cos)).c_str() : "",
                   dec_match, dec_total, dec_cos, pass_fail(ok));
        }
        // Row-offset invariance: sequence A in slots 2 and 0 (rows 0.. and na + nb..) around sequence B in
        // slot 3 must come out bitwise equal, logits and the following decode rows alike.
        const int inv_shapes[4][3] = {{37, 13, 30}, {180, 128, 64}, {5, 3, 9}, {1, 6, 4}};
        for (const auto& sh : inv_shapes) {
            const int na = sh[0], nb = sh[1], hd = sh[2];
            std::vector<int32_t> head, hb, sa, sb;
            for (int k = 0; k < hd; ++k) head.push_back(toks[(k * 3 + 5) % toks.size()]);
            for (int k = 0; k < 17; ++k) hb.push_back(toks[(k * 7 + 1) % toks.size()]);
            for (int k = 0; k < na; ++k) sa.push_back(toks[(k * 2 + 9) % toks.size()]);
            for (int k = 0; k < nb; ++k) sb.push_back(toks[(k * 5 + 3) % toks.size()]);
            e.reset();
            if (hd > 0) {
                e.prefill_slot_chunk(0, head.data(), hd);
                e.prefill_slot_chunk(2, head.data(), hd);
            }
            e.prefill_slot_chunk(3, hb.data(), static_cast<int>(hb.size()));
            std::vector<std::vector<float>> lg, rows;
            e.prefill_slots_packed({{2, sa.data(), na, true}, {3, sb.data(), nb, true}, {0, sa.data(), na, true}}, &lg);
            const bool bit = lg.size() == 3 && lg[0].size() == static_cast<size_t>(nv) && lg[0] == lg[2];
            std::vector<int32_t> out;
            std::vector<bool> want_rows(3, true);
            e.decode_batch({0, 3, 2}, {7, 7, 7}, std::vector<SamplerParams>(3), out, &want_rows, &rows);
            const bool bit_dec = rows[0] == rows[2] && out[0] == out[2];
            printf("[Test prefill_slots_packed row-offset invariance kv=%s (A=%d at rows 0/%d, B=%d, head %d)] "
                   "logits bitwise=%d decode bitwise=%d %s\n", kv_cache_type_name(kvt), na, na + nb, nb, hd,
                   (int)bit, (int)bit_dec, pass_fail(bit && bit_dec));
        }
    }
    // Validation: duplicate slots, oversized totals and out-of-range overrides throw before any launch.
    {
        EngineOptions veo;
        veo.max_context = 2048;
        veo.max_batch = 2;
        InklingEngine ev(mw, veo);
        auto throws = [](auto&& f) { try { f(); } catch (const std::exception&) { return true; } return false; };
        std::vector<int32_t> t600(600, toks[0]);
        std::vector<EmbedOverride> bad_ov = {{3, 4, nullptr}};
        std::vector<float> dummy(static_cast<size_t>(8) * mc.n_embd, 0.0f);
        std::vector<EmbedOverride> oob_ov = {{3, 4, dummy.data()}};
        std::vector<std::vector<float>> lg;
        const bool dup = throws([&] { ev.prefill_slots_packed({{0, t600.data(), 4}, {0, t600.data(), 4}}, &lg); });
        const bool big = throws([&] { ev.prefill_slots_packed({{0, t600.data(), 300}, {1, t600.data(), 300}}, &lg); });
        const bool nul = throws([&] { ev.prefill_slots_packed({{0, t600.data(), 4}, {1, t600.data(), 8, false, &bad_ov}}, &lg); });
        const bool oob = throws([&] { ev.prefill_slots_packed({{0, t600.data(), 4}, {1, t600.data(), 5, false, &oob_ov}}, &lg); });
        const bool emp = throws([&] { ev.prefill_slots_packed({{0, t600.data(), 4}, {1, t600.data(), 0}}, &lg); });
        const bool rng = throws([&] { ev.prefill_slots_packed({{0, t600.data(), 4}, {2, t600.data(), 4}}, &lg); });
        ev.prefill_slots_packed({}, &lg);
        const bool untouched = ev.slot_pos(0) == 0 && ev.slot_pos(1) == 0 && lg.empty();
        const bool vok = dup && big && nul && oob && emp && rng && untouched;
        printf("[Test prefill_slots_packed validation] dup=%d over_chunk=%d null_embeds=%d ov_oob=%d empty=%d "
               "slot_range=%d untouched=%d %s\n", dup, big, nul, oob, emp, rng, untouched, pass_fail(vok));
    }
}

// (q) Paged K/V: the same work on a contiguous engine and on a paged one (pool of 16-row blocks, block
//     tables) must give bitwise equal logits and tokens in every K/V format, for chunked prefill past the
//     SWA window (old SWA blocks recycled, ring wrap at unaligned chunk starts), packed prefill and
//     decode_batch across block boundaries. GPU prefix sharing restores a non-aligned prefix into several
//     slots without copying K/V (copy-on-write of the partial tail block) and must match independent
//     uncached runs bit for bit, with every block reference returned after reset_slot.
static void test_paged_kv(const RealModel& m) {
    const InklingConfig& mc = m.mc;
    const InklingWeights& mw = m.mw;
    const std::vector<int32_t>& toks = m.toks;
    auto argmax = [](const std::vector<float>& v) {
        return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
    };
    auto make_prompt = [&](int n, int salt) {
        std::vector<int32_t> p;
        for (int i = 0; static_cast<int>(p.size()) < n; ++i) p.push_back(toks[(i * (salt + 1) + salt * 7) % toks.size()]);
        return p;
    };
    auto bit_eq = [](const std::vector<float>& a, const std::vector<float>& b) {
        return !a.empty() && a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    // Scenario: slot 1 prefills 1700 tokens in unaligned chunks (crosses n_swa = 1024 and the ring), slot 3
    // 1015 tokens, slots 0 / 2 packed together; then 40 greedy decode_batch steps over all four.
    struct Run {
        std::vector<std::vector<float>> prefill_lg;
        std::vector<std::vector<int32_t>> gen;
        std::vector<std::vector<float>> last_rows;
        PagedKVStats st;
        bool inv = true;
    };
    auto scenario = [&](InklingEngine& e) {
        Run r;
        const std::vector<int32_t> p1 = make_prompt(1700, 1), p3 = make_prompt(1015, 3);
        const std::vector<int32_t> p0 = make_prompt(77, 5), p2 = make_prompt(150, 6);
        e.reset();
        const int ch1[] = {300, 512, 77, 512, 299};
        std::vector<float> lg;
        int off = 0;
        for (int n : ch1) {
            e.prefill_slot_chunk(1, p1.data() + off, n, off + n == 1700 ? &lg : nullptr);
            off += n;
        }
        r.prefill_lg.push_back(lg);
        e.prefill_slot_chunk(3, p3.data(), 509, nullptr);
        e.prefill_slot_chunk(3, p3.data() + 509, 506, &lg);
        r.prefill_lg.push_back(lg);
        std::vector<std::vector<float>> plg;
        e.prefill_slots_packed({{2, p2.data(), 150, true}, {0, p0.data(), 77, true}}, &plg);
        r.prefill_lg.insert(r.prefill_lg.end(), plg.begin(), plg.end());
        std::vector<int> sl = {3, 0, 2, 1};
        std::vector<int32_t> cur = {argmax(r.prefill_lg[1]), argmax(r.prefill_lg[3]), argmax(r.prefill_lg[2]), argmax(r.prefill_lg[0])};
        r.gen.assign(4, {});
        for (int step = 0; step < 40; ++step) {
            std::vector<int32_t> out;
            std::vector<bool> want(4, step == 39);
            std::vector<std::vector<float>> rows;
            e.decode_batch(sl, cur, std::vector<SamplerParams>(4), out, &want, &rows);
            if (step == 39) r.last_rows = rows;
            for (int i = 0; i < 4; ++i) r.gen[i].push_back(out[i]);
            cur = out;
        }
        r.st = e.paged_kv_stats();
        std::string why;
        r.inv = e.paged_check_invariants(&why);
        if (!r.inv) printf("  invariants: %s\n", why.c_str());
        return r;
    };
    for (KVCacheType kvt : kAllKV) {
        EngineOptions ceo;
        ceo.max_context = 2048;
        ceo.max_batch = 4;
        ceo.kv_type = kvt;
        Run rc, rp;
        {
            InklingEngine ec(mw, ceo);
            rc = scenario(ec);
        }
        EngineOptions peo = ceo;
        peo.paged_kv = true;
        peo.kv_pool_mb = 768;
        {
            InklingEngine ep(mw, peo);
            rp = scenario(ep);
        }
        bool pf = rc.prefill_lg.size() == rp.prefill_lg.size();
        for (size_t i = 0; pf && i < rc.prefill_lg.size(); ++i) pf &= bit_eq(rc.prefill_lg[i], rp.prefill_lg[i]);
        bool dec = rc.gen == rp.gen && rc.last_rows.size() == 4;
        for (size_t i = 0; dec && i < 4; ++i) dec &= bit_eq(rc.last_rows[i], rp.last_rows[i]);
        // 1740 positions -> 109 full blocks for slot 1; SWA keeps <= ring blocks per slot.
        const bool used = rp.st.full_used == kv_blocks_for(1740) + kv_blocks_for(1055) + kv_blocks_for(117) + kv_blocks_for(190) &&
                          rp.st.swa_used <= 4 * paged_swa_ring_blocks(mc.n_swa, 512) && rp.st.swa_used < rp.st.full_used;
        printf("[Test paged K/V vs contiguous kv=%s (chunks 300/512/77/512/299 to 1700, 1015, packed 150+77, 40 decode steps)] "
               "prefill bitwise=%d decode bitwise=%d blocks full=%d swa=%d of %d/%d invariants=%d %s\n",
               kv_cache_type_name(kvt), (int)pf, (int)dec, rp.st.full_used, rp.st.swa_used, rp.st.full_total,
               rp.st.swa_total, (int)rp.inv, pass_fail(pf && dec && used && rp.inv));
    }

    // GPU prefix sharing + copy-on-write: prefix P (non-aligned length) prefilled in slot 0 and registered,
    // restored into slots 1..3 with different suffixes; every logit row and decoded token must equal an
    // uncached run of the same tokens (same chunking of P) on a contiguous engine.
    struct ShareCase {
        KVCacheType kvt;
        int plen;
    };
    const ShareCase share_cases[] = {{KVCacheType::F16, 58}, {KVCacheType::F16, 634}, {KVCacheType::INT8, 634},
                                     {KVCacheType::INT4, 634}};
    for (const ShareCase& sc : share_cases) {
        const std::vector<int32_t> P = make_prompt(sc.plen, 11);
        std::vector<std::vector<int32_t>> full(4);
        for (int q = 0; q < 4; ++q) {
            full[q] = P;
            const std::vector<int32_t> suf = make_prompt(22 + q, 20 + q);
            full[q].insert(full[q].end(), suf.begin(), suf.end());
        }
        auto prefill_P = [&](InklingEngine& e, int slot) {
            for (int off = 0; off < sc.plen; off += 256) e.prefill_slot_chunk(slot, P.data() + off, std::min(256, sc.plen - off));
        };
        auto decode_all = [&](InklingEngine& e, std::vector<int32_t> cur, std::vector<std::vector<int32_t>>& gen) {
            gen.assign(4, {});
            for (int step = 0; step < 20; ++step) {
                std::vector<int32_t> out;
                e.decode_batch({0, 1, 2, 3}, cur, std::vector<SamplerParams>(4), out);
                for (int q = 0; q < 4; ++q) gen[q].push_back(out[q]);
                cur = out;
            }
        };
        EngineOptions ceo;
        ceo.max_context = 2048;
        ceo.max_batch = 4;
        ceo.kv_type = sc.kvt;
        std::vector<std::vector<float>> ref_lg(4);
        std::vector<std::vector<int32_t>> ref_gen;
        {
            InklingEngine ec(mw, ceo);
            std::vector<int32_t> cur(4);
            for (int q = 0; q < 4; ++q) {
                ec.reset_slot(q);
                prefill_P(ec, q);
                ec.prefill_slot_chunk(q, full[q].data() + sc.plen, 22 + q, &ref_lg[q]);
                cur[q] = argmax(ref_lg[q]);
            }
            decode_all(ec, cur, ref_gen);
        }
        EngineOptions peo = ceo;
        peo.paged_kv = true;
        peo.kv_pool_mb = 512;
        InklingEngine ep(mw, peo);
        std::vector<std::vector<float>> lg(4);
        std::vector<int32_t> cur(4);
        prefill_P(ep, 0);
        const bool reg = ep.paged_register_prefix(0, full[0], sc.plen, {});
        const bool reg_again = ep.paged_register_prefix(0, full[0], sc.plen, {});
        const PagedKVStats st_reg = ep.paged_kv_stats();
        int restored = 0;
        for (int q = 1; q < 4; ++q) {
            ep.reset_slot(q);
            restored += ep.paged_restore_prefix(q, full[q], {}) == sc.plen;
        }
        const PagedKVStats st_res = ep.paged_kv_stats();
        // the suffixes: slot 0 alone, slots 1..3 packed (copy-on-write of the shared tail in both paths)
        ep.prefill_slot_chunk(0, full[0].data() + sc.plen, 22, &lg[0]);
        std::vector<std::vector<float>> plg;
        ep.prefill_slots_packed({{1, full[1].data() + sc.plen, 23, true}}, &plg);
        lg[1] = plg[0];
        ep.prefill_slot_chunk(2, full[2].data() + sc.plen, 24, &lg[2]);
        ep.prefill_slot_chunk(3, full[3].data() + sc.plen, 25, &lg[3]);
        const PagedKVStats st_cow = ep.paged_kv_stats();
        for (int q = 0; q < 4; ++q) cur[q] = argmax(lg[q]);
        std::vector<std::vector<int32_t>> gen;
        decode_all(ep, cur, gen);
        bool bit = true;
        for (int q = 0; q < 4; ++q) bit &= bit_eq(ref_lg[q], lg[q]);
        const bool tok_eq = gen == ref_gen;
        // nothing allocated by the restores; one copy per pool per writer of the shared tail
        const bool zero_copy = restored == 3 && st_res.full_used == st_reg.full_used && st_res.swa_used == st_reg.swa_used;
        const uint64_t want_cow = (sc.plen % 16) ? 8 : 0;
        const bool cow_ok = st_cow.cow_copies == want_cow;
        for (int q = 0; q < 4; ++q) ep.reset_slot(q);
        const PagedKVStats st_end = ep.paged_kv_stats();
        std::string why;
        const bool inv = ep.paged_check_invariants(&why);
        const bool no_leak = inv && st_end.full_used == 0 && st_end.swa_used == 0 &&
                             st_end.full_cached == kv_blocks_for(sc.plen) && st_end.prefix_entries == 1;
        ep.paged_clear_prefixes();
        const PagedKVStats st_clr = ep.paged_kv_stats();
        const bool cleared = st_clr.full_cached == 0 && st_clr.swa_cached == 0 && ep.paged_check_invariants();
        printf("[Test paged prefix sharing kv=%s (P=%d restored into 3 slots, suffixes 22-25, 20 decode steps)] "
               "logits bitwise=%d tokens=%d zero_copy_restore=%d cow=%llu refs_after_reset_ok=%d%s %s\n",
               kv_cache_type_name(sc.kvt), sc.plen, (int)bit, (int)tok_eq, (int)zero_copy,
               (unsigned long long)st_cow.cow_copies, (int)no_leak, inv ? "" : (" (" + why + ")").c_str(),
               pass_fail(reg && !reg_again && bit && tok_eq && zero_copy && cow_ok && no_leak && cleared));
    }

    // Host checkpoints still work on a paged engine (rows gathered / scattered through the block table).
    {
        EngineOptions peo;
        peo.max_context = 2048;
        peo.max_batch = 2;
        peo.paged_kv = true;
        peo.kv_pool_mb = 512;
        InklingEngine ep(mw, peo);
        const std::vector<int32_t> p = make_prompt(1300, 4);
        std::vector<float> direct, restored;
        ep.prefill_slot_chunk(0, p.data(), 512);
        ep.prefill_slot_chunk(0, p.data() + 512, 588);
        PrefixCheckpoint cp;
        ep.capture_checkpoint_slot(0, std::vector<int32_t>(p.begin(), p.begin() + 1100), cp);
        ep.prefill_slot_chunk(0, p.data() + 1100, 200, &direct);
        ep.reset_slot(0);
        ep.restore_checkpoint_slot(1, cp);
        ep.prefill_slot_chunk(1, p.data() + 1100, 200, &restored);
        std::string why;
        const bool inv = ep.paged_check_invariants(&why);
        printf("[Test paged host checkpoint L=1100 -> other slot, continue 200] bitwise=%d invariants=%d %s\n",
               (int)bit_eq(direct, restored), (int)inv, pass_fail(bit_eq(direct, restored) && inv));
    }

    // Small pool: cached prefixes are evicted (LRU) when one long sequence and three short ones need the
    // blocks; results equal a contiguous engine and every block returns afterwards.
    {
        EngineOptions ceo;
        ceo.max_context = 2048;
        ceo.max_batch = 4;
        ceo.kv_type = KVCacheType::INT8;
        const std::vector<int32_t> lp = make_prompt(1600, 9);
        std::vector<std::vector<int32_t>> sp(3);
        for (int q = 0; q < 3; ++q) sp[q] = make_prompt(100 + 30 * q, 30 + q);
        auto run = [&](InklingEngine& e, std::vector<std::vector<float>>& lgs, std::vector<std::vector<int32_t>>& gen) {
            lgs.assign(4, {});
            for (int off = 0; off < 1600; off += 512) {
                e.prefill_slot_chunk(0, lp.data() + off, std::min(512, 1600 - off), off + 512 >= 1600 ? &lgs[0] : nullptr);
            }
            for (int q = 0; q < 3; ++q) e.prefill_slot_chunk(q + 1, sp[q].data(), static_cast<int>(sp[q].size()), &lgs[q + 1]);
            std::vector<int32_t> cur(4);
            for (int q = 0; q < 4; ++q) cur[q] = argmax(lgs[q]);
            gen.assign(4, {});
            for (int step = 0; step < 24; ++step) {
                std::vector<int32_t> out;
                e.decode_batch({0, 1, 2, 3}, cur, std::vector<SamplerParams>(4), out);
                for (int q = 0; q < 4; ++q) gen[q].push_back(out[q]);
                cur = out;
            }
        };
        std::vector<std::vector<float>> lc, lpg;
        std::vector<std::vector<int32_t>> gc, gp;
        {
            InklingEngine ec(mw, ceo);
            run(ec, lc, gc);
        }
        EngineOptions peo = ceo;
        peo.paged_kv = true;
        peo.kv_pool_mb = 300; // ~180 blocks per pool: the run needs ~135 full, plus 114 cached -> evictions
        InklingEngine ep(mw, peo);
        const PagedKVStats st0 = ep.paged_kv_stats();
        // Fill the pool's cached part with prefixes of unrelated prompts.
        int registered = 0;
        for (int k = 0; k < 6; ++k) {
            const std::vector<int32_t> fp = make_prompt(300, 50 + k);
            ep.reset_slot(1);
            ep.prefill_slot_chunk(1, fp.data(), 300);
            registered += ep.paged_register_prefix(1, fp, 300, {});
        }
        ep.reset_slot(1);
        const PagedKVStats st1 = ep.paged_kv_stats();
        run(ep, lpg, gp);
        const PagedKVStats st2 = ep.paged_kv_stats();
        bool bit = true;
        for (int q = 0; q < 4; ++q) bit &= bit_eq(lc[q], lpg[q]);
        const bool tok_eq = gc == gp;
        const bool evicted = st2.prefix_entries < st1.prefix_entries;
        for (int q = 0; q < 4; ++q) ep.reset_slot(q);
        ep.paged_clear_prefixes();
        const PagedKVStats st3 = ep.paged_kv_stats();
        std::string why;
        const bool inv = ep.paged_check_invariants(&why);
        const bool clean = inv && st3.full_used == 0 && st3.swa_used == 0 && st3.full_cached == 0 && st3.swa_cached == 0;
        printf("[Test paged pool eviction kv=int8 (pool %d full / %d swa blocks, %d cached prefixes, 1600 + 3 short "
               "sequences)] entries %d -> %d, logits bitwise=%d tokens=%d no_leak=%d %s\n",
               st0.full_total, st0.swa_total, registered, st1.prefix_entries, st2.prefix_entries, (int)bit,
               (int)tok_eq, (int)clean, pass_fail(registered == 6 && evicted && bit && tok_eq && clean));
    }
}

// (r) Wave 3B: draft-model (DSpark, DFlash2) speculative verify on paged K/V and on any slot of a multi-slot
//     engine. Greedy speculative output must equal non-speculative contiguous decode of the same sequence token
//     for token: verify writes (and copy-on-writes) blocks for every drafted row, rejected rows give their
//     blocks back (truncate_slot) and the slot's short conv rolls back. Prompts end past n_swa, so verify
//     blocks cross the SWA window recycling.
static void run_draft_paged_multislot(const RealModel& m, const char* label, const std::string& draft_path,
                                      const std::function<std::unique_ptr<DraftModel>(InklingEngine&)>& make) {
    const InklingWeights& mw = m.mw;
    const std::vector<int32_t>& toks = m.toks;
    if (std::ifstream(draft_path).good()) {
        auto argmax = [](const std::vector<float>& v) {
            return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
        };
        // natural text (drafts get accepted), different starting points per sequence
        auto text_prompt = [&](int n, int off) {
            std::vector<int32_t> p;
            for (int i = 0; static_cast<int>(p.size()) < n; ++i) p.push_back(toks[(off + i) % toks.size()]);
            return p;
        };
        auto reference = [&](KVCacheType kvt, const std::vector<int32_t>& prompt, int n_gen) {
            EngineOptions eo;
            eo.max_context = 2048;
            eo.kv_type = kvt;
            InklingEngine e(mw, eo);
            std::vector<float> lg;
            e.prefill(prompt, &lg);
            std::vector<int32_t> out{argmax(lg)};
            while (static_cast<int>(out.size()) < n_gen) out.push_back(e.decode_step(out.back(), SamplerParams{}, nullptr));
            return out;
        };
        const std::vector<int32_t> pa = text_prompt(1013, 0), pb = text_prompt(301, 57), pc = text_prompt(777, 211);
        // (r1) max_batch = 1, paged K/V, f16 and int8: Generator's speculative_generate path.
        for (KVCacheType kvt : {KVCacheType::F16, KVCacheType::INT8}) {
            const std::vector<int32_t> ref = reference(kvt, pa, 96);
            EngineOptions eo;
            eo.max_context = 2048;
            eo.kv_type = kvt;
            eo.paged_kv = true;
            eo.kv_pool_mb = 384;
            InklingEngine e(mw, eo);
            const std::unique_ptr<DraftModel> draft = make(e);
            DraftModel& dsp = *draft;
            e.set_chunk_callback([&](int pos0, int n) { dsp.inject(pos0, 0, n); });
            std::vector<float> lg;
            e.prefill(pa, &lg);
            e.set_chunk_callback(nullptr);
            std::vector<int32_t> got;
            const DSparkStats st = speculative_generate(e, dsp, argmax(lg), 96, SamplerParams{}, [&](int32_t t) {
                got.push_back(t);
                return true;
            });
            std::string why;
            const bool inv = e.paged_check_invariants(&why);
            const PagedKVStats used = e.paged_kv_stats();
            const bool blocks_ok = used.full_used == kv_blocks_for(e.current_pos()) &&
                                   used.swa_used <= e.paged_swa_ring_blocks();
            e.reset();
            const PagedKVStats st0 = e.paged_kv_stats();
            const bool clean = st0.full_used == 0 && st0.swa_used == 0 && e.paged_check_invariants();
            const bool ok = got == ref && st.steps > 0 && st.accepted > 0 && inv && blocks_ok && clean;
            printf("[Test %s + paged K/V kv=%s max_batch=1 (prompt %zu, 96 greedy tokens)] identical=%d steps=%lld "
                   "accepted=%lld decode_steps=%lld full_used=%d invariants=%d no_leak=%d %s\n", label,
                   kv_cache_type_name(kvt), pa.size(), (int)(got == ref), (long long)st.steps, (long long)st.accepted,
                   (long long)st.decode_steps, used.full_used, (int)inv, (int)clean, pass_fail(ok));
            if (!inv) printf("  invariants: %s\n", why.c_str());
        }
        // (r2) max_batch = 4, paged int8: the draft follows slot 2 (prefilled in chunks with injection, as
        //      BatchScheduler does), which decodes speculatively through SpecSession; every other round,
        //      slots 0 / 1 / 2 decode together in one decode_batch and slot 2's row of it keeps the draft in
        //      sync. Every slot must match its solo contiguous greedy decode.
        {
            const int n_gen = 64;
            const std::vector<int32_t> ref_a = reference(KVCacheType::INT8, pa, n_gen + 8);
            const std::vector<int32_t> ref_b = reference(KVCacheType::INT8, pb, 2 * n_gen);
            const std::vector<int32_t> ref_c = reference(KVCacheType::INT8, pc, 2 * n_gen);
            EngineOptions eo;
            eo.max_context = 2048;
            eo.max_batch = 4;
            eo.kv_type = KVCacheType::INT8;
            eo.paged_kv = true;
            eo.kv_pool_mb = 512;
            eo.enable_speculative = true;
            InklingEngine e(mw, eo);
            const std::unique_ptr<DraftModel> draft = make(e);
            DraftModel& dsp = *draft;
            std::vector<float> lg;
            e.prefill_slot(0, pb, &lg);
            std::vector<int32_t> got_b{argmax(lg)};
            e.prefill_slot(1, pc, &lg);
            std::vector<int32_t> got_c{argmax(lg)};
            for (int p = 0; p < static_cast<int>(pa.size());) {
                const int n = std::min(e.prefill_chunk(), static_cast<int>(pa.size()) - p);
                e.prefill_slot_chunk(2, pa.data() + p, n, p + n == static_cast<int>(pa.size()) ? &lg : nullptr);
                dsp.inject(p, 0, n);
                p += n;
            }
            std::vector<int32_t> got_a{argmax(lg)};
            SpecSession ss(e, dsp, 2, SamplerParams{}, SpecOptions{});
            bool inv = true, go = true;
            int32_t anchor = got_a.back();
            std::string why;
            for (int round = 0; go && static_cast<int>(got_a.size()) < n_gen; ++round) {
                if (round % 2 == 1) {
                    const int p2 = e.slot_pos(2);
                    std::vector<int32_t> out;
                    e.decode_batch({0, 2, 1}, {got_b.back(), anchor, got_c.back()}, std::vector<SamplerParams>(3), out);
                    dsp.inject(p2, 1, 1);
                    got_b.push_back(out[0]);
                    anchor = out[1];
                    got_a.push_back(anchor);
                    got_c.push_back(out[2]);
                } else {
                    if (!ss.step(anchor, n_gen - static_cast<int>(got_a.size()), [&](int32_t t, const TokenLogprob*) {
                            got_a.push_back(t);
                            return true;
                        }, go)) {
                        break;
                    }
                }
                inv &= e.paged_check_invariants(&why);
            }
            got_a.resize(std::min<size_t>(got_a.size(), n_gen));
            const bool a_ok = got_a == std::vector<int32_t>(ref_a.begin(), ref_a.begin() + n_gen);
            const bool bc_ok = std::equal(got_b.begin(), got_b.end(), ref_b.begin()) &&
                               std::equal(got_c.begin(), got_c.end(), ref_c.begin());
            const DSparkStats st = ss.stats();
            for (int s = 0; s < 4; ++s) e.reset_slot(s);
            e.paged_clear_prefixes();
            const PagedKVStats st0 = e.paged_kv_stats();
            const bool clean = st0.full_used == 0 && st0.swa_used == 0 && st0.full_cached == 0 && e.paged_check_invariants();
            const bool ok = a_ok && bc_ok && st.steps > 0 && st.accepted > 0 && inv && clean;
            printf("[Test %s on slot 2 of max_batch=4, paged int8 (%d greedy tokens, interleaved with "
                   "decode_batch of 3 slots)] slot2 identical=%d slots0/1 identical=%d (%zu / %zu tokens) steps=%lld "
                   "accepted=%lld invariants=%d no_leak=%d %s\n", label,
                   n_gen, (int)a_ok, (int)bc_ok, got_b.size(), got_c.size(), (long long)st.steps,
                   (long long)st.accepted, (int)inv, (int)clean, pass_fail(ok));
            if (!inv) printf("  invariants: %s\n", why.c_str());
        }
        // (r3) contiguous max_batch = 4 (speculative verify without paging) on slot 3: the same identity.
        {
            const int n_gen = 48;
            const std::vector<int32_t> ref_a = reference(KVCacheType::F16, pa, n_gen);
            EngineOptions eo;
            eo.max_context = 2048;
            eo.max_batch = 4;
            eo.enable_speculative = true;
            InklingEngine e(mw, eo);
            const std::unique_ptr<DraftModel> draft = make(e);
            DraftModel& dsp = *draft;
            std::vector<float> lg;
            e.prefill_slot(0, pb, nullptr);
            for (int p = 0; p < static_cast<int>(pa.size());) {
                const int n = std::min(e.prefill_chunk(), static_cast<int>(pa.size()) - p);
                e.prefill_slot_chunk(3, pa.data() + p, n, p + n == static_cast<int>(pa.size()) ? &lg : nullptr);
                dsp.inject(p, 0, n);
                p += n;
            }
            std::vector<int32_t> got{argmax(lg)};
            SpecSession ss(e, dsp, 3, SamplerParams{}, SpecOptions{});
            int32_t anchor = got.back();
            bool go = true;
            while (go && static_cast<int>(got.size()) < n_gen) {
                ss.step(anchor, n_gen - static_cast<int>(got.size()), [&](int32_t t, const TokenLogprob*) {
                    got.push_back(t);
                    return static_cast<int>(got.size()) < n_gen;
                }, go);
            }
            const bool ok = got == ref_a && ss.stats().accepted > 0 && e.slot_pos(0) == static_cast<int>(pb.size());
            printf("[Test %s on slot 3 of contiguous max_batch=4 (%d greedy tokens)] identical=%d steps=%lld "
                   "accepted=%lld %s\n", label, n_gen, (int)(got == ref_a), (long long)ss.stats().steps,
                   (long long)ss.stats().accepted, pass_fail(ok));
        }
    } else {
        print_skip((std::string("Test ") + label + " + paged K/V / multi-slot").c_str(), "draft", draft_path);
    }
}

static void test_dspark_paged_multislot(const RealModel& m) {
    run_draft_paged_multislot(m, "DSpark", m.draft_path, [&](InklingEngine& e) {
        return std::make_unique<DSparkDraft>(m.draft_path, e, dspark_without_speed_gate());
    });
}

// (r') the same on DFlash2 (D = 7 adaptive at 0.45, ring K/V): the slot 2 run injects batched decode rows (row0 = 1).
static void test_dflash2_paged_multislot(const RealModel& m) {
    run_draft_paged_multislot(m, "DFlash2", m.dflash2_path, [&](InklingEngine& e) {
        DSparkOptions o = dspark_without_speed_gate();
        o.max_draft = DFlash2Draft::kDefaultMaxDraft;
        return std::make_unique<DFlash2Draft>(m.dflash2_path, e, o);
    });
}

// The server's request paths on the real model: the single-sequence Generator, and the BatchScheduler with paged and
// contiguous K/V, each with and without a DSpark draft (prefix cache of 4 slots, as `serve` runs them).
struct ServerPath {
    const char* name;
    int max_batch;
    bool paged;
    int draft; // 0: none, 1: DSpark, 2: DFlash2
};
static const ServerPath kServerPaths[] = {
    {"generator", 1, false, 0},          {"generator+draft", 1, false, 1},          {"generator+dflash2", 1, false, 2},
    {"batch paged", 4, true, 0},         {"batch paged+draft", 4, true, 1},         {"batch paged+dflash2", 4, true, 2},
    {"batch contiguous", 4, false, 0},   {"batch contiguous+draft", 4, false, 1},   {"batch contiguous+dflash2", 4, false, 2},
};

static const std::string& server_path_draft(const RealModel& m, const ServerPath& sp) {
    return sp.draft == 2 ? m.dflash2_path : m.draft_path;
}

struct ServerOut {
    std::vector<int32_t> toks;
    std::vector<float> lps; // each token's logprob, then its top entries
    int cached = 0;
    bool operator==(const ServerOut& o) const { return toks == o.toks && lps == o.lps; }
};

// Runs fn(run) on the path's engine, where run(prompt, gp) submits one request and returns what it emitted.
static void with_server_path(const RealModel& m, const ServerPath& sp,
                             const std::function<void(const std::function<ServerOut(const std::vector<int32_t>&, const GenParams&)>&)>& fn) {
    EngineOptions eo;
    eo.max_context = 2048;
    eo.max_batch = sp.max_batch;
    eo.paged_kv = sp.paged;
    if (sp.paged) eo.kv_pool_mb = 1024;
    eo.enable_speculative = sp.draft != 0;
    InklingEngine e(m.mw, eo);
    std::unique_ptr<DraftModel> dsp;
    if (sp.draft) dsp = load_draft_model(server_path_draft(m, sp), e, DSparkOptions{});
    auto emit_into = [](ServerOut& o) {
        return [&o](int32_t t, const TokenLogprob* lp) {
            o.toks.push_back(t);
            if (lp) {
                o.lps.push_back(lp->logprob);
                for (const TopLogprobEntry& a : lp->top) o.lps.push_back(a.logprob);
            }
            return EmitAction::Continue;
        };
    };
    auto input = [](const std::vector<int32_t>& prompt) {
        PromptInput pi;
        pi.tokens = prompt;
        return pi;
    };
    if (sp.max_batch == 1) {
        Generator gen(e, m.mt, dsp.get(), 4);
        fn([&](const std::vector<int32_t>& prompt, const GenParams& gp) {
            ServerOut o;
            std::lock_guard<std::mutex> lk(gen.mutex());
            o.cached = gen.run(input(prompt), gp, emit_into(o)).cached_tokens;
            return o;
        });
    } else {
        BatchScheduler sched(e, m.mt, 4, nullptr, nullptr, nullptr, dsp.get());
        fn([&](const std::vector<int32_t>& prompt, const GenParams& gp) {
            ServerOut o;
            o.cached = sched.run(input(prompt), gp, emit_into(o)).cached_tokens;
            return o;
        });
    }
}

static GenParams seeded_params(float temperature, bool logprobs, int max_tokens) {
    GenParams gp;
    gp.temperature = temperature;
    gp.top_p = 0.9f;
    gp.seed = 1234;
    gp.seeded = true;
    gp.max_tokens = max_tokens;
    gp.logprobs = logprobs;
    gp.top_logprobs = logprobs ? 2 : 0;
    return gp;
}

// (u) A seeded request sent three times in a row gets the same tokens and logprobs every time: the resends restore
//     the whole prompt from the checkpoint the first send took (cached_tokens == prompt length) and sample the first
//     token from its stored logits, on every server path, greedy and temp 0.7.
static void test_server_seeded_resend(const RealModel& m) {
    for (const ServerPath& sp : kServerPaths) {
        if (sp.draft && !std::ifstream(server_path_draft(m, sp)).good()) {
            print_skip("Test seeded resend", "draft", server_path_draft(m, sp));
            continue;
        }
        with_server_path(m, sp, [&](const auto& run) {
            // a prompt per parameter set, so each first send starts cold
            int off = 5;
            for (const GenParams& gp : {seeded_params(0.7f, true, 24), seeded_params(0.0f, false, 24)}) {
                std::vector<int32_t> prompt;
                for (int i = 0; i < 150; ++i) prompt.push_back(m.toks[(off + i) % m.toks.size()]);
                off += 211;
                const ServerOut a = run(prompt, gp), b = run(prompt, gp), c = run(prompt, gp);
                const int L = static_cast<int>(prompt.size());
                const bool ok = a.toks.size() == 24 && a == b && b == c && a.cached == 0 && b.cached == L && c.cached == L;
                printf("[Test seeded resend %s temp=%.1f%s (prompt %d, 24 tokens x 3 sends)] 1=2:%d 2=3:%d cached=%d/%d/%d %s\n",
                       sp.name, gp.temperature, gp.logprobs ? " logprobs" : "", L, (int)(a == b), (int)(b == c), a.cached,
                       b.cached, c.cached, pass_fail(ok));
            }
        });
    }
}

// (v) BatchScheduler: seeded requests that arrive together while a seed-less request decodes (so that they would be
//     packed into one prefill forward, and the temp 0.7 ones would speculate once they decode alone) get exactly
//     what each gets sent alone to a fresh scheduler; sent together again (now restoring their checkpoints), the
//     same. A seed-less request rides along.
static void test_server_seeded_concurrent(const RealModel& m) {
    // m.toks has fewer tokens than off + n for some of these: wrap around, as text_prompt does in (r)
    auto text = [&](int off, int n) {
        std::vector<int32_t> p;
        for (int i = 0; i < n; ++i) p.push_back(m.toks[(off + i) % m.toks.size()]);
        return p;
    };
    struct Req { std::vector<int32_t> prompt; GenParams gp; };
    const std::vector<Req> seeded = {{text(5, 150), seeded_params(0.7f, true, 48)},
                                     {text(211, 300), seeded_params(0.0f, true, 48)},
                                     {text(57, 60), seeded_params(0.7f, false, 32)}};
    GenParams loose = seeded_params(0.7f, false, 40);
    loose.seeded = false;
    GenParams blocker_gp = seeded_params(0.0f, false, 300);
    blocker_gp.seeded = false;
    const std::vector<int32_t> blocker = text(400, 100), rider = text(700, 80);
    for (const ServerPath& sp : kServerPaths) {
        if (sp.max_batch == 1) continue;
        if (sp.draft && !std::ifstream(server_path_draft(m, sp)).good()) {
            print_skip("Test seeded concurrent", "draft", server_path_draft(m, sp));
            continue;
        }
        std::vector<ServerOut> solo;
        with_server_path(m, sp, [&](const auto& run) {
            for (const Req& r : seeded) solo.push_back(run(r.prompt, r.gp));
        });
        with_server_path(m, sp, [&](const auto& run) {
            std::thread bt([&] { (void)run(blocker, blocker_gp); });
            // past the blocker's prefill: the requests below arrive while it decodes
            std::this_thread::sleep_for(std::chrono::milliseconds(400));
            for (int round = 0; round < 2; ++round) {
                std::vector<ServerOut> got(seeded.size());
                std::atomic<bool> go{false};
                std::vector<std::thread> ts;
                for (size_t i = 0; i < seeded.size(); ++i) {
                    ts.emplace_back([&, i] {
                        while (!go.load()) {}
                        got[i] = run(seeded[i].prompt, seeded[i].gp);
                    });
                }
                ts.emplace_back([&] {
                    while (!go.load()) {}
                    (void)run(rider, loose);
                });
                go.store(true);
                for (std::thread& t : ts) t.join();
                int same = 0;
                for (size_t i = 0; i < seeded.size(); ++i) same += got[i] == solo[i] && !got[i].toks.empty();
                const bool ok = same == static_cast<int>(seeded.size());
                printf("[Test seeded concurrent %s round %d (3 seeded + 1 seed-less while a seed-less one decodes)] "
                       "equal to solo %d/%zu cached=%d/%d/%d %s\n", sp.name, round + 1, same, seeded.size(), got[0].cached,
                       got[1].cached, got[2].cached, pass_fail(ok));
            }
            bt.join();
        });
    }
}

// Host-side guards: shapes the kernels' fixed register arrays / launch shapes cannot take must throw before launch.
static void test_host_side_guards() {
    auto throws = [](auto&& f) {
        try { f(); } catch (const std::runtime_error&) { return true; }
        return false;
    };
    bool emb_ok = true;
    for (QuantType t : {QuantType::Q4_K, QuantType::SOA_NVFP4, QuantType::SOA_Q8_0}) {
        PackedWeight w; w.type = t; w.K = 256; w.M = 4;
        bool named = false;
        try {
            cuda::launch_embedding_lookup(w, nullptr, nullptr, 1, 0);
        } catch (const std::runtime_error& e) {
            named = std::string(e.what()).find(quant_type_name(t)) != std::string::npos;
        }
        emb_ok &= named;
    }
    {
        const int K = 64, V = 4;
        std::vector<uint16_t> tab(V * K);
        for (int i = 0; i < V * K; ++i) tab[i] = f32_to_f16(0.25f * static_cast<float>(i % 97) - 7.0f);
        const std::vector<int32_t> toks = {2, 0, 3};
        uint16_t* dtab = dev_upload(tab);
        int32_t* dtok = dev_upload(toks);
        float* dout = nullptr;
        CUDA_CHECK(cudaMalloc(&dout, toks.size() * K * sizeof(float)));
        PackedWeight w; w.type = QuantType::F16; w.K = K; w.M = V; w.data = dtab;
        cuda::launch_embedding_lookup(w, dtok, dout, static_cast<int64_t>(toks.size()), 0);
        const std::vector<float> got = dev_download(dout, toks.size() * K);
        for (size_t b = 0; b < toks.size(); ++b)
            for (int k = 0; k < K; ++k) {
                const half h = __ushort_as_half(tab[toks[b] * K + k]);
                emb_ok &= got[b * K + k] == __half2float(h);
            }
        cudaFree(dtab); cudaFree(dtok); cudaFree(dout);
    }
    printf("[Test embedding lookup type guard] unsupported_throw_named+f16_exact=%d %s\n", (int)emb_ok, pass_fail(emb_ok));

    // 4-byte offsets on dst and 2-byte offsets on src force the scalar path; outputs must match __half2float
    // bitwise and leave the element past n untouched.
    bool f16_ok = true;
    {
        const int64_t N = 4099;
        std::vector<uint16_t> hb(N + 1);
        std::mt19937 rh(5);
        for (auto& v : hb) {
            v = static_cast<uint16_t>(rh() & 0xFFFF);
            if ((v & 0x7C00) == 0x7C00 && (v & 0x03FF) != 0) v &= 0xFC00; // NaN payloads -> inf
        }
        hb[0] = 0x8000; hb[1] = 0x0001; hb[2] = 0x7C00; hb[3] = 0x03FF;
        uint16_t* dsrc = dev_upload(hb);
        float* ddst = nullptr;
        CUDA_CHECK(cudaMalloc(&ddst, (N + 2) * sizeof(float)));
        const float sentinel = -12345.0f;
        for (int src_off : {0, 1})
            for (int dst_off : {0, 1})
                for (int64_t n : {N - 1, N - 2, int64_t(1), int64_t(2), int64_t(7)}) {
                    const std::vector<float> fill(N + 2, sentinel);
                    CUDA_CHECK(cudaMemcpy(ddst, fill.data(), fill.size() * sizeof(float), cudaMemcpyHostToDevice));
                    cuda::launch_f16_to_f32(reinterpret_cast<const half*>(dsrc) + src_off, ddst + dst_off, n, 0);
                    CUDA_CHECK(cudaGetLastError());
                    const std::vector<float> got = dev_download(ddst, N + 2);
                    for (int64_t i = 0; i < n; ++i) {
                        const float ref = __half2float(__ushort_as_half(hb[src_off + i]));
                        f16_ok &= std::memcmp(&got[dst_off + i], &ref, sizeof(float)) == 0;
                    }
                    f16_ok &= got[dst_off + n] == sentinel;
                    if (dst_off == 1) f16_ok &= got[0] == sentinel;
                }
        cudaFree(dsrc); cudaFree(ddst);
    }
    printf("[Test f16_to_f32 aligned/misaligned/odd] bitwise=%d %s\n", (int)f16_ok, pass_fail(f16_ok));

    bool conv_ok = true;
    for (int n_conv : {0, 9, -1}) {
        conv_ok &= throws([&] { cuda::launch_conv_residual_add(nullptr, nullptr, nullptr, nullptr, nullptr, 64, 4, n_conv, 0); });
        conv_ok &= throws([&] { cuda::launch_conv_residual_add(nullptr, nullptr, nullptr, nullptr, nullptr, 64, 32, n_conv, 0); });
        conv_ok &= throws([&] {
            cuda::launch_conv_residual_add_slots(nullptr, nullptr, nullptr, nullptr, nullptr, 64, 2, n_conv, nullptr, 0, 0);
        });
    }
    auto qkv = [](int head_dim, int n_conv, int64_t n_tokens) {
        cuda::launch_qkv_post_proj(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, nullptr, nullptr,
                                   nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                   n_tokens, 64, false, 512, 2, 1, head_dim, 8, n_conv, 5.0f, 3.0f, 1e-6f, 128, 0.1f, 0);
    };
    auto qkv_slots = [](int head_dim, int n_conv) {
        cuda::launch_qkv_post_proj_slots(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, nullptr,
                                         nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                         nullptr, nullptr, 0, 0, 2, 64, false, 2, 1, head_dim, 8, n_conv, 5.0f, 3.0f,
                                         1e-6f, 128, 0.1f, 0);
    };
    for (const std::pair<int, int> shape : {std::pair{160, 4}, std::pair{64, 0}, std::pair{64, 9}, std::pair{0, 4}}) {
        const int hd = shape.first, nc = shape.second;
        conv_ok &= throws([&] { qkv(hd, nc, 1); });   // sequential kernel
        conv_ok &= throws([&] { qkv(hd, nc, 64); });  // token-parallel path
        conv_ok &= throws([&] { qkv_slots(hd, nc); });
    }
    printf("[Test conv / qkv_post_proj shape guards] throws=%d %s\n", (int)conv_ok, pass_fail(conv_ok));

    bool r_ok = true;
    PackedWeight pq;
    for (int R : {0, -32, 16, 48, 1056}) r_ok &= throws([&] { cuda::launch_quantize_rows_soa_q8_0(nullptr, 0, 1, R, pq, nullptr, 0); });
    CUDA_CHECK(cudaGetLastError());
    printf("[Test quantize_rows_soa_q8_0 R guard] throws=%d %s\n", (int)r_ok, pass_fail(r_ok));
}

// 8. Vision CUDA kernels + mmproj encode smoke test
static void test_vision_kernels() {
    std::mt19937 rv(2026);
    std::uniform_real_distribution<float> dv(-1.5f, 1.5f);
    auto rand_f32 = [&](size_t n) { std::vector<float> x(n); for (auto& v : x) v = dv(rv); return x; };

    // 8a. launch_vision_add_pos_and_cls (non-square grid 6x10 from 32x32, D=64)
    {
        const int G = 32, hp = 6, wp = 10, D = 64, n_seq = hp * wp + 1;
        const auto cls = rand_f32(D), pos = rand_f32(static_cast<size_t>(G) * G * D);
        const auto patch_in = rand_f32(static_cast<size_t>(hp) * wp * D);
        std::vector<float> hid(static_cast<size_t>(n_seq) * D, 0.0f);
        std::copy(patch_in.begin(), patch_in.end(), hid.begin() + D);

        std::vector<float> ref = hid;
        for (int d = 0; d < D; ++d) ref[d] = cls[d];
        for (int py = 0; py < hp; ++py) {
            for (int px = 0; px < wp; ++px) {
                const float sy = (py + 0.5f) * G / hp - 0.5f;
                const float sx = (px + 0.5f) * G / wp - 0.5f;
                const float fy = std::floor(sy), fx = std::floor(sx);
                const float wy0 = std::max(0.0f, 1.0f - (sy - fy)), wy1 = std::max(0.0f, sy - fy);
                const float wx0 = std::max(0.0f, 1.0f - (sx - fx)), wx1 = std::max(0.0f, sx - fx);
                const int iy0 = std::max(0, std::min(G - 1, static_cast<int>(fy)));
                const int iy1 = std::max(0, std::min(G - 1, static_cast<int>(fy) + 1));
                const int ix0 = std::max(0, std::min(G - 1, static_cast<int>(fx)));
                const int ix1 = std::max(0, std::min(G - 1, static_cast<int>(fx) + 1));
                const int row = 1 + py * wp + px;
                for (int d = 0; d < D; ++d) {
                    const float pe = wy0 * wx0 * pos[(iy0 * G + ix0) * D + d] +
                                     wy0 * wx1 * pos[(iy0 * G + ix1) * D + d] +
                                     wy1 * wx0 * pos[(iy1 * G + ix0) * D + d] +
                                     wy1 * wx1 * pos[(iy1 * G + ix1) * D + d];
                    ref[static_cast<size_t>(row) * D + d] += pe;
                }
            }
        }
        float *dh = dev_upload(hid), *dc = dev_upload(cls), *dp = dev_upload(pos);
        cuda::launch_vision_add_pos_and_cls(dh, dc, dp, G, hp, wp, D, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto got = dev_download(dh, ref.size());
        const float err = max_abs_diff(ref, got);
        printf("[Test vision add_pos_and_cls 6x10<-32x32] max_abs=%.2e %s\n", err, pass_fail(err < 1e-5f));
        cudaFree(dh); cudaFree(dc); cudaFree(dp);
    }

    // 8b. launch_vision_layernorm_f32 (in-place) & f16
    {
        const int N = 17, D = 1024;
        const float eps = 1e-5f;
        const auto x = rand_f32(N * D), w = rand_f32(D), b = rand_f32(D);
        std::vector<float> ref(N * D);
        for (int r = 0; r < N; ++r) {
            double s = 0.0, s2 = 0.0;
            for (int d = 0; d < D; ++d) { s += x[r * D + d]; s2 += double(x[r * D + d]) * x[r * D + d]; }
            const double mean = s / D;
            const double inv = 1.0 / std::sqrt(std::max(0.0, s2 / D - mean * mean) + eps);
            for (int d = 0; d < D; ++d) ref[r * D + d] = static_cast<float>((x[r * D + d] - mean) * inv * w[d] + b[d]);
        }
        float *dx = dev_upload(x), *dw = dev_upload(w), *db = dev_upload(b);
        half* dh = nullptr;
        CUDA_CHECK(cudaMalloc(&dh, N * D * sizeof(half)));
        cuda::launch_vision_layernorm_f16(dx, dw, db, dh, N, D, eps, 0);
        cuda::launch_vision_layernorm_f32(dx, dw, db, dx, N, D, eps, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto got32 = dev_download(dx, N * D);
        const auto h16 = dev_download(reinterpret_cast<uint16_t*>(dh), N * D);
        std::vector<float> got16(N * D);
        for (size_t i = 0; i < got16.size(); ++i) got16[i] = __half2float(__ushort_as_half(h16[i]));
        const float e32 = max_abs_diff(ref, got32), e16 = max_abs_diff(ref, got16);
        printf("[Test vision layernorm] f32_inplace=%.2e f16=%.2e %s\n", e32, e16, pass_fail(e32 < 1e-5f && e16 < 3e-3f));
        cudaFree(dx); cudaFree(dw); cudaFree(db); cudaFree(dh);
    }

    // 8c. launch_vision_qkv_bias_rope2d_split + launch_vision_flash_attn_f16 (MMA vs scalar vs CPU ref)
    {
        const int hp = 8, wp = 8, n_seq = hp * wp + 1, H = 16, hd = 64, D = H * hd;
        const float rope_theta = 10000.0f;
        const auto qkv = rand_f32(static_cast<size_t>(n_seq) * 3 * D);
        const auto bqkv = rand_f32(3 * D);
        std::vector<float> q_ref(n_seq * D), k_ref(n_seq * D), v_ref(n_seq * D);
        for (int t = 0; t < n_seq; ++t) {
            const float pos_w = (t == 0) ? 0.0f : static_cast<float>(((t - 1) % wp) + 1);
            const float pos_h = (t == 0) ? 0.0f : static_cast<float>(((t - 1) / wp) + 1);
            const int quarter = hd / 4, sp = hd / 2;
            for (int h = 0; h < H; ++h) {
                for (int p = 0; p < sp; ++p) {
                    const int fidx = (p < quarter) ? p : (p - quarter);
                    const float pos = (p < quarter) ? pos_w : pos_h;
                    const float theta = pos * std::pow(rope_theta, -static_cast<float>(2 * fidx) / sp);
                    const float c = std::cos(theta), s = std::sin(theta);
                    const int off = h * hd + 2 * p;
                    const size_t base = static_cast<size_t>(t) * 3 * D;
                    const float q0 = qkv[base + off] + bqkv[off];
                    const float q1 = qkv[base + off + 1] + bqkv[off + 1];
                    const float k0 = qkv[base + D + off] + bqkv[D + off];
                    const float k1 = qkv[base + D + off + 1] + bqkv[D + off + 1];
                    q_ref[t * D + off] = __half2float(__float2half(q0 * c - q1 * s));
                    q_ref[t * D + off + 1] = __half2float(__float2half(q1 * c + q0 * s));
                    k_ref[t * D + off] = __half2float(__float2half(k0 * c - k1 * s));
                    k_ref[t * D + off + 1] = __half2float(__float2half(k1 * c + k0 * s));
                    v_ref[t * D + off] = __half2float(__float2half(qkv[base + 2 * D + off] + bqkv[2 * D + off]));
                    v_ref[t * D + off + 1] = __half2float(__float2half(qkv[base + 2 * D + off + 1] + bqkv[2 * D + off + 1]));
                }
            }
        }
        float *dqkv = dev_upload(qkv), *dbqkv = dev_upload(bqkv);
        half *dq = nullptr, *dk = nullptr, *dv = nullptr, *do_h = nullptr, *do_sc = nullptr;
        CUDA_CHECK(cudaMalloc(&dq, n_seq * D * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dk, n_seq * D * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dv, n_seq * D * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&do_h, n_seq * D * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&do_sc, n_seq * D * sizeof(half)));
        cuda::launch_vision_qkv_bias_rope2d_split(dqkv, dbqkv, dq, dk, dv, n_seq, wp, H, hd, rope_theta, 0);
        cuda::launch_vision_flash_attn_f16(dq, dk, dv, do_h, n_seq, H, hd, 0, true);
        cuda::launch_vision_flash_attn_f16(dq, dk, dv, do_sc, n_seq, H, hd, 0, false);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto dl16 = [&](const half* ptr, size_t n) {
            auto u = dev_download(reinterpret_cast<const uint16_t*>(ptr), n);
            std::vector<float> f(n);
            for (size_t i = 0; i < n; ++i) f[i] = __half2float(__ushort_as_half(u[i]));
            return f;
        };
        const auto q_got = dl16(dq, n_seq * D);
        const auto k_got = dl16(dk, n_seq * D);
        const auto a_got = dl16(do_h, n_seq * D);
        const auto a_sc = dl16(do_sc, n_seq * D);

        std::vector<float> a_ref(n_seq * D, 0.0f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        for (int h = 0; h < H; ++h) {
            for (int qi = 0; qi < n_seq; ++qi) {
                std::vector<float> sc(n_seq);
                float mx = -1e30f;
                for (int kj = 0; kj < n_seq; ++kj) {
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d) dot += q_ref[qi * D + h * hd + d] * k_ref[kj * D + h * hd + d];
                    sc[kj] = static_cast<float>(dot * scale);
                    mx = std::max(mx, sc[kj]);
                }
                double sumw = 0.0;
                for (int kj = 0; kj < n_seq; ++kj) { sc[kj] = std::exp(sc[kj] - mx); sumw += sc[kj]; }
                for (int d = 0; d < hd; ++d) {
                    double acc = 0.0;
                    for (int kj = 0; kj < n_seq; ++kj) acc += sc[kj] * v_ref[kj * D + h * hd + d];
                    a_ref[qi * D + h * hd + d] = static_cast<float>(acc / sumw);
                }
            }
        }
        const float eq = max_abs_diff(q_ref, q_got), ek = max_abs_diff(k_ref, k_got);
        const float ea_mma = max_abs_diff(a_ref, a_got), ea_sc = max_abs_diff(a_ref, a_sc);
        printf("[Test vision 2D-RoPE + flash_attn N=%d] rope_err=%.2e mma_err=%.2e scalar_err=%.2e %s\n",
               n_seq, std::max(eq, ek), ea_mma, ea_sc,
               pass_fail(eq < 2e-3f && ek < 2e-3f && ea_mma < 2e-3f && ea_sc < 2e-3f));
        cudaFree(dqkv); cudaFree(dbqkv); cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(do_h); cudaFree(do_sc);

        // Edge/tail sequence lengths for Tensor Core MMA (N=1, 5, 17, 257) + speed benchmark at N=2305
        bool edge_ok = true;
        float worst_edge = 0.0f;
        for (int N_test : {1, 5, 17, 257}) {
            const auto hq = rand_f32(N_test * D), hk = rand_f32(N_test * D), hv = rand_f32(N_test * D);
            std::vector<uint16_t> uq(N_test * D), uk(N_test * D), uv(N_test * D);
            for (size_t i = 0; i < uq.size(); ++i) {
                uq[i] = f32_to_f16(hq[i]); uk[i] = f32_to_f16(hk[i]); uv[i] = f32_to_f16(hv[i]);
            }
            uint16_t *dq2 = dev_upload(uq), *dk2 = dev_upload(uk), *dv2 = dev_upload(uv);
            half *dm = nullptr, *ds = nullptr;
            CUDA_CHECK(cudaMalloc(&dm, N_test * D * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&ds, N_test * D * sizeof(half)));
            cuda::launch_vision_flash_attn_f16(reinterpret_cast<const half*>(dq2), reinterpret_cast<const half*>(dk2),
                                               reinterpret_cast<const half*>(dv2), dm, N_test, H, hd, 0, true);
            cuda::launch_vision_flash_attn_f16(reinterpret_cast<const half*>(dq2), reinterpret_cast<const half*>(dk2),
                                               reinterpret_cast<const half*>(dv2), ds, N_test, H, hd, 0, false);
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto gm = dl16(dm, N_test * D), gs = dl16(ds, N_test * D);
            const float diff = max_abs_diff(gm, gs);
            worst_edge = std::max(worst_edge, diff);
            edge_ok &= (diff < 2e-3f);
            cudaFree(dq2); cudaFree(dk2); cudaFree(dv2); cudaFree(dm); cudaFree(ds);
        }
        // Speedup check at N = 2305 (1280x720 patches + CLS)
        const int N_spd = 2305;
        half *sq = nullptr, *sk = nullptr, *sv = nullptr, *so = nullptr;
        CUDA_CHECK(cudaMalloc(&sq, N_spd * D * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&sk, N_spd * D * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&sv, N_spd * D * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&so, N_spd * D * sizeof(half)));
        CUDA_CHECK(cudaMemset(sq, 0x3C, N_spd * D * sizeof(half)));
        CUDA_CHECK(cudaMemset(sk, 0x3C, N_spd * D * sizeof(half)));
        CUDA_CHECK(cudaMemset(sv, 0x3C, N_spd * D * sizeof(half)));
        cuda::launch_vision_flash_attn_f16(sq, sk, sv, so, N_spd, H, hd, 0, true);
        cuda::launch_vision_flash_attn_f16(sq, sk, sv, so, N_spd, H, hd, 0, false);
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        const int reps = 23;
        cudaEventRecord(ev0);
        for (int r = 0; r < reps; ++r) cuda::launch_vision_flash_attn_f16(sq, sk, sv, so, N_spd, H, hd, 0, true);
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms_mma = 0.0f; cudaEventElapsedTime(&ms_mma, ev0, ev1);
        cudaEventRecord(ev0);
        for (int r = 0; r < reps; ++r) cuda::launch_vision_flash_attn_f16(sq, sk, sv, so, N_spd, H, hd, 0, false);
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms_sc = 0.0f; cudaEventElapsedTime(&ms_sc, ev0, ev1);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaFree(sq); cudaFree(sk); cudaFree(sv); cudaFree(so);
        printf("[Test vision flash_attn MMA edge N=1..257 & 23xN=2305 speed] mma_vs_scalar=%.2e | mma=%.1fms scalar=%.1fms (%.1fx) %s\n",
               worst_edge, ms_mma, ms_sc, ms_sc / std::max(ms_mma, 1e-4f), pass_fail(edge_ok && ms_mma < ms_sc));
    }

    // 8d. launch_vision_bias_gelu_f16 & launch_vision_spatial_merge_f16
    {
        const int rows = 2, cols = 3, merge = 2, D = 16;
        const int hp = rows * merge, wp = cols * merge, n_seq = hp * wp + 1, n_tok = rows * cols;
        const auto hid = rand_f32(n_seq * D), bias = rand_f32(D);
        float* dhid = dev_upload(hid);
        float* dbias = dev_upload(bias);
        half *dmrg = nullptr, *dgelu = nullptr;
        CUDA_CHECK(cudaMalloc(&dmrg, n_tok * merge * merge * D * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dgelu, n_seq * D * sizeof(half)));
        cuda::launch_vision_spatial_merge_f16(dhid, dmrg, rows, cols, merge, D, 0);
        cuda::launch_vision_bias_gelu_f16(dhid, dbias, dgelu, n_seq, D, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto m_raw = dev_download(reinterpret_cast<uint16_t*>(dmrg), n_tok * merge * merge * D);
        auto g_raw = dev_download(reinterpret_cast<uint16_t*>(dgelu), n_seq * D);
        bool ok = true;
        for (int by = 0; by < rows; ++by) {
            for (int bx = 0; bx < cols; ++bx) {
                const int tok = by * cols + bx;
                for (int ir = 0; ir < merge; ++ir) {
                    for (int ic = 0; ic < merge; ++ic) {
                        const int src_row = 1 + (by * merge + ir) * wp + (bx * merge + ic);
                        for (int d = 0; d < D; ++d) {
                            const float want = __half2float(__float2half(hid[src_row * D + d]));
                            const float got = __half2float(__ushort_as_half(m_raw[(tok * merge * merge + ir * merge + ic) * D + d]));
                            ok &= (want == got);
                        }
                    }
                }
            }
        }
        for (int r = 0; r < n_seq; ++r) {
            for (int d = 0; d < D; ++d) {
                const float v = hid[r * D + d] + bias[d];
                const float want = 0.5f * v * (1.0f + std::erff(v * 0.70710678118654752440f));
                const float got = __half2float(__ushort_as_half(g_raw[r * D + d]));
                ok &= (std::fabs(want - got) < 2e-3f);
            }
        }
        printf("[Test vision spatial_merge + bias_gelu_f16] ok=%d %s\n", (int)ok, pass_fail(ok));
        cudaFree(dhid); cudaFree(dbias); cudaFree(dmrg); cudaFree(dgelu);
    }

    // 8e. Real mmproj-F16.gguf smoke encode & FP16-accum vs FP32-accum parity
    {
        const std::string mmproj_path = inkling_test::test_mmproj_path();
        if (!inkling_test::test_file_exists(mmproj_path)) {
            print_skip("Test mmproj smoke encode", "mmproj", mmproj_path);
        } else {
            InklingVision vis(mmproj_path, 2304);
            const bool default_fp32 = !vis.fp16_accum();
            DecodedImage di;
            di.width = 640;
            di.height = 640;
            di.rgb.assign(static_cast<size_t>(di.width) * di.height * 3, 255);
            for (int y = 80; y < 560; ++y) {
                for (int x = 120; x < 520; ++x) {
                    const size_t idx = (static_cast<size_t>(y) * di.width + x) * 3;
                    di.rgb[idx] = 220; di.rgb[idx + 1] = 20; di.rgb[idx + 2] = 20;
                }
            }
            const EncodedImage ref32 = vis.encode(di);
            vis.set_fp16_accum(true);
            const EncodedImage enc16 = vis.encode(di);
            bool finite = enc16.rows == 16 && enc16.cols == 16 && enc16.n_tokens == 256 && enc16.hidden_dim == 2304 &&
                          enc16.embeds.size() == 256ULL * 2304 && enc16.embeds.size() == ref32.embeds.size();
            double sq32 = 0.0, sq16 = 0.0, dot = 0.0;
            float mabs = 0.0f;
            for (size_t i = 0; i < enc16.embeds.size(); ++i) {
                const float a = ref32.embeds[i], b = enc16.embeds[i];
                finite &= std::isfinite(a) && std::isfinite(b);
                dot += double(a) * b;
                sq32 += double(a) * a;
                sq16 += double(b) * b;
                mabs = std::max(mabs, std::fabs(a - b));
            }
            const double cosv = dot / (std::sqrt(sq32 * sq16) + 1e-12);
            printf("[Test mmproj 640x640 -> 256x2304 fp16_accum vs fp32_accum] default_fp32=%d finite=%d cos=%.6f max_abs=%.4f %s\n",
                   (int)default_fp32, (int)finite, cosv, mabs, pass_fail(default_fp32 && finite && sq16 > 1.0 && cosv > 0.999));
        }
    }
}

// 9. Quantized mmproj: synthetic Q8_0 / mixed Q4_K files vs FP16 twins, rejection of unsupported layouts
static void test_quantized_mmproj() {
    // Vision Q8_0 block-per-thread dequant must be bit-identical to the generic prefill kernel.
    {
        const int64_t M = 96, K = 512;
        std::mt19937 rq(9);
        std::normal_distribution<float> nq(0.0f, 0.3f);
        std::vector<float> x(static_cast<size_t>(M * K));
        for (auto& v : x) v = nq(rq);
        const std::vector<uint8_t> q = quant_q8_0(x.data(), M * K);
        uint8_t* dq = dev_upload(q);
        half *d_fast = nullptr, *d_gen = nullptr;
        CUDA_CHECK(cudaMalloc(&d_fast, M * K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_gen, M * K * sizeof(half)));
        PackedWeight pw;
        pw.type = QuantType::Q8_0;
        pw.M = M;
        pw.K = K;
        pw.data = dq;
        pw.slice_bytes = q.size();
        cuda::launch_vision_dequant_q8_0_f16(dq, d_fast, M * K / 32, 0);
        cuda::launch_dequantize_to_f16(pw, 0, d_gen, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto a16 = dev_download(reinterpret_cast<uint16_t*>(d_fast), M * K);
        const auto b16 = dev_download(reinterpret_cast<uint16_t*>(d_gen), M * K);
        const auto ref = dequant_host_f16(QuantType::Q8_0, q, M * K);
        bool same = a16 == b16;
        for (size_t i = 0; i < ref.size(); ++i) same &= f16f(a16[i]) == ref[i];
        printf("[Test vision Q8_0 dequant fast vs generic vs host] bit_identical=%d %s\n", (int)same, pass_fail(same));
        cudaFree(dq); cudaFree(d_fast); cudaFree(d_gen);
    }

    const std::string dir = "/tmp/inkling_test_mmproj_" + std::to_string(::getpid());
    const std::string f16_path = dir + "_f16.gguf", q8_path = dir + "_q8_0.gguf", q8_twin = dir + "_q8_0_twin.gguf";
    const std::string q4_path = dir + "_q4k.gguf", q4_twin = dir + "_q4k_twin.gguf", bad_path = dir + "_bad.gguf";
    struct Cleanup {
        std::vector<std::string> paths;
        ~Cleanup() { for (const auto& p : paths) std::remove(p.c_str()); }
    } cleanup{{f16_path, q8_path, q8_twin, q4_path, q4_twin, bad_path}};
    auto is_mat = [](const std::string& n) {
        return n.find("attn_") != std::string::npos ? n.find(".weight") != std::string::npos
             : n.find("ffn_") != std::string::npos ? n.find(".weight") != std::string::npos
             : n == "v.patch_embd.weight" || n == "mm.1.weight" || n == "mm.2.weight";
    };
    // Q8_0: every matrix (patch_embd too, 192 = 6 blocks) plus position_embd (host Q8_0 decode).
    auto q8_type = [&](const std::string& n) {
        return is_mat(n) || n == "v.position_embd.weight" ? QuantType::Q8_0 : QuantType::F32;
    };
    // Mixed: Q4_K matrices, Q8_0 attn_k (Q/K/V stored as separate parts), Q4_0 mm.2, F16 patch_embd
    // (192 is not a multiple of 256), Q4_K position_embd (GPU decode) and a Q8_0 bias.
    auto q4_type = [&](const std::string& n) {
        if (n == "v.patch_embd.weight") return QuantType::F16;
        if (n.find("attn_k.weight") != std::string::npos) return QuantType::Q8_0;
        if (n == "mm.2.weight") return QuantType::Q4_0;
        if (n == "v.blk.0.ffn_up.bias") return QuantType::Q8_0;
        if (is_mat(n) || n == "v.position_embd.weight") return QuantType::Q4_K;
        return QuantType::F32;
    };
    auto f16_type = [&](const std::string& n) { return is_mat(n) ? QuantType::F16 : QuantType::F32; };
    write_synth_mmproj(f16_path, f16_type, false);
    write_synth_mmproj(q8_path, q8_type, false);
    write_synth_mmproj(q8_twin, q8_type, true);
    write_synth_mmproj(q4_path, q4_type, false);
    write_synth_mmproj(q4_twin, q4_type, true);

    const DecodedImage img = synth_test_image(96, 64);
    auto run = [&](const std::string& path, size_t* vram, std::string* summary) {
        InklingVision v(path, 256);
        if (vram) *vram = v.vram_bytes();
        if (summary) *summary = v.config().summary();
        return v.encode(img).embeds;
    };
    size_t vr_f16 = 0, vr_q8 = 0, vr_q4 = 0, vr_q8t = 0;
    std::string s_f16, s_q8, s_q4;
    const auto e_f16 = run(f16_path, &vr_f16, &s_f16);
    const auto e_q8 = run(q8_path, &vr_q8, &s_q8);
    const auto e_q8t = run(q8_twin, &vr_q8t, nullptr);
    const auto e_q4 = run(q4_path, &vr_q4, &s_q4);
    const auto e_q4t = run(q4_twin, nullptr, nullptr);
    float ma_q8t = 0, ma_q4t = 0, ma_q8 = 0, ma_q4 = 0;
    const double c_q8t = cosine(e_q8, e_q8t, &ma_q8t), c_q4t = cosine(e_q4, e_q4t, &ma_q4t);
    const double c_q8 = cosine(e_q8, e_f16, &ma_q8), c_q4 = cosine(e_q4, e_f16, &ma_q4);
    const bool sizes_ok = e_f16.size() == 24ULL * 256 && e_q8.size() == e_f16.size();
    printf("[Test quant mmproj synth Q8_0 vs dequant twin] cos=%.7f max_abs=%.2e | vs F16 cos=%.6f | VRAM f16=%zu q8_0=%zu (%s) %s\n",
           c_q8t, ma_q8t, c_q8, vr_f16, vr_q8, s_q8.c_str(),
           pass_fail(sizes_ok && c_q8t > 0.99999 && c_q8 > 0.999 && vr_q8 < vr_f16 * 6 / 10 &&
                     vr_q8t == vr_f16 && s_f16.find("weights=F16") != std::string::npos &&
                     s_q8.find("weights=Q8_0") != std::string::npos));
    printf("[Test quant mmproj synth mixed Q4_K/Q8_0/Q4_0/F16 vs dequant twin] cos=%.7f max_abs=%.2e | vs F16 cos=%.5f | VRAM q4=%zu (%s) %s\n",
           c_q4t, ma_q4t, c_q4, vr_q4, s_q4.c_str(),
           pass_fail(e_q4.size() == e_f16.size() && c_q4t > 0.99999 && c_q4 > 0.95 && vr_q4 < vr_q8 &&
                     s_q4.find("weights=Q4_K/") != std::string::npos));

    auto load_error = [&](const std::string& path) -> std::string {
        try {
            InklingVision v(path, 256);
        } catch (const std::exception& ex) {
            return ex.what();
        }
        return "";
    };
    write_synth_mmproj(bad_path, [&](const std::string& n) { return n == "mm.1.weight" ? QuantType::Q5_0 : f16_type(n); }, false);
    const std::string err_q5 = load_error(bad_path);
    write_synth_mmproj(bad_path, [&](const std::string& n) { return n == "v.patch_embd.weight" ? QuantType::Q8_0 : f16_type(n); },
                       false, {8, 8, 3, 256});
    const std::string err_blk = load_error(bad_path);
    printf("[Test quant mmproj rejects Q5_0 / ne0=8 Q8_0 patch_embd] q5='%s' blk='%s' %s\n", err_q5.c_str(), err_blk.c_str(),
           pass_fail(err_q5.find("Q5_0") != std::string::npos && err_q5.find("supported") != std::string::npos &&
                     err_blk.find("block size") != std::string::npos));
}

// 9b. Real mmproj-F16.gguf vs a Q8_0 requantized copy: VRAM, embedding parity, warm encode latency
static void test_real_mmproj_q8_0() {
    const std::string f16_path = inkling_test::test_mmproj_path();
    if (!inkling_test::test_file_exists(f16_path)) {
        print_skip("Test real mmproj Q8_0 vs F16", "mmproj", f16_path);
    } else {
        const std::string q8_path = "/tmp/inkling_test_mmproj_real_q8_0_" + std::to_string(::getpid()) + ".gguf";
        struct Cleanup {
            std::string path;
            ~Cleanup() { std::remove(path.c_str()); }
        } cleanup{q8_path};
        requantize_mmproj_q8_0(f16_path, q8_path);
        InklingVision vf(f16_path, 2304);
        InklingVision vq(q8_path, 2304);
        const DecodedImage i640 = synth_test_image(640, 640), i1600 = synth_test_image(1600, 1200);
        auto warm_ms = [](InklingVision& v, const DecodedImage& im) {
            v.encode(im);
            std::vector<double> t;
            for (int r = 0; r < 5; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                v.encode(im);
                t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(t.begin(), t.end());
            return t[2];
        };
        const auto ef = vf.encode(i640).embeds, eq = vq.encode(i640).embeds;
        float mabs = 0.0f;
        const double c = cosine(ef, eq, &mabs);
        bool finite = ef.size() == 256ULL * 2304 && eq.size() == ef.size();
        for (float x : eq) finite &= std::isfinite(x);
        const double f640 = warm_ms(vf, i640), q640 = warm_ms(vq, i640);
        const double f1600 = warm_ms(vf, i1600), q1600 = warm_ms(vq, i1600);
        printf("[Test real mmproj Q8_0 vs F16] VRAM %.1f -> %.1f MiB (%s) | 640x640 cos=%.6f max_abs=%.4f | "
               "warm encode 640x640 f16=%.1fms q8_0=%.1fms, 1600x1200 f16=%.1fms q8_0=%.1fms %s\n",
               vf.vram_bytes() / 1048576.0, vq.vram_bytes() / 1048576.0, vq.config().summary().c_str(), c, mabs,
               f640, q640, f1600, q1600,
               pass_fail(finite && c > 0.999 && vq.vram_bytes() < vf.vram_bytes() * 6 / 10 && q640 < 2.0 * f640 + 5.0 &&
                         q1600 < 2.0 * f1600 + 5.0));
    }
}

// The real model, loaded by the first selected test that needs it and kept for the rest of the run (one load per
// run), and the engine the checkpoint / DSpark tests share, created by the first of those.
class RealModelFixture {
public:
    const RealModel& model() {
        if (!model_) model_.emplace(inkling_test::test_model_path(), inkling_test::test_draft_path());
        return *model_;
    }
    InklingEngine& engine() {
        if (!eng_) {
            EngineOptions eo;
            eo.max_context = 4096;
            eng_.emplace(model().mw, eo);
        }
        return *eng_;
    }
    // The tests after the real-model ones get the GPU memory without the weights and the engine in it.
    void release() {
        eng_.reset();
        model_.reset();
    }

private:
    std::optional<RealModel> model_;
    std::optional<InklingEngine> eng_;
};

// Each test that draws from rng / dist gets its own stream with the same seed, so a test run alone sees the inputs
// it sees in a full run.
struct Seeded {
    std::mt19937 rng{42};
    std::uniform_real_distribution<float> dist{-1.0f, 1.0f};
};

struct TestCase {
    const char* name;
    void (*run)(RealModelFixture&);
    bool real_model; // SKIP without the model file instead of running
};

static const TestCase kTests[] = {
    {"soa_q8_0_gemv", [](RealModelFixture&) { Seeded s; test_soa_q8_0_gemv(s.rng, s.dist); }, false},
    {"k_tiled_soa_q8_0_gemv", [](RealModelFixture&) { test_k_tiled_soa_q8_0_gemv(); }, false},
    {"wo_conv_residual_verify16", [](RealModelFixture&) { test_wo_conv_residual_verify16(); }, false},
    {"gemv_rows_vs_tile", [](RealModelFixture&) { test_gemv_rows_vs_tile(); }, false},
    {"linear_multi3", [](RealModelFixture&) { test_linear_multi3(); }, false},
    {"soa_nvfp4_gemv", [](RealModelFixture&) { Seeded s; test_soa_nvfp4_gemv(s.rng, s.dist); }, false},
    {"flash_attention_vs_cpu", [](RealModelFixture&) { Seeded s; test_flash_attention_vs_cpu(s.rng, s.dist); }, false},
    {"kv_row_readers", [](RealModelFixture&) { test_kv_row_readers(); }, false},
    {"gqa_shared_fused_attention",
     [](RealModelFixture&) { Seeded s; test_gqa_shared_fused_attention(s.rng, s.dist); }, false},
    {"tiled_prefill_attention", [](RealModelFixture&) { test_tiled_prefill_attention(); }, false},
    {"fused_moe", [](RealModelFixture&) { Seeded s; test_fused_moe(s.rng, s.dist); }, false},
    {"moe_verify_groups", [](RealModelFixture&) { test_moe_verify_groups(); }, false},
    {"prefill_conv_kernels", [](RealModelFixture&) { Seeded s; test_prefill_conv_kernels(s.rng, s.dist); }, false},
    {"loop_controller_kernels",
     [](RealModelFixture&) { Seeded s; test_loop_controller_kernels(s.rng, s.dist); }, false},
    {"fill_iota", [](RealModelFixture&) { test_fill_iota(); }, false},
    {"dspark_head_post", [](RealModelFixture&) { Seeded s; test_dspark_head_post(s.rng, s.dist); }, false},
    {"dspark_draft_attn_dev", [](RealModelFixture&) { Seeded s; test_dspark_draft_attn_dev(s.rng, s.dist); }, false},
    {"dspark_fused_norm_and_swiglu",
     [](RealModelFixture&) { Seeded s; test_dspark_fused_norm_and_swiglu(s.rng, s.dist); }, false},
    {"dspark_rescore_finalize",
     [](RealModelFixture&) { Seeded s; test_dspark_rescore_finalize(s.rng, s.dist); }, false},
    {"dflash2_ring_swa", [](RealModelFixture&) { Seeded s; test_dflash2_ring_swa(s.rng, s.dist); }, false},
    {"dflash2_dyn_conv", [](RealModelFixture&) { Seeded s; test_dflash2_dyn_conv(s.rng, s.dist); }, false},
    {"dflash2_topk16_selector",
     [](RealModelFixture&) { Seeded s; test_dflash2_topk16_selector(s.rng, s.dist); }, false},
    {"build_target_dist", [](RealModelFixture&) { test_build_target_dist(); }, false},
    {"vectorized_dequant", [](RealModelFixture&) { test_vectorized_dequant(); }, false},
    {"gpu_stochastic_sampler", [](RealModelFixture&) { test_gpu_stochastic_sampler(); }, false},
    {"gpu_speculative_verify", [](RealModelFixture&) { test_gpu_speculative_verify(); }, false},
    {"speculative_rejection_sampling", [](RealModelFixture&) { test_speculative_rejection_sampling(); }, false},
    {"masked_speculative_rejection", [](RealModelFixture&) { test_masked_speculative_rejection(); }, false},
    {"penalty_kernels", [](RealModelFixture&) { test_penalty_kernels(); }, false},
    {"multi_sequence_kernels", [](RealModelFixture&) { test_multi_sequence_kernels(); }, false},
    {"quantized_kv_caches", [](RealModelFixture&) { test_quantized_kv_caches(); }, false},
    {"gguf_config_tokenizer", [](RealModelFixture&) { test_gguf_config_tokenizer(); }, false},
    {"multi_chunk_prefill", [](RealModelFixture& f) { test_multi_chunk_prefill(f.model()); }, true},
    {"continuous_batching_vs_solo", [](RealModelFixture& f) { test_continuous_batching_vs_solo(f.model()); }, true},
    {"real_model_penalties", [](RealModelFixture& f) { test_real_model_penalties(f.model()); }, true},
    {"quantized_kv_real_model", [](RealModelFixture& f) { test_quantized_kv_real_model(f.model()); }, true},
    {"prefix_checkpoint_at_chunk_boundary",
     [](RealModelFixture& f) { test_prefix_checkpoint_at_chunk_boundary(f.model(), f.engine()); }, true},
    {"prefix_checkpoint_at_arbitrary_position",
     [](RealModelFixture& f) { test_prefix_checkpoint_at_arbitrary_position(f.model(), f.engine()); }, true},
    {"dspark_context_checkpoint",
     [](RealModelFixture& f) { test_dspark_context_checkpoint(f.model(), f.engine()); }, true},
    {"dflash2_context_checkpoint",
     [](RealModelFixture& f) { test_dflash2_context_checkpoint(f.model(), f.engine()); }, true},
    {"load_draft_model", [](RealModelFixture& f) { test_load_draft_model(f.model(), f.engine()); }, true},
    {"verify_tokens_logits", [](RealModelFixture& f) { test_verify_tokens_logits(f.model(), f.engine()); }, true},
    {"verify_speculative_slot", [](RealModelFixture& f) { test_verify_speculative_slot(f.model(), f.engine()); }, true},
    {"dspark_graph_on_off", [](RealModelFixture& f) { test_dspark_graph_on_off(f.model(), f.engine()); }, true},
    {"dspark_host_rows", [](RealModelFixture& f) { test_dspark_host_rows(f.model(), f.engine()); }, true},
    {"multimodal_prefill", [](RealModelFixture& f) { test_multimodal_prefill(f.model()); }, true},
    {"packed_prefill", [](RealModelFixture& f) { test_packed_prefill(f.model()); }, true},
    {"paged_kv", [](RealModelFixture& f) { test_paged_kv(f.model()); }, true},
    {"dspark_paged_multislot", [](RealModelFixture& f) { test_dspark_paged_multislot(f.model()); }, true},
    {"dflash2_paged_multislot", [](RealModelFixture& f) { test_dflash2_paged_multislot(f.model()); }, true},
    {"final_hidden_tap", [](RealModelFixture& f) { test_final_hidden_tap(f.model(), f.engine()); }, true},
    {"dspark_final_hidden_checkpoint",
     [](RealModelFixture& f) { test_dspark_final_hidden_checkpoint(f.model(), f.engine()); }, true},
    {"server_seeded_resend", [](RealModelFixture& f) { test_server_seeded_resend(f.model()); }, true},
    {"server_seeded_concurrent", [](RealModelFixture& f) { test_server_seeded_concurrent(f.model()); }, true},
    {"host_side_guards", [](RealModelFixture&) { test_host_side_guards(); }, false},
    {"vision_kernels", [](RealModelFixture&) { test_vision_kernels(); }, false},
    {"quantized_mmproj", [](RealModelFixture&) { test_quantized_mmproj(); }, false},
    {"real_mmproj_q8_0", [](RealModelFixture&) { test_real_mmproj_q8_0(); }, false},
};

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<std::string> filters;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--list") {
            for (const TestCase& t : kTests) printf("%s\n", t.name);
            return 0;
        }
        if (a.rfind("--", 0) == 0) {
            fprintf(stderr, "usage: %s [--list] [name substring ...]   (no substring: every test)\n", argv[0]);
            return 2;
        }
        filters.push_back(a);
    }
    auto selected = [&](const TestCase& t) {
        if (filters.empty()) return true;
        for (const std::string& f : filters) {
            if (std::string(t.name).find(f) != std::string::npos) return true;
        }
        return false;
    };

    cuda::init_device_constants();
    const bool have_model = inkling_test::test_file_exists(inkling_test::test_model_path());
    RealModelFixture fixture;
    int run = 0, skipped = 0;
    std::vector<const char*> failed;
    for (const TestCase& t : kTests) {
        if (!selected(t)) continue;
        if (!t.real_model) fixture.release();
        ++run;
        if (t.real_model && !have_model) {
            print_skip(t.name, "model", inkling_test::test_model_path());
            ++skipped;
            continue;
        }
        const int fail0 = g_new_fail, skip0 = g_skip;
        t.run(fixture);
        if (g_new_fail > fail0) {
            failed.push_back(t.name);
        } else if (g_skip > skip0) {
            ++skipped;
        }
    }
    fixture.release();

    if (run == 0) {
        printf("[test_kernels] no test name contains any of the given substrings (see --list)\n");
        return 2;
    }
    if (!failed.empty()) {
        printf("[test_kernels] failed:");
        for (const char* n : failed) printf(" %s", n);
        printf("\n");
    }
    // A test counts as skipped when it skipped any part (no model, draft or mmproj file).
    printf("[test_kernels] %s (%d tests run: %d passed, %d failed, %d skipped)\n", failed.empty() ? "ALL PASS" : "FAILURES",
           run, run - static_cast<int>(failed.size()) - skipped, static_cast<int>(failed.size()), skipped);
    return failed.empty() ? 0 : 1;
}
