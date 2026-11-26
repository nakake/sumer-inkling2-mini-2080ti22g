#include "inkling/draft_weights.hpp"
#include "kernels.cuh"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace inkling {

namespace {

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16_bits(float f) {
    const half h = __float2half(f);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

int64_t n_elements(const GGUFTensorInfo* t) {
    int64_t n = 1;
    for (uint32_t i = 0; i < t->n_dims; ++i) n *= t->dims[i];
    return n;
}

} // namespace

std::vector<float> draft_tensor_to_f32(const GGUFTensorInfo* t, const std::string& who) {
    const int64_t n = n_elements(t);
    std::vector<float> out(static_cast<size_t>(n));
    if (t->type == QuantType::F32) {
        std::memcpy(out.data(), t->data, static_cast<size_t>(n) * 4);
    } else if (t->type == QuantType::BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(t->data);
        for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = bf16_to_f32(p[i]);
    } else if (t->type == QuantType::F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(t->data);
        for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = host_fp16_to_fp32(p[i]);
    } else {
        throw std::runtime_error(who + ": unsupported dense tensor type for " + t->name);
    }
    return out;
}

PackedWeight soa_q8_0_rows(const PackedWeight& w, int64_t row0, int64_t n) {
    if (w.type != QuantType::SOA_Q8_0 || row0 < 0 || n <= 0 || row0 + n > w.M) {
        throw std::runtime_error("soa_q8_0_rows: rows out of range");
    }
    PackedWeight s = w;
    s.M = n;
    s.qs = static_cast<int8_t*>(w.qs) + row0 * w.qs_row_bytes;
    s.scales = static_cast<uint8_t*>(w.scales) + row0 * w.d_row_bytes;
    s.qs_slice_bytes = static_cast<size_t>(w.qs_row_bytes) * n;
    s.d_slice_bytes = static_cast<size_t>(w.d_row_bytes) * n;
    return s;
}

DraftArena::~DraftArena() {
    drop_staging();
    for (void* p : allocs_) cudaFree(p);
}

void DraftArena::drop_staging() {
    if (staging_) cudaFree(staging_);
    staging_ = nullptr;
    staging_cap_ = 0;
}

void* DraftArena::alloc(size_t bytes) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, align_up(std::max<size_t>(bytes, 16), 256)));
    allocs_.push_back(p);
    return p;
}

const GGUFTensorInfo* DraftArena::tensor(const GGUFFile& g, const std::string& name) const {
    const GGUFTensorInfo* t = g.get_tensor(name);
    if (!t) throw std::runtime_error(who_ + ": missing tensor " + name);
    return t;
}

float* DraftArena::f32(const GGUFFile& g, const std::string& name) {
    const std::vector<float> h = draft_tensor_to_f32(tensor(g, name), who_);
    float* d = alloc_n<float>(h.size());
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

half* DraftArena::f16(const GGUFFile& g, const std::string& name) {
    const GGUFTensorInfo* t = tensor(g, name);
    const size_t n = static_cast<size_t>(n_elements(t));
    half* d = alloc_n<half>(n);
    if (t->type == QuantType::F16) { // F16 -> F32 -> F16 is exact, so the bytes go up as they are
        CUDA_CHECK(cudaMemcpy(d, t->data, n * 2, cudaMemcpyHostToDevice));
        return d;
    }
    const std::vector<float> h = draft_tensor_to_f32(t, who_);
    std::vector<uint16_t> hb(n);
    for (size_t i = 0; i < n; ++i) hb[i] = f32_to_f16_bits(h[i]);
    CUDA_CHECK(cudaMemcpy(d, hb.data(), n * 2, cudaMemcpyHostToDevice));
    return d;
}

PackedWeight DraftArena::q8_soa(const GGUFFile& g, const std::vector<std::string>& names) {
    std::vector<const GGUFTensorInfo*> ts;
    PackedWeight w;
    w.type = QuantType::SOA_Q8_0;
    for (const auto& name : names) {
        const GGUFTensorInfo* t = tensor(g, name);
        if (t->type != QuantType::Q8_0) throw std::runtime_error(who_ + ": expected Q8_0 for " + name);
        if (w.K && w.K != t->dims[0]) throw std::runtime_error(who_ + ": stacked tensors differ in K: " + name);
        w.K = t->dims[0];
        w.M += t->dims[1];
        ts.push_back(t);
    }
    w.qs_row_bytes = static_cast<int64_t>(align_up(static_cast<size_t>(w.K), 16));
    w.d_row_bytes = static_cast<int64_t>(align_up(static_cast<size_t>(w.K / 32) * 2, 4));
    w.qs_slice_bytes = static_cast<size_t>(w.qs_row_bytes) * w.M;
    w.d_slice_bytes = static_cast<size_t>(w.d_row_bytes) * w.M;
    w.qs = alloc(w.qs_slice_bytes);
    w.scales = alloc(w.d_slice_bytes);
    int64_t row = 0;
    for (const GGUFTensorInfo* t : ts) {
        if (t->n_bytes > staging_cap_) {
            drop_staging();
            CUDA_CHECK(cudaMalloc(&staging_, t->n_bytes));
            staging_cap_ = t->n_bytes;
        }
        CUDA_CHECK(cudaMemcpy(staging_, t->data, t->n_bytes, cudaMemcpyHostToDevice));
        cuda::launch_repack_q8_0_to_soa(staging_, static_cast<int8_t*>(w.qs) + row * w.qs_row_bytes,
                                        static_cast<uint8_t*>(w.scales) + row * w.d_row_bytes, t->dims[1], w.K,
                                        w.qs_row_bytes, w.d_row_bytes, stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        row += t->dims[1];
    }
    return w;
}

} // namespace inkling
