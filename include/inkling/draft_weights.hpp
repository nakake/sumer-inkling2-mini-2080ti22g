#pragma once

#include "gguf.hpp"
#include "types.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace inkling {

// Host F32 copy of an F32 / F16 / BF16 GGUF tensor; `who` prefixes the error for any other type.
std::vector<float> draft_tensor_to_f32(const GGUFTensorInfo* t, const std::string& who);

// Rows [row0, row0 + n) of a SoA Q8_0 weight, sharing its buffers (rows of a SoA weight are independent).
PackedWeight soa_q8_0_rows(const PackedWeight& w, int64_t row0, int64_t n);

// Device memory of one draft model, freed together when the arena goes, and the GGUF uploads the draft loaders
// (DSparkDraft, DFlash2Draft) share. Errors name the tensor and start with `who`.
class DraftArena {
public:
    DraftArena(std::string who, cudaStream_t stream) : who_(std::move(who)), stream_(stream) {}
    ~DraftArena();
    DraftArena(const DraftArena&) = delete;
    DraftArena& operator=(const DraftArena&) = delete;

    void* alloc(size_t bytes);
    template <typename T>
    T* alloc_n(size_t n) { return reinterpret_cast<T*>(alloc(n * sizeof(T))); }
    const GGUFTensorInfo* tensor(const GGUFFile& g, const std::string& name) const;
    float* f32(const GGUFFile& g, const std::string& name);
    half* f16(const GGUFFile& g, const std::string& name);
    // Q8_0 tensors sharing K, stacked along M into one SoA weight (rows are independent, so one GEMV over the
    // stack equals the separate GEMVs row for row).
    PackedWeight q8_soa(const GGUFFile& g, const std::vector<std::string>& names);
    // Frees the upload staging buffer q8_soa keeps between calls (end of load).
    void drop_staging();

private:
    std::string who_;
    cudaStream_t stream_;
    std::vector<void*> allocs_;
    void* staging_ = nullptr;
    size_t staging_cap_ = 0;
};

} // namespace inkling
