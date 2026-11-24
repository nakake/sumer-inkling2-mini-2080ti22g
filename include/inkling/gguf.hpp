#pragma once

#include "types.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace inkling {

enum class GGUFMetaType : uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12,
};

struct GGUFTensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    int64_t dims[4] = {1, 1, 1, 1};
    QuantType type = QuantType::F32;
    uint64_t offset = 0; // relative to data_base
    size_t n_bytes = 0;
    const void* data = nullptr; // pointer inside mmap
};

struct GGUFValue {
    GGUFMetaType type = GGUFMetaType::UINT32;
    GGUFMetaType elem_type = GGUFMetaType::UINT32;
    std::variant<
        uint64_t,
        int64_t,
        double,
        bool,
        std::string,
        std::vector<uint64_t>,
        std::vector<int64_t>,
        std::vector<double>,
        std::vector<bool>,
        std::vector<std::string>
    > val;

    bool as_bool(bool def = false) const;
    int64_t as_i64(int64_t def = 0) const;
    uint64_t as_u64(uint64_t def = 0) const;
    double as_f64(double def = 0.0) const;
    std::string as_str(const std::string& def = "") const;
    std::vector<int64_t> as_i64_arr() const;
    std::vector<double> as_f64_arr() const;
    std::vector<bool> as_bool_arr() const;
    std::vector<std::string> as_str_arr() const;
};

class GGUFFile {
public:
    explicit GGUFFile(const std::string& path);
    ~GGUFFile();

    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;

    uint32_t version() const { return version_; }
    uint64_t alignment() const { return alignment_; }
    const std::string& path() const { return path_; }

    bool has_kv(const std::string& key) const;
    const GGUFValue* get_kv(const std::string& key) const;

    std::string get_str(const std::string& key, const std::string& def = "") const;
    int64_t get_i64(const std::string& key, int64_t def = 0) const;
    uint64_t get_u64(const std::string& key, uint64_t def = 0) const;
    double get_f64(const std::string& key, double def = 0.0) const;
    bool get_bool(const std::string& key, bool def = false) const;
    std::vector<int64_t> get_i64_arr(const std::string& key) const;
    std::vector<double> get_f64_arr(const std::string& key) const;
    std::vector<bool> get_bool_arr(const std::string& key) const;
    std::vector<std::string> get_str_arr(const std::string& key) const;

    // Arch-prefixed lookup helper (e.g. tries "inkling2_loop.<suffix>" then "inkling2.<suffix>")
    bool has_arch_kv(const std::string& arch, const std::string& suffix) const;
    const GGUFValue* get_arch_kv(const std::string& arch, const std::string& suffix) const;

    bool has_tensor(const std::string& name) const;
    const GGUFTensorInfo* get_tensor(const std::string& name) const;
    const std::vector<GGUFTensorInfo>& tensors() const { return tensors_; }

private:
    std::string path_;
    int fd_ = -1;
    size_t file_size_ = 0;
    const uint8_t* map_ = nullptr;
    uint32_t version_ = 0;
    uint64_t alignment_ = 32;
    const uint8_t* data_base_ = nullptr;

    std::unordered_map<std::string, GGUFValue> kv_;
    std::vector<GGUFTensorInfo> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
};

} // namespace inkling
