#include "inkling/gguf.hpp"

#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace inkling {

namespace {

class Cursor {
public:
    Cursor(const uint8_t* ptr, size_t size) : ptr_(ptr), end_(ptr + size) {}

    template <typename T>
    T read() {
        if (ptr_ + sizeof(T) > end_) {
            throw std::runtime_error("GGUF truncated while reading scalar");
        }
        T val;
        std::memcpy(&val, ptr_, sizeof(T));
        ptr_ += sizeof(T);
        return val;
    }

    std::string read_str() {
        uint64_t len = read<uint64_t>();
        if (len > static_cast<size_t>(end_ - ptr_)) {
            throw std::runtime_error("GGUF truncated while reading string");
        }
        std::string s(reinterpret_cast<const char*>(ptr_), len);
        ptr_ += len;
        return s;
    }

    size_t offset_from(const uint8_t* base) const { return static_cast<size_t>(ptr_ - base); }
    const uint8_t* ptr() const { return ptr_; }

private:
    const uint8_t* ptr_;
    const uint8_t* end_;
};

GGUFValue read_meta_value(Cursor& c, GGUFMetaType type);

template <typename T>
std::vector<int64_t> read_i64_vec(Cursor& c, uint64_t n) {
    std::vector<int64_t> out(n);
    for (uint64_t i = 0; i < n; ++i) {
        out[i] = static_cast<int64_t>(c.read<T>());
    }
    return out;
}

template <typename T>
std::vector<uint64_t> read_u64_vec(Cursor& c, uint64_t n) {
    std::vector<uint64_t> out(n);
    for (uint64_t i = 0; i < n; ++i) {
        out[i] = static_cast<uint64_t>(c.read<T>());
    }
    return out;
}

GGUFValue read_meta_value(Cursor& c, GGUFMetaType type) {
    GGUFValue v;
    v.type = type;
    switch (type) {
        case GGUFMetaType::UINT8: v.val = static_cast<uint64_t>(c.read<uint8_t>()); break;
        case GGUFMetaType::INT8: v.val = static_cast<int64_t>(c.read<int8_t>()); break;
        case GGUFMetaType::UINT16: v.val = static_cast<uint64_t>(c.read<uint16_t>()); break;
        case GGUFMetaType::INT16: v.val = static_cast<int64_t>(c.read<int16_t>()); break;
        case GGUFMetaType::UINT32: v.val = static_cast<uint64_t>(c.read<uint32_t>()); break;
        case GGUFMetaType::INT32: v.val = static_cast<int64_t>(c.read<int32_t>()); break;
        case GGUFMetaType::UINT64: v.val = c.read<uint64_t>(); break;
        case GGUFMetaType::INT64: v.val = c.read<int64_t>(); break;
        case GGUFMetaType::FLOAT32: v.val = static_cast<double>(c.read<float>()); break;
        case GGUFMetaType::FLOAT64: v.val = c.read<double>(); break;
        case GGUFMetaType::BOOL: v.val = (c.read<uint8_t>() != 0); break;
        case GGUFMetaType::STRING: v.val = c.read_str(); break;
        case GGUFMetaType::ARRAY: {
            auto et = static_cast<GGUFMetaType>(c.read<uint32_t>());
            uint64_t n = c.read<uint64_t>();
            v.elem_type = et;
            switch (et) {
                case GGUFMetaType::UINT8: v.val = read_u64_vec<uint8_t>(c, n); break;
                case GGUFMetaType::INT8: v.val = read_i64_vec<int8_t>(c, n); break;
                case GGUFMetaType::UINT16: v.val = read_u64_vec<uint16_t>(c, n); break;
                case GGUFMetaType::INT16: v.val = read_i64_vec<int16_t>(c, n); break;
                case GGUFMetaType::UINT32: v.val = read_u64_vec<uint32_t>(c, n); break;
                case GGUFMetaType::INT32: v.val = read_i64_vec<int32_t>(c, n); break;
                case GGUFMetaType::UINT64: v.val = read_u64_vec<uint64_t>(c, n); break;
                case GGUFMetaType::INT64: v.val = read_i64_vec<int64_t>(c, n); break;
                case GGUFMetaType::FLOAT32: {
                    std::vector<double> arr(n);
                    for (uint64_t i = 0; i < n; ++i) arr[i] = static_cast<double>(c.read<float>());
                    v.val = std::move(arr);
                    break;
                }
                case GGUFMetaType::FLOAT64: {
                    std::vector<double> arr(n);
                    for (uint64_t i = 0; i < n; ++i) arr[i] = c.read<double>();
                    v.val = std::move(arr);
                    break;
                }
                case GGUFMetaType::BOOL: {
                    std::vector<bool> arr(n);
                    for (uint64_t i = 0; i < n; ++i) arr[i] = (c.read<uint8_t>() != 0);
                    v.val = std::move(arr);
                    break;
                }
                case GGUFMetaType::STRING: {
                    std::vector<std::string> arr;
                    arr.reserve(n);
                    for (uint64_t i = 0; i < n; ++i) arr.push_back(c.read_str());
                    v.val = std::move(arr);
                    break;
                }
                default:
                    throw std::runtime_error("Unsupported nested GGUF array element type");
            }
            break;
        }
        default:
            throw std::runtime_error("Unknown GGUF metadata type");
    }
    return v;
}

} // namespace

bool GGUFValue::as_bool(bool def) const {
    if (auto p = std::get_if<bool>(&val)) return *p;
    if (auto p = std::get_if<uint64_t>(&val)) return *p != 0;
    if (auto p = std::get_if<int64_t>(&val)) return *p != 0;
    return def;
}

int64_t GGUFValue::as_i64(int64_t def) const {
    if (auto p = std::get_if<int64_t>(&val)) return *p;
    if (auto p = std::get_if<uint64_t>(&val)) return static_cast<int64_t>(*p);
    if (auto p = std::get_if<double>(&val)) return static_cast<int64_t>(*p);
    return def;
}

uint64_t GGUFValue::as_u64(uint64_t def) const {
    if (auto p = std::get_if<uint64_t>(&val)) return *p;
    if (auto p = std::get_if<int64_t>(&val)) return static_cast<uint64_t>(*p);
    if (auto p = std::get_if<double>(&val)) return static_cast<uint64_t>(*p);
    return def;
}

double GGUFValue::as_f64(double def) const {
    if (auto p = std::get_if<double>(&val)) return *p;
    if (auto p = std::get_if<int64_t>(&val)) return static_cast<double>(*p);
    if (auto p = std::get_if<uint64_t>(&val)) return static_cast<double>(*p);
    return def;
}

std::string GGUFValue::as_str(const std::string& def) const {
    if (auto p = std::get_if<std::string>(&val)) return *p;
    return def;
}

std::vector<int64_t> GGUFValue::as_i64_arr() const {
    if (auto p = std::get_if<std::vector<int64_t>>(&val)) return *p;
    if (auto p = std::get_if<std::vector<uint64_t>>(&val)) {
        std::vector<int64_t> out(p->size());
        for (size_t i = 0; i < p->size(); ++i) out[i] = static_cast<int64_t>((*p)[i]);
        return out;
    }
    return {};
}

std::vector<double> GGUFValue::as_f64_arr() const {
    if (auto p = std::get_if<std::vector<double>>(&val)) return *p;
    if (auto p = std::get_if<std::vector<int64_t>>(&val)) {
        std::vector<double> out(p->size());
        for (size_t i = 0; i < p->size(); ++i) out[i] = static_cast<double>((*p)[i]);
        return out;
    }
    if (auto p = std::get_if<std::vector<uint64_t>>(&val)) {
        std::vector<double> out(p->size());
        for (size_t i = 0; i < p->size(); ++i) out[i] = static_cast<double>((*p)[i]);
        return out;
    }
    return {};
}

std::vector<bool> GGUFValue::as_bool_arr() const {
    if (auto p = std::get_if<std::vector<bool>>(&val)) return *p;
    if (auto p = std::get_if<std::vector<int64_t>>(&val)) {
        std::vector<bool> out(p->size());
        for (size_t i = 0; i < p->size(); ++i) out[i] = ((*p)[i] != 0);
        return out;
    }
    if (auto p = std::get_if<std::vector<uint64_t>>(&val)) {
        std::vector<bool> out(p->size());
        for (size_t i = 0; i < p->size(); ++i) out[i] = ((*p)[i] != 0);
        return out;
    }
    return {};
}

std::vector<std::string> GGUFValue::as_str_arr() const {
    if (auto p = std::get_if<std::vector<std::string>>(&val)) return *p;
    return {};
}

GGUFFile::GGUFFile(const std::string& path) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("Failed to open GGUF file: " + path);
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
        ::close(fd_);
        throw std::runtime_error("Failed to stat GGUF file: " + path);
    }
    file_size_ = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped == MAP_FAILED) {
        ::close(fd_);
        throw std::runtime_error("Failed to mmap GGUF file: " + path);
    }
    map_ = static_cast<const uint8_t*>(mapped);

    Cursor c(map_, file_size_);
    uint8_t magic[4];
    for (int i = 0; i < 4; ++i) magic[i] = c.read<uint8_t>();
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        throw std::runtime_error("Not a GGUF file: " + path);
    }
    version_ = c.read<uint32_t>();
    if (version_ < 2 || version_ > 3) {
        throw std::runtime_error("Unsupported GGUF version: " + std::to_string(version_));
    }
    uint64_t n_tensors = c.read<uint64_t>();
    uint64_t n_kv = c.read<uint64_t>();

    kv_.reserve(n_kv);
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = c.read_str();
        auto vt = static_cast<GGUFMetaType>(c.read<uint32_t>());
        GGUFValue val = read_meta_value(c, vt);
        if (key == "general.alignment") {
            alignment_ = val.as_u64(32);
        }
        kv_.emplace(std::move(key), std::move(val));
    }

    tensors_.reserve(n_tensors);
    tensor_index_.reserve(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GGUFTensorInfo info;
        info.name = c.read_str();
        info.n_dims = c.read<uint32_t>();
        if (info.n_dims > 4) {
            throw std::runtime_error("Tensor has >4 dims: " + info.name);
        }
        int64_t ne = 1;
        for (uint32_t d = 0; d < info.n_dims; ++d) {
            info.dims[d] = static_cast<int64_t>(c.read<uint64_t>());
            ne *= info.dims[d];
        }
        info.type = static_cast<QuantType>(c.read<uint32_t>());
        info.offset = c.read<uint64_t>();
        size_t bs = quant_block_size(info.type);
        size_t tb = quant_type_bytes(info.type);
        if (tb == 0) {
            throw std::runtime_error("Unsupported GGML type " + std::to_string(static_cast<uint32_t>(info.type)) +
                                     " for tensor " + info.name);
        }
        info.n_bytes = (static_cast<size_t>(ne) / bs) * tb;
        tensor_index_[info.name] = tensors_.size();
        tensors_.push_back(std::move(info));
    }

    size_t hdr_end = c.offset_from(map_);
    size_t data_off = align_up(hdr_end, alignment_);
    if (data_off > file_size_) {
        throw std::runtime_error("GGUF header exceeds file size");
    }
    data_base_ = map_ + data_off;
    for (auto& t : tensors_) {
        if (data_off + t.offset + t.n_bytes > file_size_) {
            throw std::runtime_error("GGUF tensor out of bounds: " + t.name);
        }
        t.data = data_base_ + t.offset;
    }
}

GGUFFile::~GGUFFile() {
    if (map_ && map_ != MAP_FAILED) {
        ::munmap(const_cast<uint8_t*>(map_), file_size_);
    }
    if (fd_ >= 0) {
        ::close(fd_);
    }
}

bool GGUFFile::has_kv(const std::string& key) const {
    return kv_.find(key) != kv_.end();
}

const GGUFValue* GGUFFile::get_kv(const std::string& key) const {
    auto it = kv_.find(key);
    return it != kv_.end() ? &it->second : nullptr;
}

std::string GGUFFile::get_str(const std::string& key, const std::string& def) const {
    auto v = get_kv(key);
    return v ? v->as_str(def) : def;
}

int64_t GGUFFile::get_i64(const std::string& key, int64_t def) const {
    auto v = get_kv(key);
    return v ? v->as_i64(def) : def;
}

uint64_t GGUFFile::get_u64(const std::string& key, uint64_t def) const {
    auto v = get_kv(key);
    return v ? v->as_u64(def) : def;
}

double GGUFFile::get_f64(const std::string& key, double def) const {
    auto v = get_kv(key);
    return v ? v->as_f64(def) : def;
}

bool GGUFFile::get_bool(const std::string& key, bool def) const {
    auto v = get_kv(key);
    return v ? v->as_bool(def) : def;
}

std::vector<int64_t> GGUFFile::get_i64_arr(const std::string& key) const {
    auto v = get_kv(key);
    return v ? v->as_i64_arr() : std::vector<int64_t>{};
}

std::vector<double> GGUFFile::get_f64_arr(const std::string& key) const {
    auto v = get_kv(key);
    return v ? v->as_f64_arr() : std::vector<double>{};
}

std::vector<bool> GGUFFile::get_bool_arr(const std::string& key) const {
    auto v = get_kv(key);
    return v ? v->as_bool_arr() : std::vector<bool>{};
}

std::vector<std::string> GGUFFile::get_str_arr(const std::string& key) const {
    auto v = get_kv(key);
    return v ? v->as_str_arr() : std::vector<std::string>{};
}

bool GGUFFile::has_arch_kv(const std::string& arch, const std::string& suffix) const {
    return has_kv(arch + "." + suffix);
}

const GGUFValue* GGUFFile::get_arch_kv(const std::string& arch, const std::string& suffix) const {
    return get_kv(arch + "." + suffix);
}

bool GGUFFile::has_tensor(const std::string& name) const {
    return tensor_index_.find(name) != tensor_index_.end();
}

const GGUFTensorInfo* GGUFFile::get_tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    return it != tensor_index_.end() ? &tensors_[it->second] : nullptr;
}

} // namespace inkling
