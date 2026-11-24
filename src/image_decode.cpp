#include "inkling/image_decode.hpp"

#include "stb_image.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace inkling {

namespace {

uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        int shift = 14 - exp;
        uint32_t r = (mant >> (shift - 1)) & 1u;
        return static_cast<uint16_t>(sign | ((mant >> shift) + r));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t half_mant = mant >> 13;
    if ((mant >> 12) & 1u) {
        half_mant += 1u;
        if (half_mant & 0x400u) {
            half_mant = 0;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (half_mant & 0x3FFu));
}

bool ascii_iequals(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

bool ascii_istarts_with(const std::string& s, const char* prefix) {
    const size_t n = std::strlen(prefix);
    if (s.size() < n) return false;
    for (size_t i = 0; i < n; ++i) {
        if (std::tolower(static_cast<unsigned char>(s[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

void validate_dimensions(int w, int h) {
    if (w <= 0 || h <= 0) {
        throw std::runtime_error("image has non-positive dimensions");
    }
    if (w > kMaxImageDim || h > kMaxImageDim) {
        throw std::runtime_error("image dimension exceeds limit (" + std::to_string(w) + "x" +
                                 std::to_string(h) + " > " + std::to_string(kMaxImageDim) + ")");
    }
    if (static_cast<int64_t>(w) * h > kMaxImagePixels) {
        throw std::runtime_error("image pixel count exceeds limit (" + std::to_string(w) + "x" +
                                 std::to_string(h) + ")");
    }
}

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

void compute_image_hash(DecodedImage& img) {
    uint64_t h0 = 14695981039346656037ULL;
    uint64_t h1 = 0x517cc1b727220a95ULL;
    auto feed_u32 = [&](uint32_t v) {
        for (int s = 0; s < 32; s += 8) {
            const uint8_t b = static_cast<uint8_t>((v >> s) & 0xFFu);
            h0 ^= b;
            h0 *= 1099511628211ULL;
            h1 = splitmix64(h1 ^ b);
        }
    };
    feed_u32(static_cast<uint32_t>(img.width));
    feed_u32(static_cast<uint32_t>(img.height));

    const uint8_t* p = img.rgb.data();
    const size_t n = img.rgb.size();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8);
        h0 ^= w;
        h0 *= 1099511628211ULL;
        h1 = splitmix64(h1 ^ w);
    }
    for (; i < n; ++i) {
        h0 ^= p[i];
        h0 *= 1099511628211ULL;
        h1 = splitmix64(h1 ^ p[i]);
    }
    img.hash0 = splitmix64(h0);
    img.hash1 = splitmix64(h1);
}

struct WebPFuncs {
    using GetInfoFn = int (*)(const uint8_t*, size_t, int*, int*);
    using DecodeRgbaFn = uint8_t* (*)(const uint8_t*, size_t, int*, int*);
    using FreeFn = void (*)(void*);

    bool available = false;
    GetInfoFn get_info = nullptr;
    DecodeRgbaFn decode_rgba = nullptr;
    FreeFn free_fn = nullptr;
};

const WebPFuncs& get_webp_funcs() {
    static WebPFuncs funcs;
    static std::once_flag once;
    std::call_once(once, [] {
        void* h = ::dlopen("libwebp.so.7", RTLD_LAZY | RTLD_LOCAL);
        if (!h) h = ::dlopen("libwebp.so", RTLD_LAZY | RTLD_LOCAL);
        if (!h) return;
        funcs.get_info = reinterpret_cast<WebPFuncs::GetInfoFn>(::dlsym(h, "WebPGetInfo"));
        funcs.decode_rgba = reinterpret_cast<WebPFuncs::DecodeRgbaFn>(::dlsym(h, "WebPDecodeRGBA"));
        funcs.free_fn = reinterpret_cast<WebPFuncs::FreeFn>(::dlsym(h, "WebPFree"));
        funcs.available = funcs.get_info && funcs.decode_rgba && funcs.free_fn;
    });
    return funcs;
}

DecodedImage composite_checkerboard_rgba(const uint8_t* rgba, int w, int h) {
    DecodedImage out;
    out.width = w;
    out.height = h;
    out.rgb.resize(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        const int by = y >> 3;
        for (int x = 0; x < w; ++x) {
            const int bg = ((by + (x >> 3)) & 1) == 0 ? 204 : 153;
            const size_t si = (static_cast<size_t>(y) * w + x) * 4;
            const size_t di = (static_cast<size_t>(y) * w + x) * 3;
            const int a = rgba[si + 3];
            for (int c = 0; c < 3; ++c) {
                const int col = rgba[si + c];
                out.rgb[di + c] = static_cast<uint8_t>((col * a + bg * (255 - a) + 127) / 255);
            }
        }
    }
    compute_image_hash(out);
    return out;
}

} // namespace

std::vector<uint8_t> decode_base64(const std::string& b64, size_t max_bytes) {
    static const std::array<int8_t, 256> kDec = [] {
        std::array<int8_t, 256> t;
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[c] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[c] = static_cast<int8_t>(26 + c - 'a');
        for (int c = '0'; c <= '9'; ++c) t[c] = static_cast<int8_t>(52 + c - '0');
        t[static_cast<uint8_t>('+')] = 62;
        t[static_cast<uint8_t>('/')] = 63;
        return t;
    }();

    size_t n_syms = 0;
    for (unsigned char c : b64) {
        if (!std::isspace(c)) ++n_syms;
    }
    if (n_syms % 4 != 0) {
        throw std::runtime_error("invalid base64 length");
    }

    std::vector<uint8_t> out;
    out.reserve((n_syms / 4) * 3);

    int vals[4] = {0, 0, 0, 0};
    int k = 0;
    int pad_count = 0;
    bool seen_pad = false;
    for (unsigned char c : b64) {
        if (std::isspace(c)) continue;
        if (c == '=') {
            if (k < 2) {
                throw std::runtime_error("invalid base64 padding position");
            }
            seen_pad = true;
            vals[k++] = 0;
            ++pad_count;
        } else {
            if (seen_pad) {
                throw std::runtime_error("non-padding character after base64 '='");
            }
            const int v = kDec[c];
            if (v < 0) {
                throw std::runtime_error("invalid base64 character");
            }
            vals[k++] = v;
        }
        if (k == 4) {
            if (pad_count > 2) {
                throw std::runtime_error("too many '=' padding characters in base64");
            }
            const uint32_t triple = (static_cast<uint32_t>(vals[0]) << 18) |
                                    (static_cast<uint32_t>(vals[1]) << 12) |
                                    (static_cast<uint32_t>(vals[2]) << 6) |
                                    static_cast<uint32_t>(vals[3]);
            const size_t emit = static_cast<size_t>(3 - pad_count);
            if (out.size() + emit > max_bytes) {
                throw std::runtime_error("decoded image exceeds maximum allowed size");
            }
            out.push_back(static_cast<uint8_t>((triple >> 16) & 0xFFu));
            if (pad_count < 2) out.push_back(static_cast<uint8_t>((triple >> 8) & 0xFFu));
            if (pad_count == 0) out.push_back(static_cast<uint8_t>(triple & 0xFFu));
            k = 0;
            pad_count = 0;
        }
    }
    return out;
}

std::vector<uint8_t> parse_image_data_uri(const std::string& uri, size_t max_bytes) {
    if (!ascii_istarts_with(uri, "data:")) {
        throw std::runtime_error("only data:image/...;base64,... URIs are supported for image_url");
    }
    const size_t comma = uri.find(',');
    if (comma == std::string::npos) {
        throw std::runtime_error("malformed image data URI (missing comma)");
    }
    const std::string meta = uri.substr(5, comma - 5);
    const size_t semi = meta.find(';');
    const std::string mime = (semi == std::string::npos) ? meta : meta.substr(0, semi);
    if (!ascii_istarts_with(mime, "image/") && !ascii_iequals(mime, "application/octet-stream")) {
        throw std::runtime_error("image data URI must have an image/* media type");
    }
    // Check that one of the metadata parameters is `base64`.
    bool is_b64 = false;
    if (semi != std::string::npos) {
        size_t pos = semi + 1;
        while (pos <= meta.size()) {
            const size_t nxt = meta.find(';', pos);
            const std::string tok = (nxt == std::string::npos) ? meta.substr(pos) : meta.substr(pos, nxt - pos);
            if (ascii_iequals(tok, "base64")) {
                is_b64 = true;
                break;
            }
            if (nxt == std::string::npos) break;
            pos = nxt + 1;
        }
    }
    if (!is_b64) {
        throw std::runtime_error("image data URI must use ;base64 encoding");
    }
    std::vector<uint8_t> raw = decode_base64(uri.substr(comma + 1), max_bytes);
    if (raw.empty()) {
        throw std::runtime_error("image data URI payload is empty");
    }
    return raw;
}

DecodedImage decode_image_bytes(const uint8_t* data, size_t size) {
    if (!data || size == 0) {
        throw std::runtime_error("empty image data");
    }
    if (size > kMaxImageBytes) {
        throw std::runtime_error("image payload exceeds " + std::to_string(kMaxImageBytes) + " byte limit");
    }

    const bool is_webp = size >= 12 &&
                         std::memcmp(data, "RIFF", 4) == 0 &&
                         std::memcmp(data + 8, "WEBP", 4) == 0;
    if (is_webp) {
        const WebPFuncs& wp = get_webp_funcs();
        if (!wp.available) {
            throw std::runtime_error("WebP image decoding unavailable (libwebp.so.7 not found)");
        }
        int w = 0, h = 0;
        if (!wp.get_info(data, size, &w, &h)) {
            throw std::runtime_error("invalid WebP image header");
        }
        validate_dimensions(w, h);
        uint8_t* rgba = wp.decode_rgba(data, size, &w, &h);
        if (!rgba) {
            throw std::runtime_error("failed to decode WebP image");
        }
        try {
            DecodedImage out = composite_checkerboard_rgba(rgba, w, h);
            wp.free_fn(rgba);
            return out;
        } catch (...) {
            wp.free_fn(rgba);
            throw;
        }
    }

    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(data, static_cast<int>(size), &w, &h, &comp)) {
        const char* reason = stbi_failure_reason();
        throw std::runtime_error(std::string("unsupported or corrupt image: ") + (reason ? reason : "unknown error"));
    }
    validate_dimensions(w, h);

    int lw = 0, lh = 0, lcomp = 0;
    unsigned char* rgba = stbi_load_from_memory(data, static_cast<int>(size), &lw, &lh, &lcomp, 4);
    if (!rgba) {
        const char* reason = stbi_failure_reason();
        throw std::runtime_error(std::string("failed to decode image: ") + (reason ? reason : "unknown error"));
    }
    try {
        validate_dimensions(lw, lh);
        DecodedImage out = composite_checkerboard_rgba(rgba, lw, lh);
        stbi_image_free(rgba);
        return out;
    } catch (...) {
        stbi_image_free(rgba);
        throw;
    }
}

DecodedImage load_image_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("failed to open image file: " + path);
    }
    const std::streamoff sz = ifs.tellg();
    if (sz <= 0) {
        throw std::runtime_error("image file is empty: " + path);
    }
    if (static_cast<size_t>(sz) > kMaxImageBytes) {
        throw std::runtime_error("image file exceeds byte limit: " + path);
    }
    ifs.seekg(0);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("failed to read image file: " + path);
    }
    return decode_image_bytes(buf.data(), buf.size());
}

VisionGrid compute_vision_grid(int width, int height, int patch_size, int merge_size) {
    if (width <= 0 || height <= 0 || patch_size <= 0 || merge_size <= 0) {
        throw std::runtime_error("compute_vision_grid: invalid non-positive parameter");
    }
    const int unit = patch_size * merge_size;
    VisionGrid g;
    g.rows = (height + unit - 1) / unit;
    g.cols = (width + unit - 1) / unit;
    g.n_tokens = g.rows * g.cols;
    g.hp = g.rows * merge_size;
    g.wp = g.cols * merge_size;
    g.n_patches = g.hp * g.wp;
    return g;
}

std::vector<uint16_t> extract_vision_patches_f16(const DecodedImage& img,
                                                 int patch_size,
                                                 int merge_size,
                                                 const float mean[3],
                                                 const float std[3]) {
    if (img.rgb.size() != static_cast<size_t>(img.width) * img.height * 3) {
        throw std::runtime_error("extract_vision_patches_f16: RGB buffer size mismatch");
    }
    const VisionGrid g = compute_vision_grid(img.width, img.height, patch_size, merge_size);

    // Precompute FP16 lookup tables for [0..255] and right/bottom pad value (-1.0 on [0, 255] scale).
    uint16_t lut[3][256];
    uint16_t pad_val[3];
    for (int c = 0; c < 3; ++c) {
        const float inv255 = 1.0f / 255.0f;
        const float inv_std = 1.0f / std[c];
        for (int v = 0; v < 256; ++v) {
            const float norm = (static_cast<float>(v) * inv255 - mean[c]) * inv_std;
            lut[c][v] = f32_to_f16(norm);
        }
        pad_val[c] = f32_to_f16((-1.0f * inv255 - mean[c]) * inv_std);
    }

    const int P = patch_size;
    const size_t patch_elems = static_cast<size_t>(3) * P * P;
    std::vector<uint16_t> out(static_cast<size_t>(g.n_patches) * patch_elems);

    for (int py = 0; py < g.hp; ++py) {
        const int y0 = py * P;
        for (int px = 0; px < g.wp; ++px) {
            const int x0 = px * P;
            uint16_t* dst = out.data() + (static_cast<size_t>(py) * g.wp + px) * patch_elems;
            const bool interior = (y0 + P <= img.height) && (x0 + P <= img.width);
            if (interior) {
                for (int c = 0; c < 3; ++c) {
                    const uint16_t* lut_c = lut[c];
                    uint16_t* dst_c = dst + static_cast<size_t>(c) * P * P;
                    for (int ky = 0; ky < P; ++ky) {
                        const uint8_t* src_row = img.rgb.data() + (static_cast<size_t>(y0 + ky) * img.width + x0) * 3 + c;
                        uint16_t* dst_row = dst_c + ky * P;
                        for (int kx = 0; kx < P; ++kx) {
                            dst_row[kx] = lut_c[src_row[kx * 3]];
                        }
                    }
                }
            } else {
                for (int c = 0; c < 3; ++c) {
                    const uint16_t* lut_c = lut[c];
                    const uint16_t pv = pad_val[c];
                    uint16_t* dst_c = dst + static_cast<size_t>(c) * P * P;
                    for (int ky = 0; ky < P; ++ky) {
                        const int iy = y0 + ky;
                        uint16_t* dst_row = dst_c + ky * P;
                        if (iy < img.height) {
                            const uint8_t* src_row = img.rgb.data() + static_cast<size_t>(iy) * img.width * 3;
                            for (int kx = 0; kx < P; ++kx) {
                                const int ix = x0 + kx;
                                dst_row[kx] = (ix < img.width) ? lut_c[src_row[static_cast<size_t>(ix) * 3 + c]] : pv;
                            }
                        } else {
                            for (int kx = 0; kx < P; ++kx) {
                                dst_row[kx] = pv;
                            }
                        }
                    }
                }
            }
        }
    }
    return out;
}

} // namespace inkling
