#include "inkling/image_decode.hpp"
#include "inkling/stb_image_guard.hpp"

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
#include <utility>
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

struct TiffReader {
    const uint8_t* base;
    size_t len;
    bool big_endian;
    uint16_t u16(size_t off) const {
        return big_endian ? static_cast<uint16_t>((base[off] << 8) | base[off + 1])
                          : static_cast<uint16_t>(base[off] | (base[off + 1] << 8));
    }
    uint32_t u32(size_t off) const {
        const uint32_t b0 = base[off], b1 = base[off + 1], b2 = base[off + 2], b3 = base[off + 3];
        return big_endian ? (b0 << 24) | (b1 << 16) | (b2 << 8) | b3 : b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
};

int parse_tiff_orientation(const uint8_t* tiff_base, size_t tiff_len) {
    if (tiff_len < 8) return 1;
    TiffReader r{tiff_base, tiff_len, false};
    if (tiff_base[0] == 'I' && tiff_base[1] == 'I') {
        r.big_endian = false;
    } else if (tiff_base[0] == 'M' && tiff_base[1] == 'M') {
        r.big_endian = true;
    } else {
        return 1;
    }
    if (r.u16(2) != 42) return 1;
    const uint32_t ifd0 = r.u32(4);
    // Subtraction-form bounds checks: `ifd0 + 2 > tiff_len` could wrap for adversarial offsets.
    if (ifd0 > tiff_len || tiff_len - ifd0 < 2) return 1;
    const size_t n_entries = r.u16(ifd0);
    const size_t entries_off = static_cast<size_t>(ifd0) + 2;
    const size_t max_entries = (tiff_len - entries_off) / 12;
    const size_t n = std::min(n_entries, max_entries);
    for (size_t i = 0; i < n; ++i) {
        const size_t e = entries_off + i * 12;
        if (r.u16(e) != 0x0112) continue;
        if (r.u16(e + 2) != 3 || r.u32(e + 4) != 1) return 1;
        // A single SHORT is left-justified in the 4-byte value field for both byte orders,
        // so it is always bytes 8..9 (on "MM" it is NOT the low-order half of a u32 read).
        const uint16_t v = r.u16(e + 8);
        return (v >= 1 && v <= 8) ? v : 1;
    }
    return 1;
}

// Pixel mapping per EXIF 2.3 Orientation (see the dst(...) = src(x, y) table in image_decode.hpp).
void apply_exif_orientation(DecodedImage& img, int orientation) {
    if (orientation < 2 || orientation > 8) return;
    const int W = img.width, H = img.height;
    const bool swap = orientation >= 5;
    const int dw = swap ? H : W;
    const int dh = swap ? W : H;
    std::vector<uint8_t> dst(img.rgb.size());
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int dx = x, dy = y;
            switch (orientation) {
                case 2: dx = W - 1 - x; dy = y; break;
                case 3: dx = W - 1 - x; dy = H - 1 - y; break;
                case 4: dx = x; dy = H - 1 - y; break;
                case 5: dx = y; dy = x; break;
                case 6: dx = H - 1 - y; dy = x; break;
                case 7: dx = H - 1 - y; dy = W - 1 - x; break;
                case 8: dx = y; dy = W - 1 - x; break;
                default: break;
            }
            const size_t si = (static_cast<size_t>(y) * W + x) * 3;
            const size_t di = (static_cast<size_t>(dy) * dw + dx) * 3;
            dst[di + 0] = img.rgb[si + 0];
            dst[di + 1] = img.rgb[si + 1];
            dst[di + 2] = img.rgb[si + 2];
        }
    }
    img.width = dw;
    img.height = dh;
    img.rgb = std::move(dst);
}

DecodedImage composite_checkerboard_rgba(const uint8_t* rgba, int w, int h, int orientation = 1) {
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
    apply_exif_orientation(out, orientation);
    compute_image_hash(out);
    return out;
}

} // namespace

int parse_jpeg_exif_orientation(const uint8_t* data, size_t size) {
    if (!data || size < 2 || data[0] != 0xFF || data[1] != 0xD8) return 1;
    size_t pos = 2;
    while (pos < size) {
        if (data[pos] != 0xFF) return 1;
        while (pos < size && data[pos] == 0xFF) ++pos; // fill bytes
        if (pos >= size) return 1;
        const uint8_t marker = data[pos++];
        if (marker == 0xDA || marker == 0xD9 || marker == 0x00) return 1;
        if ((marker >= 0xD0 && marker <= 0xD7) || marker == 0x01) continue;
        if (size - pos < 2) return 1;
        const size_t seg_len = (static_cast<size_t>(data[pos]) << 8) | data[pos + 1];
        if (seg_len < 2 || seg_len > size - pos) return 1;
        const uint8_t* payload = data + pos + 2;
        const size_t payload_len = seg_len - 2;
        if (marker == 0xE1 && payload_len >= 6 && std::memcmp(payload, "Exif\0\0", 6) == 0) {
            return parse_tiff_orientation(payload + 6, payload_len - 6);
        }
        pos += seg_len;
    }
    return 1;
}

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
    int info_ok = 0;
    run_stbi_call([&] { info_ok = stbi_info_from_memory(data, static_cast<int>(size), &w, &h, &comp); });
    if (!info_ok) {
        const char* reason = stbi_failure_reason();
        throw std::runtime_error(std::string("unsupported or corrupt image: ") + (reason ? reason : "unknown error"));
    }
    validate_dimensions(w, h);

    int lw = 0, lh = 0, lcomp = 0;
    unsigned char* rgba = nullptr;
    run_stbi_call([&] { rgba = stbi_load_from_memory(data, static_cast<int>(size), &lw, &lh, &lcomp, 4); });
    if (!rgba) {
        const char* reason = stbi_failure_reason();
        throw std::runtime_error(std::string("failed to decode image: ") + (reason ? reason : "unknown error"));
    }
    // stb_image ignores EXIF, so phone portrait shots would otherwise reach the encoder sideways.
    const int orientation = parse_jpeg_exif_orientation(data, size);
    try {
        validate_dimensions(lw, lh);
        DecodedImage out = composite_checkerboard_rgba(rgba, lw, lh, orientation);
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

namespace {

// Pixel i of an n-pixel axis covers [i * m, (i + 1) * m) and pixel o of the m-pixel axis covers [o * n, (o + 1) * n)
// in units of 1 / (n * m), so overlaps are exact integers and the area filter has no floating boundary drift.
struct AxisTaps {
    std::vector<int> begin; // [dst + 1] offsets into src / weight
    std::vector<int> src;
    std::vector<float> weight;
};

AxisTaps make_area_taps(int src_n, int dst_n) {
    AxisTaps t;
    t.begin.reserve(static_cast<size_t>(dst_n) + 1);
    const int64_t n = src_n;
    const int64_t m = dst_n;
    for (int64_t o = 0; o < m; ++o) {
        t.begin.push_back(static_cast<int>(t.src.size()));
        const int64_t lo = o * n;
        const int64_t hi = (o + 1) * n;
        for (int64_t i = lo / m; i * m < hi; ++i) {
            const int64_t ov = std::min(hi, (i + 1) * m) - std::max(lo, i * m);
            if (ov <= 0) continue;
            t.src.push_back(static_cast<int>(i));
            t.weight.push_back(static_cast<float>(static_cast<double>(ov) / static_cast<double>(n)));
        }
    }
    t.begin.push_back(static_cast<int>(t.src.size()));
    return t;
}

// Separable area-average resample (PIL BOX / OpenCV INTER_AREA). Horizontal-filtered source rows are produced on
// demand and the last one is cached, because a source row straddling two output rows is read by both.
std::vector<uint8_t> resample_area(const std::vector<uint8_t>& src, int sw, int sh, int dw, int dh) {
    const AxisTaps tx = make_area_taps(sw, dw);
    const AxisTaps ty = make_area_taps(sh, dh);
    std::vector<uint8_t> dst(static_cast<size_t>(dw) * dh * 3);
    std::vector<float> hrow(static_cast<size_t>(dw) * 3);
    std::vector<float> acc(static_cast<size_t>(dw) * 3);
    int cached = -1;
    auto filter_row = [&](int sy) {
        if (sy == cached) return;
        const uint8_t* row = src.data() + static_cast<size_t>(sy) * sw * 3;
        for (int dx = 0; dx < dw; ++dx) {
            float r = 0.f, g = 0.f, b = 0.f;
            for (int k = tx.begin[dx]; k < tx.begin[dx + 1]; ++k) {
                const uint8_t* p = row + static_cast<size_t>(tx.src[k]) * 3;
                const float w = tx.weight[k];
                r += w * p[0];
                g += w * p[1];
                b += w * p[2];
            }
            hrow[dx * 3 + 0] = r;
            hrow[dx * 3 + 1] = g;
            hrow[dx * 3 + 2] = b;
        }
        cached = sy;
    };
    for (int dy = 0; dy < dh; ++dy) {
        std::fill(acc.begin(), acc.end(), 0.f);
        for (int k = ty.begin[dy]; k < ty.begin[dy + 1]; ++k) {
            filter_row(ty.src[k]);
            const float w = ty.weight[k];
            for (size_t i = 0; i < acc.size(); ++i) acc[i] += w * hrow[i];
        }
        uint8_t* out = dst.data() + static_cast<size_t>(dy) * dw * 3;
        for (size_t i = 0; i < acc.size(); ++i) {
            out[i] = static_cast<uint8_t>(std::clamp(std::lround(acc[i]), 0L, 255L));
        }
    }
    return dst;
}

} // namespace

bool downscale_image_to_max_patches(DecodedImage& img, int max_patches, int patch_size, int merge_size) {
    if (img.width <= 0 || img.height <= 0 || patch_size <= 0 || merge_size <= 0) {
        throw std::runtime_error("downscale_image_to_max_patches: invalid non-positive parameter");
    }
    if (img.rgb.size() != static_cast<size_t>(img.width) * img.height * 3) {
        throw std::runtime_error("downscale_image_to_max_patches: rgb buffer size does not match width x height x 3");
    }
    if (max_patches < merge_size * merge_size) {
        throw std::runtime_error("downscale_image_to_max_patches: max_patches is below one merged token (merge_size^2)");
    }
    if (compute_vision_grid(img.width, img.height, patch_size, merge_size).n_patches <= max_patches) return false;

    // n_patches is monotone in s (lround and ceil both are), so bisection converges on the largest valid scale;
    // per-axis ceil() jumps make a closed-form sqrt(max / n) estimate overshoot or leave a whole row of tokens unused.
    auto dims_at = [&](double s) {
        return std::pair<int, int>{std::max(1, static_cast<int>(std::lround(img.width * s))),
                                   std::max(1, static_cast<int>(std::lround(img.height * s)))};
    };
    auto fits = [&](const std::pair<int, int>& d) {
        return compute_vision_grid(d.first, d.second, patch_size, merge_size).n_patches <= max_patches;
    };
    double lo = 0.0, hi = 1.0;
    for (int it = 0; it < 48; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (fits(dims_at(mid))) lo = mid;
        else hi = mid;
    }
    std::pair<int, int> d = dims_at(lo);
    // 1x1 is always one merged token <= max_patches, so this terminates; it only fires if lo landed on a
    // rounding edge that does not fit.
    while (!fits(d)) {
        d.first = std::max(1, d.first - 1);
        d.second = std::max(1, d.second - 1);
    }
    d.first = std::min(d.first, img.width);
    d.second = std::min(d.second, img.height);

    img.rgb = resample_area(img.rgb, img.width, img.height, d.first, d.second);
    img.width = d.first;
    img.height = d.second;
    compute_image_hash(img);
    return true;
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
