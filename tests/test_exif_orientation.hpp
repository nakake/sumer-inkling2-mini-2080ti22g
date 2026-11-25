#pragma once

#include "inkling/image_decode.hpp"

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace inkling {
namespace exif_test {

// 32x16 baseline JPEG (Pillow q=95, 4:4:4, starts with an APP0 JFIF segment). 8x8 blocks: top-left red,
// top-right green, bottom-left blue, bottom-right yellow, the rest gray, so every orientation yields a
// unique corner arrangement.
inline const std::vector<uint8_t>& base_jpeg() {
    static const std::vector<uint8_t> j = {
    0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
    0x00, 0x01, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x02, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02,
    0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x04, 0x03, 0x02, 0x02, 0x02, 0x02, 0x05, 0x04,
    0x04, 0x03, 0x04, 0x06, 0x05, 0x06, 0x06, 0x06, 0x05, 0x06, 0x06, 0x06, 0x07, 0x09, 0x08, 0x06,
    0x07, 0x09, 0x07, 0x06, 0x06, 0x08, 0x0B, 0x08, 0x09, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x06, 0x08,
    0x0B, 0x0C, 0x0B, 0x0A, 0x0C, 0x09, 0x0A, 0x0A, 0x0A, 0xFF, 0xDB, 0x00, 0x43, 0x01, 0x02, 0x02,
    0x02, 0x02, 0x02, 0x02, 0x05, 0x03, 0x03, 0x05, 0x0A, 0x07, 0x06, 0x07, 0x0A, 0x0A, 0x0A, 0x0A,
    0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
    0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A,
    0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0x0A, 0xFF, 0xC0,
    0x00, 0x11, 0x08, 0x00, 0x10, 0x00, 0x20, 0x03, 0x01, 0x11, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11,
    0x01, 0xFF, 0xC4, 0x00, 0x1F, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09,
    0x0A, 0x0B, 0xFF, 0xC4, 0x00, 0xB5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05,
    0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7D, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21,
    0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23,
    0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17,
    0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A,
    0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A,
    0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A,
    0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
    0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7,
    0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5,
    0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1,
    0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA, 0xFF, 0xC4, 0x00, 0x1F, 0x01, 0x00, 0x03,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
    0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0xFF, 0xC4, 0x00, 0xB5, 0x11, 0x00,
    0x02, 0x01, 0x02, 0x04, 0x04, 0x03, 0x04, 0x07, 0x05, 0x04, 0x04, 0x00, 0x01, 0x02, 0x77, 0x00,
    0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13,
    0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0, 0x15,
    0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26, 0x27,
    0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88,
    0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6,
    0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4,
    0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9,
    0xFA, 0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3F, 0x00, 0xF8,
    0xBE, 0xBF, 0x94, 0xCF, 0xF7, 0xF0, 0xFB, 0x42, 0xBF, 0xAB, 0x0F, 0xF0, 0x0C, 0x28, 0x03, 0xD6,
    0x2B, 0xFC, 0xAF, 0x3F, 0xC5, 0x33, 0xF0, 0x6E, 0xBF, 0xED, 0x30, 0xFF, 0x00, 0x56, 0x0F, 0xD8,
    0xCA, 0xFF, 0x00, 0x00, 0xCF, 0xD5, 0x02, 0x80, 0x3F, 0x62, 0x2B, 0xFE, 0x7F, 0xCF, 0xD5, 0x0F,
    0xFF, 0xD9,
    };
    return j;
}

// TIFF block with one IFD0 entry. `value_at_lsb` places a big-endian SHORT in bytes 10..11 (the wrong spot)
// to catch readers that take the low half of a u32.
inline std::vector<uint8_t> make_tiff(bool be, uint16_t tag, uint16_t type, uint32_t count, uint16_t value,
                                      uint32_t ifd_off = 8, uint16_t n_entries = 1) {
    std::vector<uint8_t> t;
    auto u16 = [&](uint16_t v) {
        if (be) { t.push_back(uint8_t(v >> 8)); t.push_back(uint8_t(v)); }
        else { t.push_back(uint8_t(v)); t.push_back(uint8_t(v >> 8)); }
    };
    auto u32 = [&](uint32_t v) {
        if (be) { for (int s = 24; s >= 0; s -= 8) t.push_back(uint8_t(v >> s)); }
        else { for (int s = 0; s < 32; s += 8) t.push_back(uint8_t(v >> s)); }
    };
    t.push_back(be ? 'M' : 'I');
    t.push_back(be ? 'M' : 'I');
    u16(42);
    u32(ifd_off);
    u16(n_entries);
    u16(tag);
    u16(type);
    u32(count);
    u16(value);
    u16(0);
    u32(0); // next IFD
    return t;
}

inline std::vector<uint8_t> make_app1(const std::vector<uint8_t>& payload) {
    const size_t len = payload.size() + 2;
    std::vector<uint8_t> s = {0xFF, 0xE1, uint8_t(len >> 8), uint8_t(len)};
    s.insert(s.end(), payload.begin(), payload.end());
    return s;
}

inline std::vector<uint8_t> exif_payload(const std::vector<uint8_t>& tiff) {
    std::vector<uint8_t> p = {'E', 'x', 'i', 'f', 0, 0};
    p.insert(p.end(), tiff.begin(), tiff.end());
    return p;
}

inline std::vector<uint8_t> exif_app1(bool be, int orientation) {
    return make_app1(exif_payload(make_tiff(be, 0x0112, 3, 1, uint16_t(orientation))));
}

// Inserts segments into a JPEG at `at` (2 = right after SOI, 20 = after the 18-byte JFIF APP0).
inline std::vector<uint8_t> splice(const std::vector<uint8_t>& jpeg, size_t at, const std::vector<uint8_t>& seg) {
    std::vector<uint8_t> out(jpeg.begin(), jpeg.begin() + at);
    out.insert(out.end(), seg.begin(), seg.end());
    out.insert(out.end(), jpeg.begin() + at, jpeg.end());
    return out;
}

inline int parse(const std::vector<uint8_t>& v) { return parse_jpeg_exif_orientation(v.data(), v.size()); }

} // namespace exif_test

inline void test_exif_orientation(const std::function<void(bool, const std::string&)>& check) {
    using namespace exif_test;
    const std::vector<uint8_t> soi = {0xFF, 0xD8};
    const std::vector<uint8_t> sos_tail = {0xFF, 0xDA, 0x00, 0x02, 0xFF, 0xD9};
    auto hdr = [&](const std::vector<std::vector<uint8_t>>& segs) {
        std::vector<uint8_t> v = soi;
        for (const auto& s : segs) v.insert(v.end(), s.begin(), s.end());
        v.insert(v.end(), sos_tail.begin(), sos_tail.end());
        return v;
    };
    const std::vector<uint8_t> app0 = {0xFF, 0xE0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0};
    const std::string xmp_ns = "http://ns.adobe.com/xap/1.0/";
    std::vector<uint8_t> xmp_payload(xmp_ns.begin(), xmp_ns.end());
    xmp_payload.push_back(0);
    const std::vector<uint8_t> xmp = make_app1(xmp_payload);

    // Parser: every orientation in both byte orders, behind APP0 + XMP.
    bool all_ii = true, all_mm = true, all_after = true;
    for (int o = 1; o <= 8; ++o) {
        all_ii &= parse(hdr({exif_app1(false, o)})) == o;
        all_mm &= parse(hdr({exif_app1(true, o)})) == o;
        all_after &= parse(hdr({app0, xmp, exif_app1(o % 2 == 0, o)})) == o;
    }
    check(all_ii, "exif: II orientations 1..8");
    check(all_mm, "exif: MM orientations 1..8");
    check(all_after, "exif: found after APP0 (JFIF) and a non-Exif APP1 (XMP)");
    {
        std::vector<uint8_t> v = soi;
        v.push_back(0xFF);
        v.push_back(0xFF);
        const auto a = exif_app1(true, 6);
        v.insert(v.end(), a.begin(), a.end());
        check(parse(v) == 6, "exif: 0xFF fill bytes before the marker");
    }
    {
        const std::vector<uint8_t> rst = {0xFF, 0xD0, 0xFF, 0x01};
        check(parse(hdr({rst, exif_app1(false, 3)})) == 3, "exif: standalone RSTn / TEM markers have no length");
    }
    check(parse(hdr({app0})) == 1, "exif: JPEG without EXIF -> 1");
    check(parse(hdr({app0, sos_tail, exif_app1(false, 6)})) == 1, "exif: APP1 after SOS is not scanned");
    check(parse_jpeg_exif_orientation(nullptr, 100) == 1, "exif: null -> 1");
    check(parse(std::vector<uint8_t>{}) == 1 && parse(std::vector<uint8_t>{0xFF}) == 1, "exif: empty / 1 byte -> 1");
    const std::vector<uint8_t> png_sig = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    const std::vector<uint8_t> webp = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'E', 'B', 'P'};
    check(parse(png_sig) == 1 && parse(webp) == 1, "exif: PNG / WebP -> 1");

    // Adversarial / malformed headers.
    {
        auto full = hdr({exif_app1(false, 6)});
        bool ok = true;
        for (size_t n = 0; n < 2 + 4 + 6 + 26; ++n) ok &= parse(std::vector<uint8_t>(full.begin(), full.begin() + n)) == 1;
        check(ok, "exif: every truncation of the APP1 -> 1");
    }
    check(parse(std::vector<uint8_t>{0xFF, 0xD8, 0xFF, 0xE1, 0x00, 0x01}) == 1, "exif: seg_len < 2 -> 1");
    check(parse(std::vector<uint8_t>{0xFF, 0xD8, 0xFF, 0xE1, 0xFF, 0xFF, 'E', 'x'}) == 1, "exif: seg_len past end -> 1");
    check(parse(std::vector<uint8_t>{0xFF, 0xD8, 0xFF, 0x00, 0xFF, 0xE1}) == 1, "exif: 0x00 marker stops");
    check(parse(std::vector<uint8_t>{0xFF, 0xD8, 0x12, 0x34}) == 1, "exif: non-0xFF byte where a marker belongs");
    check(parse(std::vector<uint8_t>{0xFF, 0xD8, 0xFF, 0xFF, 0xFF}) == 1, "exif: trailing fill bytes only");
    {
        auto t = make_tiff(false, 0x0112, 3, 1, 6);
        t[2] = 43;
        check(parse(hdr({make_app1(exif_payload(t))})) == 1, "exif: bad TIFF magic -> 1");
        auto u = make_tiff(false, 0x0112, 3, 1, 6);
        u[0] = 'I';
        u[1] = 'M';
        check(parse(hdr({make_app1(exif_payload(u))})) == 1, "exif: bad byte order -> 1");
    }
    check(parse(hdr({make_app1(exif_payload(make_tiff(false, 0x0112, 3, 1, 6, 0xFFFFFFF0u)))})) == 1,
          "exif: IFD offset near UINT32_MAX -> 1");
    check(parse(hdr({make_app1(exif_payload(make_tiff(true, 0x0112, 3, 1, 6, 25)))})) == 1,
          "exif: IFD offset leaves < 2 bytes -> 1");
    check(parse(hdr({make_app1(exif_payload(make_tiff(false, 0x0112, 3, 1, 6, 8, 0xFFFF)))})) == 6,
          "exif: huge entry count is clamped to the bytes present");
    check(parse(hdr({make_app1(exif_payload(make_tiff(false, 0x0100, 3, 1, 6, 8, 0xFFFF)))})) == 1,
          "exif: huge entry count without Orientation -> 1");
    check(parse(hdr({make_app1(exif_payload(make_tiff(false, 0x0112, 4, 1, 6)))})) == 1, "exif: LONG type -> 1");
    check(parse(hdr({make_app1(exif_payload(make_tiff(true, 0x0112, 3, 2, 6)))})) == 1, "exif: count 2 -> 1");
    bool range_ok = true;
    for (uint16_t bad : {uint16_t(0), uint16_t(9), uint16_t(65535)}) {
        range_ok &= parse(hdr({make_app1(exif_payload(make_tiff(false, 0x0112, 3, 1, bad)))})) == 1;
        range_ok &= parse(hdr({make_app1(exif_payload(make_tiff(true, 0x0112, 3, 1, bad)))})) == 1;
    }
    check(range_ok, "exif: values 0 / 9 / 65535 -> 1");
    {
        // MM SHORT 6 stored in the wrong half (bytes 10..11) must not be read as 6.
        auto t = make_tiff(true, 0x0112, 3, 1, 0);
        t[10 + 8] = 0;
        t[10 + 9] = 0;
        t[10 + 11] = 6;
        check(parse(hdr({make_app1(exif_payload(t))})) == 1, "exif: MM inline SHORT read from bytes 8..9");
    }
    {
        // Exif APP1 with a short payload (< 6 bytes after the header) is skipped like any other APP1.
        const std::vector<uint8_t> tiny = make_app1({'E', 'x', 'i'});
        check(parse(hdr({tiny, exif_app1(false, 8)})) == 8, "exif: APP1 shorter than 'Exif\\0\\0' is skipped");
    }

    // End-to-end decode on a real baseline JPEG.
    const auto& jpg = base_jpeg();
    const DecodedImage plain = decode_image_bytes(jpg.data(), jpg.size());
    check(plain.width == 32 && plain.height == 16, "exif e2e: base JPEG decodes 32x16");

    struct Rgb { int r, g, b; };
    const Rgb R{255, 0, 0}, G{0, 255, 0}, B{0, 0, 255}, Y{255, 255, 0};
    auto near = [](const DecodedImage& im, int x, int y, Rgb c) {
        const size_t i = (static_cast<size_t>(y) * im.width + x) * 3;
        return std::abs(im.rgb[i] - c.r) <= 24 && std::abs(im.rgb[i + 1] - c.g) <= 24 &&
               std::abs(im.rgb[i + 2] - c.b) <= 24;
    };
    // Expected {top-left, top-right, bottom-left, bottom-right} after correction.
    const Rgb want[9][4] = {
        {}, {R, G, B, Y}, {G, R, Y, B}, {Y, B, G, R}, {B, Y, R, G},
        {R, B, G, Y}, {B, R, Y, G}, {Y, G, B, R}, {G, Y, R, B},
    };
    for (int be = 0; be <= 1; ++be) {
        for (int o = 1; o <= 8; ++o) {
            const auto v = splice(jpg, 20, exif_app1(be == 1, o));
            const DecodedImage im = decode_image_bytes(v.data(), v.size());
            const int ew = o >= 5 ? 16 : 32, eh = o >= 5 ? 32 : 16;
            const std::string tag = std::string("exif e2e ") + (be ? "MM" : "II") + " o=" + std::to_string(o);
            check(im.width == ew && im.height == eh && im.rgb.size() == size_t(ew) * eh * 3, tag + ": dimensions");
            check(near(im, 0, 0, want[o][0]) && near(im, ew - 1, 0, want[o][1]) &&
                      near(im, 0, eh - 1, want[o][2]) && near(im, ew - 1, eh - 1, want[o][3]),
                  tag + ": corner colors");
        }
    }
    {
        const auto v1 = splice(jpg, 2, exif_app1(false, 1));
        const auto v6 = splice(jpg, 2, exif_app1(false, 6));
        const auto v6mm = splice(jpg, 20, exif_app1(true, 6));
        const DecodedImage i1 = decode_image_bytes(v1.data(), v1.size());
        const DecodedImage i6 = decode_image_bytes(v6.data(), v6.size());
        const DecodedImage i6mm = decode_image_bytes(v6mm.data(), v6mm.size());
        check(i1.hash0 != i6.hash0 && i1.hash1 != i6.hash1, "exif e2e: hash differs for orientation 1 vs 6");
        check(i1.hash0 == plain.hash0 && i1.hash1 == plain.hash1 && i1.rgb == plain.rgb,
              "exif e2e: explicit orientation 1 == no EXIF (pixels and hash)");
        check(i6.rgb == i6mm.rgb && i6.hash0 == i6mm.hash0 && i6.hash1 == i6mm.hash1,
              "exif e2e: same oriented pixels -> same hash (II vs MM, different bitstreams)");
        // Exact pixel moves, not just corners: o=2 mirrors the decoded image, o=3 is o=2 flipped vertically.
        const auto v2 = splice(jpg, 2, exif_app1(false, 2));
        const auto v3 = splice(jpg, 2, exif_app1(false, 3));
        const DecodedImage i2 = decode_image_bytes(v2.data(), v2.size());
        const DecodedImage i3 = decode_image_bytes(v3.data(), v3.size());
        bool exact = true;
        for (int y = 0; y < 16; ++y)
            for (int x = 0; x < 32; ++x)
                for (int c = 0; c < 3; ++c)
                    exact &= i3.rgb[(size_t(y) * 32 + x) * 3 + c] == i2.rgb[(size_t(15 - y) * 32 + x) * 3 + c] &&
                             i2.rgb[(size_t(y) * 32 + x) * 3 + c] == plain.rgb[(size_t(y) * 32 + 31 - x) * 3 + c];
        check(exact, "exif e2e: o=2 is an exact mirror and o=3 an exact vertical flip of o=2");
    }
    {
        auto t = make_tiff(false, 0x0112, 3, 1, 6, 0x7FFFFFFFu);
        const auto v = splice(jpg, 2, make_app1(exif_payload(t)));
        bool ok = false;
        try {
            const DecodedImage im = decode_image_bytes(v.data(), v.size());
            ok = im.width == 32 && im.height == 16 && im.rgb == plain.rgb;
        } catch (const std::exception&) {
            ok = false;
        }
        check(ok, "exif e2e: corrupted EXIF still decodes as orientation 1");
    }
}

} // namespace inkling
