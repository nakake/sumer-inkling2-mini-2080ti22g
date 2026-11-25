#pragma once

#include "inkling/image_decode.hpp"
#include "test_exif_orientation.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace inkling {
namespace resize_test {

// Mirrors InklingVision::kMaxPatches and the Inkling 2 mmproj (patch 20, 2x2 merge) without loading the GPU model.
constexpr int kLimit = 8192;

inline DecodedImage make_image(int w, int h, uint8_t (*f)(int x, int y, int c)) {
    DecodedImage im;
    im.width = w;
    im.height = h;
    im.rgb.resize(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c) im.rgb[(static_cast<size_t>(y) * w + x) * 3 + c] = f(x, y, c);
    return im;
}

// Cheap non-constant content so the hash actually depends on the resampled pixels.
inline uint8_t gradient(int x, int y, int c) { return static_cast<uint8_t>((x * 7 + y * 13 + c * 61) & 0xFF); }

inline bool throws(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

} // namespace resize_test
} // namespace inkling

inline void test_image_resize(const std::function<void(bool, const std::string&)>& check) {
    using namespace inkling;
    using namespace inkling::resize_test;
    std::printf("[image downscale to max patches]\n");

    for (const auto& wh : std::vector<std::pair<int, int>>{{100, 80}, {1920, 1680}, {2560, 1280}, {1280, 2560}, {8000, 200}, {200, 8000}}) {
        DecodedImage im = make_image(wh.first, wh.second, gradient);
        im.hash0 = 0x1234;
        im.hash1 = 0x5678;
        const std::vector<uint8_t> before = im.rgb;
        const uint8_t* ptr = im.rgb.data();
        const std::string tag = std::to_string(wh.first) + "x" + std::to_string(wh.second);
        check(compute_vision_grid(wh.first, wh.second).n_patches <= kLimit, tag + " is within the patch limit");
        check(!downscale_image_to_max_patches(im, kLimit), tag + " fitting image is not resized");
        check(im.width == wh.first && im.height == wh.second && im.rgb == before && im.rgb.data() == ptr &&
                  im.hash0 == 0x1234 && im.hash1 == 0x5678,
              tag + " fitting image is untouched (pixels, buffer, hashes)");
    }
    // 1920x1680 is 48x42 tokens (8064 patches); 2560x1280 is the exact 64x32-token boundary.
    check(compute_vision_grid(2560, 1280).n_patches == kLimit && compute_vision_grid(1280, 2560).n_patches == kLimit,
          "2560x1280 and 1280x2560 sit exactly on the limit");
    {
        DecodedImage im = make_image(2561, 1280, gradient);
        check(downscale_image_to_max_patches(im, kLimit) && compute_vision_grid(im.width, im.height).n_patches <= kLimit,
              "one pixel past the boundary is resized back under the limit");
    }

    for (const auto& wh : std::vector<std::pair<int, int>>{
             {3840, 2160}, {2160, 3840}, {4032, 3024}, {8192, 1024}, {1024, 8192}, {8192, 400}, {400, 8192}}) {
        const int w = wh.first, h = wh.second;
        const std::string tag = std::to_string(w) + "x" + std::to_string(h);
        check(compute_vision_grid(w, h).n_patches > kLimit, tag + " starts over the patch limit");
        DecodedImage a = make_image(w, h, gradient);
        DecodedImage b = a;
        const bool ra = downscale_image_to_max_patches(a, kLimit);
        const bool rb = downscale_image_to_max_patches(b, kLimit);
        const VisionGrid g = compute_vision_grid(a.width, a.height);
        std::printf("  %s -> %dx%d (%d patches)\n", tag.c_str(), a.width, a.height, g.n_patches);
        check(ra && rb, tag + " oversized image is resized");
        check(a.width <= w && a.height <= h && a.width >= 1 && a.height >= 1, tag + " never upscales");
        check(a.rgb.size() == static_cast<size_t>(a.width) * a.height * 3, tag + " buffer matches new size");
        check(g.n_patches <= kLimit, tag + " fits the patch limit");
        check(g.n_patches >= kLimit * 85 / 100, tag + " uses most of the patch budget");
        // One more pixel on either axis at the same aspect must not still fit, otherwise the search undershot.
        const double s_next = static_cast<double>(a.width + 1) / w;
        const int nw = std::max(1, static_cast<int>(std::lround(w * s_next)));
        const int nh = std::max(1, static_cast<int>(std::lround(h * s_next)));
        check(nw > w || nh > h || compute_vision_grid(nw, nh).n_patches > kLimit || (nw == a.width && nh == a.height),
              tag + " picks the largest fitting scale");
        const double ar0 = static_cast<double>(w) / h;
        const double ar1 = static_cast<double>(a.width) / a.height;
        check(std::fabs(ar1 - ar0) / ar0 < 0.01, tag + " preserves aspect ratio");
        check((w > h) == (a.width > a.height), tag + " keeps orientation");
        check(a.width == b.width && a.height == b.height && a.rgb == b.rgb && a.hash0 == b.hash0 &&
                  a.hash1 == b.hash1,
              tag + " resize and hash are deterministic");
        check(a.hash0 != 0 || a.hash1 != 0, tag + " hash recomputed");
    }
    {
        // Same pixels resized to different sizes must not collide in the vision cache.
        DecodedImage a = make_image(3840, 2160, gradient);
        DecodedImage b = a;
        downscale_image_to_max_patches(a, kLimit);
        downscale_image_to_max_patches(b, kLimit / 2);
        check(a.hash0 != b.hash0 && a.hash1 != b.hash1, "different targets produce different hashes");
    }

    // Area-filter exactness with patch_size 1 / merge 1, so max_patches is the output pixel budget.
    {
        DecodedImage im = make_image(97, 61, [](int, int, int c) { return static_cast<uint8_t>(c == 0 ? 10 : c == 1 ? 200 : 77); });
        check(downscale_image_to_max_patches(im, 1000, 1, 1), "solid color resized");
        bool ok = im.width * im.height <= 1000 && im.width < 97;
        for (size_t i = 0; i < im.rgb.size(); ++i) ok = ok && im.rgb[i] == (i % 3 == 0 ? 10 : i % 3 == 1 ? 200 : 77);
        check(ok, "solid color stays exact at a non-integer ratio");
    }
    {
        DecodedImage im = make_image(64, 64, [](int x, int y, int) { return static_cast<uint8_t>(((x + y) & 1) ? 255 : 0); });
        check(downscale_image_to_max_patches(im, 1024, 1, 1) && im.width == 32 && im.height == 32,
              "checkerboard downsampled 2x to 32x32");
        bool ok = true;
        for (uint8_t v : im.rgb) ok = ok && v == 128; // 127.5 rounds half away from zero
        check(ok, "1px checkerboard averages to the exact midpoint");
    }
    {
        DecodedImage im = make_image(3, 1, [](int x, int, int) { return static_cast<uint8_t>(x * 90); });
        check(downscale_image_to_max_patches(im, 2, 1, 1) && im.width == 2 && im.height == 1, "3x1 -> 2x1");
        // dst0 = (0*1 + 90*0.5) / 1.5, dst1 = (90*0.5 + 180*1) / 1.5: fractional overlap is integrated.
        check(im.rgb.size() == 6 && im.rgb[0] == 30 && im.rgb[3] == 150, "fractional pixel overlap is area-weighted");
    }
    {
        auto quad = [](int x, int y, int c) -> uint8_t {
            static const uint8_t col[4][3] = {{255, 0, 0}, {0, 255, 0}, {0, 0, 255}, {255, 255, 0}};
            return col[(y >= 40 ? 2 : 0) + (x >= 40 ? 1 : 0)][c];
        };
        DecodedImage im = make_image(80, 80, quad);
        check(downscale_image_to_max_patches(im, 400, 1, 1) && im.width == 20 && im.height == 20, "quadrants 80 -> 20");
        bool ok = true;
        for (int y = 0; y < 20; ++y)
            for (int x = 0; x < 20; ++x)
                for (int c = 0; c < 3; ++c)
                    ok = ok && im.rgb[(static_cast<size_t>(y) * 20 + x) * 3 + c] == quad(x * 4, y * 4, c);
        check(ok, "quadrant layout and colors preserved");
    }

    {
        // EXIF 6 turns the 32x16 test JPEG into 16x32; resizing afterwards must keep it portrait.
        const auto jpg = exif_test::splice(exif_test::base_jpeg(), 20, exif_test::exif_app1(false, 6));
        DecodedImage im = decode_image_bytes(jpg.data(), jpg.size());
        check(im.width == 16 && im.height == 32, "EXIF 6 decodes to portrait 16x32");
        const uint64_t h0 = im.hash0;
        check(downscale_image_to_max_patches(im, 8, 4, 2), "rotated image resized with a small budget");
        check(im.height > im.width && compute_vision_grid(im.width, im.height, 4, 2).n_patches <= 8,
              "rotation composes with resize (still portrait, within budget)");
        check(im.hash0 != h0, "hash follows the resized rotated pixels");
    }

    {
        DecodedImage im = make_image(10, 10, gradient);
        check(throws([&] { downscale_image_to_max_patches(im, 3, 20, 2); }), "max_patches < merge^2 throws");
        check(throws([&] { downscale_image_to_max_patches(im, 8192, 0, 2); }), "patch_size 0 throws");
        check(throws([&] { downscale_image_to_max_patches(im, 8192, 20, 0); }), "merge_size 0 throws");
        DecodedImage bad = im;
        bad.rgb.pop_back();
        check(throws([&] { downscale_image_to_max_patches(bad, 8192); }), "mismatched buffer throws");
        DecodedImage empty;
        check(throws([&] { downscale_image_to_max_patches(empty, 8192); }), "0x0 image throws");
        check(!downscale_image_to_max_patches(im, 4, 20, 2), "max_patches == merge^2 is accepted");
    }
}
