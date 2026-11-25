#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace inkling {

constexpr int kMaxImageDim = 8192;
constexpr int64_t kMaxImagePixels = 16LL * 1024 * 1024;
constexpr size_t kMaxImageBytes = 32ULL * 1024 * 1024;
constexpr size_t kMaxImagesPerRequest = 16;

// RGB image already composited onto Inkling 2's 8x8 checkerboard (204 / 153) when alpha is present.
struct DecodedImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb; // [height, width, 3]
    uint64_t hash0 = 0;
    uint64_t hash1 = 0;
};

struct VisionGrid {
    int rows = 0;      // output token grid height
    int cols = 0;      // output token grid width
    int n_tokens = 0;  // rows * cols (LM vision tokens)
    int hp = 0;        // native patch grid height (rows * merge_size)
    int wp = 0;        // native patch grid width (cols * merge_size)
    int n_patches = 0; // hp * wp
};

// Strict RFC 4648 base64 decoder (ignores ASCII whitespace). Throws std::runtime_error on malformed input
// or when decoded output would exceed max_bytes.
std::vector<uint8_t> decode_base64(const std::string& b64, size_t max_bytes = kMaxImageBytes);

// Parses `data:image/...;base64,...` (or `data:application/octet-stream;base64,...`). Rejects non-data URIs,
// unsupported encodings, empty payloads, and oversized payloads.
std::vector<uint8_t> parse_image_data_uri(const std::string& uri, size_t max_bytes = kMaxImageBytes);

// Decodes PNG, JPEG, BMP, GIF, TGA, PNM (via stb_image) or WebP (via optional libwebp.so.7 dlopen) from memory,
// checks image dimensions before full pixel allocation, and composites RGBA onto Inkling 2's 8x8 checkerboard.
// JPEG EXIF Orientation (2..8) is applied after compositing (width/height swap for 5..8), and hash0/hash1
// are computed on the oriented pixels, so caches key on what the encoder actually sees.
DecodedImage decode_image_bytes(const uint8_t* data, size_t size);

// Returns the IFD0 Orientation tag (1..8) of a JPEG's APP1 "Exif" segment. Returns 1 for non-JPEG input,
// a missing tag, or any malformed / truncated header; never throws and never reads out of bounds.
// Decoding maps src(x, y) of the stored W x H image to:
//   2: dst(W-1-x, y)  3: dst(W-1-x, H-1-y)  4: dst(x, H-1-y)          (W x H)
//   5: dst(y, x)      6: dst(H-1-y, x)      7: dst(H-1-y, W-1-x)  8: dst(y, W-1-x)  (H x W)
int parse_jpeg_exif_orientation(const uint8_t* data, size_t size);

// Reads an image file from disk (up to kMaxImageBytes) and decodes it via decode_image_bytes().
DecodedImage load_image_file(const std::string& path);

VisionGrid compute_vision_grid(int width, int height, int patch_size = 20, int merge_size = 2);

// Shrinks img in place to the largest aspect-preserving size whose ViT grid fits max_patches, using an exact
// area-average (box) filter, and recomputes hash0/hash1. Returns false without touching img when it already fits.
// Throws std::runtime_error on a non-positive size/patch/merge, an rgb buffer that is not width*height*3, or
// max_patches < merge_size^2 (no image could fit).
bool downscale_image_to_max_patches(DecodedImage& img, int max_patches, int patch_size = 20, int merge_size = 2);

// Implements Inkling2ImageProcessor preprocessing on the decoded RGB image:
//   - Pads right and bottom to (hp * patch_size, wp * patch_size) with -1.0 on the [0, 255] scale
//   - Rescales by 1/255 and normalizes (x - mean[c]) / std[c]
//   - Packs raster-ordered patches [hp * wp, 3, patch_size, patch_size] (CHW per patch) as IEEE FP16
std::vector<uint16_t> extract_vision_patches_f16(const DecodedImage& img,
                                                 int patch_size,
                                                 int merge_size,
                                                 const float mean[3],
                                                 const float std[3]);

} // namespace inkling
