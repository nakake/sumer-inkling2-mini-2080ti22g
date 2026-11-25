#include "inkling/stb_image_guard.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace inkling {
namespace {

// Blocks stb allocated during this thread's run_stbi_call (nullptr outside one). Connection threads decode
// concurrently, so each records its own.
thread_local std::vector<void*>* t_blocks = nullptr;

void record(void* p) {
    try {
        t_blocks->push_back(p);
    } catch (...) {
        std::free(p);
        throw;
    }
}

} // namespace

void stbi_check_failed(const char* expr) {
    throw std::runtime_error(std::string("failed to decode image: stb_image check failed: ") + expr);
}

void run_stbi_call(const std::function<void()>& decode) {
    std::vector<void*> blocks;
    std::vector<void*>* const outer = t_blocks;
    t_blocks = &blocks;
    try {
        decode();
    } catch (...) {
        t_blocks = outer;
        for (void* p : blocks) std::free(p);
        throw;
    }
    t_blocks = outer;
}

void* stbi_tracked_malloc(size_t n) {
    void* p = std::malloc(n);
    if (p && t_blocks) record(p);
    return p;
}

void* stbi_tracked_realloc(void* p, size_t n) {
    void* q = std::realloc(p, n);
    if (q && t_blocks) {
        const auto it = std::find(t_blocks->begin(), t_blocks->end(), p);
        if (it != t_blocks->end()) {
            *it = q;
        } else {
            record(q);
        }
    }
    return q;
}

void stbi_tracked_free(void* p) {
    if (p && t_blocks) {
        const auto it = std::find(t_blocks->begin(), t_blocks->end(), p);
        if (it != t_blocks->end()) {
            *it = t_blocks->back();
            t_blocks->pop_back();
        }
    }
    std::free(p);
}

} // namespace inkling

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_PIC
#define STBI_NO_PSD
#define STBI_ASSERT(x) ((x) ? (void)0 : inkling::stbi_check_failed(#x))
#define STBI_MALLOC(sz) inkling::stbi_tracked_malloc(sz)
#define STBI_REALLOC(p, newsz) inkling::stbi_tracked_realloc(p, newsz)
#define STBI_FREE(p) inkling::stbi_tracked_free(p)

#include "stb_image.h"

#pragma GCC diagnostic pop
