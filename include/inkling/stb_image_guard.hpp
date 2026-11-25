#pragma once

#include <cstddef>
#include <functional>

namespace inkling {

// stb_image checks its decoder invariants with assert(), which aborts the whole server when a client sends an image
// that breaks one. stb_image_impl.cpp routes those checks here instead: a failed check throws std::runtime_error.
[[noreturn]] void stbi_check_failed(const char* expr);

// Runs `decode` (stb_image calls) with every block stb allocates on this thread recorded. stb is C and frees its
// blocks only on its own return paths, so when `decode` throws, the blocks it had not freed yet are freed here
// before the exception propagates. Blocks still allocated after a normal return (the decoded image) are the
// caller's, as before.
void run_stbi_call(const std::function<void()>& decode);

// stb_image's allocator (STBI_MALLOC / STBI_REALLOC / STBI_FREE): malloc / realloc / free plus the recording above.
// The attributes tell the compiler what it knows of malloc / realloc: without `malloc` it must assume a fresh
// block may alias the decoder's state, and the BMP loader reloads its read pointer after every pixel store
// (about 7% slower decodes).
[[gnu::malloc, gnu::alloc_size(1)]] void* stbi_tracked_malloc(size_t n);
[[gnu::alloc_size(2)]] void* stbi_tracked_realloc(void* p, size_t n);
void stbi_tracked_free(void* p);

} // namespace inkling
