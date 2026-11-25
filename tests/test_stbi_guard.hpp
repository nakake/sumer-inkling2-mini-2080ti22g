#pragma once

#include "inkling/stb_image_guard.hpp"

#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>

namespace inkling {

// No real image is known to trip one of stb_image's checks, so this drives the guard the way a failing STBI_ASSERT
// would: blocks allocated through stb's allocator and still held when the check throws must be freed (the
// INKLING_SANITIZE build's LeakSanitizer reports any block left behind, AddressSanitizer one freed twice), and the
// block a normal call leaves behind (the decoded image) must stay the caller's.
inline void test_stbi_guard(const std::function<void(bool, const std::string&)>& check) {
    std::printf("[stb_image check failures]\n");
    std::string what;
    try {
        run_stbi_call([] {
            stbi_tracked_malloc(1000);
            stbi_tracked_realloc(stbi_tracked_malloc(64), 1 << 20);
            stbi_tracked_free(stbi_tracked_malloc(32));
            stbi_check_failed("img_n == 3");
        });
    } catch (const std::runtime_error& e) {
        what = e.what();
    }
    check(what == "failed to decode image: stb_image check failed: img_n == 3",
          "a failed stb_image check throws a decode error instead of aborting");

    unsigned char* kept = nullptr;
    run_stbi_call([&] { kept = static_cast<unsigned char*>(stbi_tracked_malloc(256)); });
    if (kept) std::memset(kept, 7, 256);
    check(kept != nullptr && kept[255] == 7, "the block a normal stb_image call returns stays the caller's");
    stbi_tracked_free(kept);
}

} // namespace inkling
