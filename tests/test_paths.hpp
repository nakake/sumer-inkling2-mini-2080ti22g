#pragma once
// Model files the tests load: the first set environment variable wins, otherwise the file in the
// INKLING_TEST_MODEL_DIR directory baked in by CMake (-DINKLING_TEST_MODEL_DIR=..., default ~/models/Inkling-2-Mini).
// Callers check test_file_exists() and print SKIP, so a machine without the models still runs everything else.

#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <string>

#ifndef INKLING_TEST_MODEL_DIR
#error "INKLING_TEST_MODEL_DIR must be defined by CMake (see CMakeLists.txt)"
#endif

namespace inkling_test {

inline std::string resolve_test_file(std::initializer_list<const char*> env_names, const char* default_file) {
    for (const char* name : env_names) {
        const char* v = std::getenv(name);
        if (v && *v) return v;
    }
    return std::string(INKLING_TEST_MODEL_DIR) + "/" + default_file;
}

inline std::string test_model_path() {
    return resolve_test_file({"INKLING_TEST_MODEL", "INKLING_MODEL"}, "Inkling-2-Mini-UD-Q4_K_XL.gguf");
}

inline std::string test_draft_path() {
    return resolve_test_file({"INKLING_TEST_DRAFT"}, "dspark-Inkling-2-Mini-Q8_0.gguf");
}

inline std::string test_dflash2_path() {
    return resolve_test_file({"INKLING_TEST_DFLASH2"}, "dflash2-Inkling-2-Mini-Q8_0.gguf");
}

inline std::string test_mmproj_path() {
    return resolve_test_file({"INKLING_TEST_MMPROJ"}, "mmproj-F16.gguf");
}

inline bool test_file_exists(const std::string& path) { return std::ifstream(path).good(); }

} // namespace inkling_test
