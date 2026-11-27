cmake_minimum_required(VERSION 3.22)
project(sumer_inkling2_mini_2080ti22g VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "75;89")
endif()

find_package(CUDAToolkit REQUIRED)

# An empty build type compiles without optimization; Release (-O3) is what every benchmark in README measured.
get_property(INKLING_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT INKLING_MULTI_CONFIG AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Debug, Release, RelWithDebInfo or MinSizeRel" FORCE)
endif()

option(INKLING_SANITIZE "Instrument host C++ with AddressSanitizer and UndefinedBehaviorSanitizer (not CUDA)" OFF)

add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wno-unused-parameter>
)
if(INKLING_SANITIZE)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined>
                        $<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>)
    # Every executable links the instrumented inkling_base, so all of them need the sanitizer runtimes.
    add_link_options(-fsanitize=address,undefined)
endif()

set(INKLING_BASE_SOURCES
    src/gguf.cpp
    src/config.cpp
    src/tokenizer.cpp
    src/weights.cpp
    src/engine.cpp
    src/dspark.cpp
    src/dflash2.cpp
    src/draft_weights.cpp
    src/sampling.cpp
    src/server.cpp
    src/server_batch.cpp
    src/server_common.cpp
    src/server_generator.cpp
    src/server_http.cpp
    src/json.cpp
    src/json_grammar.cpp
    src/openai_api.cpp
    src/logprobs.cpp
    src/stb_image_impl.cpp
    src/image_decode.cpp
    src/image_fetch.cpp
    src/vision.cpp
    src/kernels/repack.cu
    src/kernels/gemv_quant.cu
    src/kernels/gemm_prefill.cu
    src/kernels/inkling_ops.cu
    src/kernels/sampler.cu
    src/kernels/spec_verify.cu
    src/kernels/flash_attn.cu
    src/kernels/moe.cu
    src/kernels/moe_prefill.cu
    src/kernels/dspark_kernels.cu
    src/kernels/dflash2_kernels.cu
    src/kernels/vision_kernels.cu
)

add_library(inkling_base STATIC ${INKLING_BASE_SOURCES})
target_include_directories(inkling_base PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
target_link_libraries(inkling_base PUBLIC CUDA::cudart CUDA::cublas pthread ${CMAKE_DL_LIBS})

# https:// image URLs (--allow-image-urls) need TLS; without OpenSSL only http:// can be fetched.
find_package(OpenSSL)
if(OPENSSL_FOUND)
    target_link_libraries(inkling_base PUBLIC OpenSSL::SSL OpenSSL::Crypto)
    target_compile_definitions(inkling_base PRIVATE INKLING_HAVE_OPENSSL=1)
else()
    message(WARNING "OpenSSL not found: https:// image URLs will be rejected")
endif()

add_executable(test_kernels tests/test_kernels.cu)
target_link_libraries(test_kernels PRIVATE inkling_base)

add_executable(test_server_api tests/test_server_api.cpp)
target_link_libraries(test_server_api PRIVATE inkling_base)

# Fallback for tests/test_paths.hpp when no INKLING_TEST_* / INKLING_MODEL variable is set; model-backed tests SKIP
# when the file is missing.
set(INKLING_TEST_MODEL_DIR "$ENV{HOME}/models/Inkling-2-Mini" CACHE PATH
    "Directory holding the GGUF files the tests load by default")
foreach(t test_kernels test_server_api)
    target_compile_definitions(${t} PRIVATE "INKLING_TEST_MODEL_DIR=\"${INKLING_TEST_MODEL_DIR}\"")
endforeach()

# GPU tests pick the device from CUDA_VISIBLE_DEVICES of whoever runs ctest; nothing here pins one.
enable_testing()
add_test(NAME test_kernels COMMAND test_kernels)
set_tests_properties(test_kernels PROPERTIES LABELS gpu TIMEOUT 1200)
if(INKLING_SANITIZE)
    # With ASan's shadow gap protected, the CUDA driver cannot map device memory and the first cudaMalloc fails with
    # "out of memory". The driver's never-freed allocations are suppressed in tests/lsan_cuda.supp. A full run took
    # 648 s (Release: about 400 s).
    set_tests_properties(test_kernels PROPERTIES TIMEOUT 2000 ENVIRONMENT
        "ASAN_OPTIONS=protect_shadow_gap=0;LSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/tests/lsan_cuda.supp")
endif()
add_test(NAME test_server_api COMMAND test_server_api)
set_tests_properties(test_server_api PROPERTIES LABELS host TIMEOUT 300)
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME test_hf_to_inkling_gguf
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hf_to_inkling_gguf.py)
    set_tests_properties(test_hf_to_inkling_gguf PROPERTIES LABELS host TIMEOUT 300)
endif()

add_executable(sumer-inkling2-mini-2080ti22g src/main.cpp)
target_link_libraries(sumer-inkling2-mini-2080ti22g PRIVATE inkling_base)
target_compile_definitions(sumer-inkling2-mini-2080ti22g PRIVATE "INKLING_ENGINE_VERSION=\"${PROJECT_VERSION}\"")

# The speculative sampler exps the whole vocabulary per verified row; let the compiler vectorize it
# (sampling.cpp avoids infinities, so -ffast-math is safe there).
option(INKLING_NATIVE_ARCH "Optimize sampling.cpp for the build host CPU (-march=native)" ON)
if(INKLING_NATIVE_ARCH)
    set_source_files_properties(src/sampling.cpp PROPERTIES COMPILE_OPTIONS "-ffast-math;-march=native")
else()
    set_source_files_properties(src/sampling.cpp PROPERTIES COMPILE_OPTIONS "-ffast-math")
endif()
