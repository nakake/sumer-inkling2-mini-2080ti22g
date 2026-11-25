cmake_minimum_required(VERSION 3.22)
project(inkling_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "75;89")
endif()

find_package(CUDAToolkit REQUIRED)

add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wno-unused-parameter>
)

set(INKLING_BASE_SOURCES
    src/gguf.cpp
    src/config.cpp
    src/tokenizer.cpp
    src/weights.cpp
    src/engine.cpp
    src/dspark.cpp
    src/sampling.cpp
    src/server.cpp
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
    src/kernels/flash_attn.cu
    src/kernels/moe.cu
    src/kernels/moe_prefill.cu
    src/kernels/dspark_kernels.cu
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

add_executable(inkling-engine src/main.cpp)
target_link_libraries(inkling-engine PRIVATE inkling_base)

# The speculative sampler exps the whole vocabulary per verified row; let the compiler vectorize it
# (sampling.cpp avoids infinities, so -ffast-math is safe there).
set_source_files_properties(src/sampling.cpp PROPERTIES COMPILE_OPTIONS "-ffast-math;-march=native")
