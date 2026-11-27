# sumer-inkling2-mini-2080ti22g

[![CI](https://github.com/nakake/sumer-inkling2-mini-2080ti22g/actions/workflows/ci.yml/badge.svg)](https://github.com/nakake/sumer-inkling2-mini-2080ti22g/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) | [日本語](README.md) / **English**

**A high-throughput CUDA inference engine built from scratch (C++20 + CUDA), dedicated to Inkling 2 Mini and specifically tuned for NVIDIA GeForce RTX 2080 Ti (22GB / Turing `sm_75`).**

> [!NOTE]
> This engine is specialized for **Inkling 2 Mini** and the VRAM capacity, memory bandwidth, and Turing (`sm_75`) architecture of the **RTX 2080 Ti (22GB)**. Compatibility and performance on other models or other NVIDIA GPUs are not guaranteed. Model weights (GGUF) are not included in this repository.

---

## Key Features

For implementation and API details, see [docs/optimizations.md](docs/optimizations.md) and [docs/server.md](docs/server.md) *(in Japanese)*.

- **Unified Inkling 2 GGUF Loader**: Automatically detects and loads Mainline (`inkling2_loop`), Unsloth (`inkling2` + `num_loops`, with automatic remapping of `loop_res_query` / `loop_kv_res_query`), and non-looped (`inkling2`) GGUF models without modification.
- **SoA Repack + Fused CUDA Kernels**: Repacks `Q8_0` / `NVFP4` weights into Struct-of-Arrays at load time and runs fused kernels for FlashAttention, loop control, MoE, prefill GEMM, and stochastic sampling (reducing launches from ~800 to 536 per token; single CUDA Graph supported).
- **Speculative Decoding (DSpark & DFlash2)**: Pass `--draft-model` and the engine auto-detects DSpark vs. DFlash2 from GGUF `general.architecture`. Greedy decoding is 100% token-identical to non-speculative decoding; `temp > 0` uses exact speculative rejection sampling (adaptive draft length, low-rank Markov head, and ring SWA supported).
- **OpenAI-Compatible HTTP/1.1 + SSE Server**: Built directly on POSIX sockets with `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, and `/metrics`. Supports Tool Calling, Structured Outputs (strict JSON Schema token masking), Vision (`inkling2v`), `logprobs`, and Bearer authentication.
- **Continuous Batching, Paged K/V & KV Cache Quantization**: Up to 32 concurrent sequences (`500+ t/s` aggregate at `B=32`), Packed Prefill, Paged K/V with zero-copy GPU prefix sharing, and per-32-element `int8` / `int4` KV cache quantization.
- **Runtime Overrides & Companion Tools**: Dynamic runtime controls (`--loop-passes`, `--top-k`, `--override-config`, `--steering-vec`), stdlib-only HuggingFace Safetensors → GGUF v3 converter (`tools/hf_to_inkling_gguf.py`), and offline selective NVFP4 re-quantizer (`tools/requant_nvfp4.py`).

---

## Requirements & Build

### Requirements
- Linux + NVIDIA CUDA Toolkit (CUDA 17)
- CMake 3.22+, C++20 compiler, Ninja (recommended)
- OpenSSL (optional: required for fetching remote `https://` image URLs in Vision mode)
- Python 3 (optional: for conversion tools and tests)

### Build & Test

```bash
cmake -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES="75;89"   # Defaults to Release (-O3)
cmake --build build -j8

# Run all tests (add -L host to run CPU-only tests)
ctest --test-dir build --output-on-failure
```

> On multi-GPU systems, select your GPU with `CUDA_VISIBLE_DEVICES=<id>`. For test model paths and ASan builds, see [docs/usage.md](docs/usage.md) *(in Japanese)*.

---

## Quick Start

### 1. CLI Text Generation (`--mode run`)

```bash
MODEL="/path/to/Inkling-2-Mini-UD-Q4_K_XL.gguf"
DRAFT="/path/to/dspark-Inkling-2-Mini-Q8_0.gguf"   # or DFlash2: dflash2-Inkling-2-Mini-Q8_0.gguf

# Standard fast decode (--ctrl-dtype fp16 keeps loop control weights in FP16)
./build/sumer-inkling2-mini-2080ti22g \
  --model "$MODEL" --chat --ctrl-dtype fp16 \
  --prompt "Explain looped transformers in 2 sentences." \
  --temp 0 -n 128

# Speculative decoding (greedy is 100% token-identical; temp > 0 uses exact rejection sampling)
./build/sumer-inkling2-mini-2080ti22g \
  --model "$MODEL" --draft-model "$DRAFT" \
  --chat --ctrl-dtype fp16 --temp 0 -n 128 \
  --prompt "Explain looped transformers in 2 sentences."
```

### 2. OpenAI-Compatible Server (`--mode serve`)

```bash
# Single-sequence server (add --draft-model "$DRAFT" for speculative decoding)
./build/sumer-inkling2-mini-2080ti22g \
  --model "$MODEL" --mode serve --host 127.0.0.1 --port 8089 --ctrl-dtype fp16

# Continuous batching server (up to 16 concurrent requests, Paged K/V enabled by default)
./build/sumer-inkling2-mini-2080ti22g \
  --model "$MODEL" --mode serve --port 8089 --ctrl-dtype fp16 --max-batch 16
```

Example request:
```bash
curl http://127.0.0.1:8089/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Inkling-2-Mini",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 64,
    "temperature": 0.0,
    "stream": true
  }'
```

### 3. Benchmarks & Model Conversion

```bash
# pp512 / tg128 benchmark
./build/sumer-inkling2-mini-2080ti22g --model "$MODEL" --mode bench -p 512 -n 128 -r 3 --ctrl-dtype fp16

# HuggingFace checkpoint -> GGUF v3 conversion (Python stdlib only)
python3 tools/hf_to_inkling_gguf.py /path/to/hf_checkpoint \
  --outtype q8_0 --arch auto --threads 8 --outfile custom-inkling.gguf
```

---

## RTX 2080 Ti (22GB) Benchmarks

Model: `Inkling-2-Mini-UD-Q4_K_XL` (VRAM: 16.36 GB weights + ~1.37 GB KV/scratch ≈ 17.72 GB / 22.0 GB)

| Configuration | `pp512` | Decode | Notes |
|---|---:|---:|---|
| `llama.cpp` `06f94e6` (reference, same GPU) | 1501.46 t/s | 67.42 t/s | Mainline format only |
| `sumer-inkling2-mini-2080ti22g` Mainline (`ctrl=fp16`, CG ON) | **2456.39 t/s** | **88.02 t/s** | `pp512` +64% vs. `llama.cpp` above |
| `sumer-inkling2-mini-2080ti22g` Unsloth (`ctrl=fp16`, CG ON) | 2431.56 t/s | 87.82 t/s | `cos=1.00000000` / `max_abs=0` vs. Mainline |
| `sumer-inkling2-mini-2080ti22g` single `p=1` (`ctrl=fp16`) | — | **90.16 t/s** | No prefill overhead |
| `sumer-inkling2-mini-2080ti22g` chat non-spec (EN/JA, `n=64`) | — | **99.3–99.4 t/s** | `--mode run` |
| `sumer-inkling2-mini-2080ti22g` + DSpark adaptive (EN, greedy, `n=64` / `n=128`) | — | **139.62 / 113.99 t/s** | Fixed D=3 `n=64`: **141.72 t/s** (100% match) |
| `sumer-inkling2-mini-2080ti22g` + DSpark adaptive (JA, greedy, `n=64` / `n=128`) | — | **112.19 / 116.30 t/s** | 100% match with non-speculative |
| `sumer-inkling2-mini-2080ti22g` continuous batching (`B=16` / `B=32`, `f16`) | — | **431.0 / 501.7 t/s** | Aggregate throughput (`bench-batch -p 128 -n 128`) |

For context-length scaling, KV cache quantization (up to 327k context), Paged K/V, Vision, and runtime override benchmarks, see [docs/benchmarks.md](docs/benchmarks.md) *(in Japanese)*.

---

## Documentation (Japanese)

- [docs/usage.md](docs/usage.md) — Speculative decoding options, benchmarks, runtime overrides, conversion/re-quantization tools, tests, and directory layout
- [docs/server.md](docs/server.md) — OpenAI-compatible server, continuous batching, Paged K/V, KV quantization, Tool Calling, Structured Outputs, and Vision
- [docs/optimizations.md](docs/optimizations.md) — CUDA kernels and optimization details
- [docs/benchmarks.md](docs/benchmarks.md) — Detailed RTX 2080 Ti (22GB) benchmark results

---

## License

Licensed under the [MIT License](LICENSE) (Copyright (c) 2026 nakake).

Bundled `third_party/stb_image.h` is dual-licensed under the MIT License and Public Domain (see the end of that file for full terms).
