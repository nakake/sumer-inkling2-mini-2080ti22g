# sumer-inkling2-mini-2080ti22g

[![CI](https://github.com/nakake/sumer-inkling2-mini-2080ti22g/actions/workflows/ci.yml/badge.svg)](https://github.com/nakake/sumer-inkling2-mini-2080ti22g/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) | **日本語** / [English](README.en.md)

**Inkling 2 Mini 専用・NVIDIA GeForce RTX 2080 Ti (22GB / Turing `sm_75`) に特化して設計・チューニングした高速 CUDA 推論エンジン**です（C++20 + CUDA、スクラッチ実装）。

> [!NOTE]
> 本エンジンは **Inkling 2 Mini** および **RTX 2080 Ti (22GB)** の VRAM 容量・メモリ帯域・Turing (`sm_75`) アーキテクチャに特化して最適化しています。他のモデルや他の NVIDIA GPU での動作・性能は保証しません。また、本リポジトリにモデル重み（GGUF）は含まれません。

---

## 主な特徴

実装の詳細は [docs/optimizations.md](docs/optimizations.md) および [docs/server.md](docs/server.md) を参照してください。

- **3 種類の Inkling 2 GGUF を自動判別ロード**: Mainline 形式（`inkling2_loop`）、Unsloth 形式（`inkling2` + `num_loops`、`loop_res_query` / `loop_kv_res_query` の自動リマップ対応）、非ループ形式（`inkling2`）を無改造で読み込み可能。
- **SoA リパック＋融合 CUDA カーネル**: ロード時に `Q8_0` / `NVFP4` を Struct-of-Arrays へ変換し、FlashAttention・ループ制御・MoE・プリフィル GEMM・確率サンプラを融合（カーネル起動数を約 800 → 536 回/トークンへ削減、単一 CUDA Graph 対応）。
- **投機的デコード（DSpark / DFlash2 両対応）**: `--draft-model` で GGUF のアーキテクチャを自動判別。greedy は非投機と 100% トークン一致、`temp > 0` は厳密な棄却サンプリングで動作（適応ドラフト長・低ランク Markov ヘッド・リング SWA 対応）。
- **OpenAI 互換 HTTP/1.1 + SSE サーバ**: POSIX ソケットのみで `/v1/chat/completions`・`/v1/completions`・`/v1/models`・`/health`・`/metrics` を提供。Tool Calling、Structured Outputs（JSON Schema 厳密マスク）、Vision（`inkling2v`）、`logprobs`、Bearer 認証に対応。
- **連続バッチ・Paged K/V・KV キャッシュ量子化**: 最大 32 系列の連続バッチ処理（`B=32` で 500+ t/s）、Packed Prefill、GPU 常駐プレフィックス共有付き Paged K/V、32 要素グループ単位の `int8` / `int4` KV キャッシュ量子化に対応。
- **ランタイム改変 & 補助ツール**: `--loop-passes` / `--top-k` / `--override-config` / `--steering-vec` による動的改変、標準ライブラリのみで動く HuggingFace Safetensors → GGUF v3 変換（`tools/hf_to_inkling_gguf.py`）、選択的 NVFP4 再量子化ツール（`tools/requant_nvfp4.py`）を同梱。

---

## 動作要件とビルド

### 動作要件
- Linux + NVIDIA CUDA Toolkit（CUDA 17 対応）
- CMake 3.22 以上、C++20 対応コンパイラ、Ninja（推奨）
- OpenSSL（任意：Vision で外部 `https://` 画像 URL を取得する場合に必要）
- Python 3（任意：変換ツール・テスト用）

### ビルド & テスト

```bash
cmake -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES="75;89"   # 省略時は Release (-O3)
cmake --build build -j8

# 全テスト実行（GPU を使わないテストのみ実行する場合は -L host を追加）
ctest --test-dir build --output-on-failure
```

> マルチ GPU 環境で特定の GPU を使う場合は、実行時に `CUDA_VISIBLE_DEVICES=<id>` を指定してください。テスト用モデルのパス指定や ASan ビルドの手順は [docs/usage.md](docs/usage.md#テストとサニタイザビルド) を参照してください。

---

## クイックスタート

### 1. CLI でテキスト生成 (`--mode run`)

```bash
MODEL="/path/to/Inkling-2-Mini-UD-Q4_K_XL.gguf"
DRAFT="/path/to/dspark-Inkling-2-Mini-Q8_0.gguf"   # または DFlash2: dflash2-Inkling-2-Mini-Q8_0.gguf

# 通常の高速デコード（--ctrl-dtype fp16 でループ制御重みを半精度化）
./build/sumer-inkling2-mini-2080ti22g \
  --model "$MODEL" --chat --ctrl-dtype fp16 \
  --prompt "Explain looped transformers in 2 sentences." \
  --temp 0 -n 128

# 投機的デコード（greedy は非投機と 100% 同一トークン、temp > 0 は厳密棄却サンプリング）
./build/sumer-inkling2-mini-2080ti22g \
  --model "$MODEL" --draft-model "$DRAFT" \
  --chat --ctrl-dtype fp16 --temp 0 -n 128 \
  --prompt "Explain looped transformers in 2 sentences."
```

### 2. OpenAI 互換サーバ (`--mode serve`)

```bash
# 基本起動（投機的デコードを使う場合は --draft-model "$DRAFT" を追加）
./build/sumer-inkling2-mini-2080ti22g \
  --model "$MODEL" --mode serve --host 127.0.0.1 --port 8089 --ctrl-dtype fp16

# 連続バッチ処理（最大 16 並列、既定で Paged K/V 有効）
./build/sumer-inkling2-mini-2080ti22g \
  --model "$MODEL" --mode serve --port 8089 --ctrl-dtype fp16 --max-batch 16
```

呼び出し例:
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

### 3. ベンチマーク & モデル変換

```bash
# pp512 / tg128 ベンチマーク
./build/sumer-inkling2-mini-2080ti22g --model "$MODEL" --mode bench -p 512 -n 128 -r 3 --ctrl-dtype fp16

# HuggingFace チェックポイント → GGUF v3 変換（標準ライブラリのみ）
python3 tools/hf_to_inkling_gguf.py /path/to/hf_checkpoint \
  --outtype q8_0 --arch auto --threads 8 --outfile custom-inkling.gguf
```

---

## RTX 2080 Ti (22GB) 実測ベンチマーク

モデル: `Inkling-2-Mini-UD-Q4_K_XL`（VRAM 使用量: 重み 16.36 GB + KV/作業領域 約 1.37 GB ≒ 17.72 GB / 22.0 GB）

| 構成 | `pp512` | デコード速度 | 備考 |
|---|---:|---:|---|
| `llama.cpp` `06f94e6`（参考） | 1501.46 t/s | 67.42 t/s | Mainline 形式のみ対応 |
| `sumer-inkling2-mini-2080ti22g` Mainline (`ctrl=fp16`, CG ON) | **2456.39 t/s** | **88.02 t/s** | `pp512` は上記 `llama.cpp` 比 +64% |
| `sumer-inkling2-mini-2080ti22g` Unsloth (`ctrl=fp16`, CG ON) | 2431.56 t/s | 87.82 t/s | Mainline と `cos=1.00000000` / `max_abs=0` |
| `sumer-inkling2-mini-2080ti22g` 単発 `p=1` (`ctrl=fp16`) | — | **90.16 t/s** | プリフィル負荷なし |
| `sumer-inkling2-mini-2080ti22g` 実チャット非投機 (EN/JA, `n=64`) | — | **99.3〜99.4 t/s** | `--mode run` |
| `sumer-inkling2-mini-2080ti22g` + DSpark 適応 (EN, greedy, `n=64` / `n=128`) | — | **139.62 / 113.99 t/s** | 固定 D=3 `n=64`: **141.72 t/s**（非投機と 100% 一致） |
| `sumer-inkling2-mini-2080ti22g` + DSpark 適応 (JA, greedy, `n=64` / `n=128`) | — | **112.19 / 116.30 t/s** | 非投機と 100% 一致 |
| `sumer-inkling2-mini-2080ti22g` 連続バッチ (`B=16` / `B=32`, `f16`) | — | **431.0 / 501.7 t/s** | 合計スループット（`bench-batch -p 128 -n 128`） |

コンテキスト長別・KV キャッシュ量子化（最大 327k 文脈）・Paged K/V・Vision・ランタイム改変の詳細は [docs/benchmarks.md](docs/benchmarks.md) にまとめています。

---

## ドキュメント

- [docs/usage.md](docs/usage.md) — 投機的デコードオプション・ベンチマーク・ランタイム改変・変換/再量子化ツール・テスト詳細・ディレクトリ構成
- [docs/server.md](docs/server.md) — OpenAI 互換サーバ・連続バッチ・Paged K/V・KV 量子化・Tool Calling・Structured Outputs・Vision の詳細
- [docs/optimizations.md](docs/optimizations.md) — CUDA カーネルと各種最適化の実装詳細
- [docs/benchmarks.md](docs/benchmarks.md) — 日付つきの実測ベンチマーク・検証履歴

---

## ライセンス

[MIT License](LICENSE)（Copyright (c) 2026 nakake）で提供します。

同梱の `third_party/stb_image.h` は MIT License とパブリックドメインのデュアルライセンスで、条文は同ファイルの末尾に記載されています。
