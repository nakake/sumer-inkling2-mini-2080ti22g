# CLI オプション・ツール・テスト詳細

---

## 投機的デコード（DSpark / DFlash2）オプション

`--draft-model` に渡した GGUF の `general.architecture` で DSpark と DFlash2 を自動判別します（`--dspark-*` は DSpark 専用。DFlash2 で効くのは `--draft-*` と `--dspark-no-graph`）。

| オプション | 既定 | 説明 |
|---|---|---|
| `--draft-n <int>` | 3（DFlash2: 7） | 1 ブロックの最大ドラフト数 |
| `--draft-adaptive` / `--no-draft-adaptive` | on | 確信度による打ち切り＋通常デコードへの退避 |
| `--draft-conf <float>` | 0.45 | 確信度の累積積がこの値以上のスロットまで検証 |
| `--draft-probe <int>` | 8 | 退避中、何ステップ毎に投機を試すか（0 で退避しない）。受理数とコスト見積もりだけで決まるため、同一 `--seed` で再現性あり |
| `--dspark-rescore <int>` | 0 | `>0`: Markov 補正を基底ロジット上位 K 候補のみで評価（近似） |
| `--dspark-no-lowrank` | — | `rescore=0` 時、低ランク `P` ではなく LM ヘッドをスロット毎に再計算 |
| `--dspark-rows <block\|d1>` | block | ノイズブロック行数（`d1` = D+1 行。既定は学習時の 8 行） |
| `--dspark-no-graph` | — | draft / inject の CUDA Graph を無効化（ON/OFF でドラフト結果は完全一致） |
| `--router-dtype <f32\|fp16>` | f32 | MoE ルータ重みの精度 |

---

## ベンチマーク・整合性検証・ランタイム改変

```bash
# pp512 / tg128 ベンチマーク
./build/sumer-inkling2-mini-2080ti22g \
  --model "$MODEL" --mode bench -p 512 -n 128 -r 3 --ctrl-dtype fp16

# 連続バッチ処理ベンチマーク（N 系列を P トークンずつ prefill し、G ステップ decode_batch）
./build/sumer-inkling2-mini-2080ti22g \
  --model "$MODEL" --mode bench-batch --max-batch 8 --batch 8 -p 128 -n 128 -r 2 --ctrl-dtype fp16

# Mainline vs Unsloth 等のロジット比較
./build/sumer-inkling2-mini-2080ti22g \
  --mode compare-models --model "$MAINLINE" --model2 "$UNSLOTH" \
  --chat --prompt "Explain FlashAttention:" -n 1

# 改変モデルパラメータ・ステアリングの適用例
./build/sumer-inkling2-mini-2080ti22g \
  --model "$MODEL" --mode run --ctrl-dtype fp16 \
  --loop-passes 2 --top-k 6 \
  --override-config '{"f_final_logit_softcapping":25.0}' \
  --steering-vec steer.bin --steering-layer 24 --steering-scale 0.5 \
  --prompt "Hello" --temp 0 -n 64
```

---

## 補助ツール (`tools/`)

### 1. HuggingFace チェックポイント → Inkling GGUF v3 変換

Python 標準ライブラリのみ（`numpy` / `torch` 不要）で `.safetensors`（BF16/F16/F32 および `hf_quant_config.json` 付きパック済み MXFP8 `mxfp8_nearest` / NVFP4 `nvfp4_nearest` エキスパート）からストリーミング変換できます。DFlash2 ドラフトの変換には `--arch dflash2` を指定します。

```bash
python3 tools/hf_to_inkling_gguf.py /path/to/hf_checkpoint \
  --outtype q8_0 --arch auto --threads 8 --outfile custom-inkling.gguf
```

主なオプション:
`--outtype {bf16,f16,f32,q8_0}`, `--arch {auto,inkling2_loop,inkling2,dflash2}`, `--num-hidden-layers`, `--core-start`, `--core-end`, `--num-loops`, `--num-experts`, `--num-experts-per-tok`, `--sliding-window`, `--shortconv-l-cache`, `--threads`, `--dry-run`

### 2. GGUF テンソルの選択的 NVFP4 再量子化

既存 GGUF v3 の指定レイヤ・テンソルのみを `sumer-inkling2-mini-2080ti22g` の NVFP4（GGML type 40）へオフライン再量子化します（未対象テンソルとメタデータはバイト一致でコピー）。

```bash
uv run --with numpy tools/requant_nvfp4.py \
  --input in.gguf --output out.gguf --layers 20-23 --targets exps
```

---

## テストとサニタイザビルド

### テスト用モデルのパス指定

テストが読むモデルは環境変数 `INKLING_TEST_MODEL`（未設定時は `INKLING_MODEL`）・`INKLING_TEST_DRAFT`・`INKLING_TEST_DFLASH2`・`INKLING_TEST_MMPROJ` を優先します。未設定の場合は CMake キャッシュ変数 `INKLING_TEST_MODEL_DIR`（既定 `~/models/Inkling-2-Mini`、`-DINKLING_TEST_MODEL_DIR=...` で変更可能）配下の以下を参照します。

- `Inkling-2-Mini-UD-Q4_K_XL.gguf`
- `dspark-Inkling-2-Mini-Q8_0.gguf`
- `dflash2-Inkling-2-Mini-Q8_0.gguf`
- `mmproj-F16.gguf`

対象ファイルが存在しないテストは `SKIP` として報告されます。

### テスト実行コマンド

```bash
# 全テスト（ホスト + GPU）
ctest --test-dir build --output-on-failure

# GPU を使わないテストのみ（test_server_api・HF → GGUF 変換）
ctest --test-dir build -L host --output-on-failure

# カーネルテストの一覧表示と部分実行
./build/test_kernels --list
./build/test_kernels dspark paged_kv

# OpenAI API 層ホストテスト（引数でトークナイザ用 GGUF 指定可）
./build/test_server_api

# HF → GGUF 変換スクリプト単体テスト
python3 -m unittest -v tests/test_hf_to_inkling_gguf.py
```

### AddressSanitizer / UndefinedBehaviorSanitizer ビルド

ホスト側 C++ のみを計装します（CUDA コードは計装しません）。GPU テストに必要な `ASAN_OPTIONS` / `LSAN_OPTIONS`（[tests/lsan_cuda.supp](../tests/lsan_cuda.supp)）は CMake が自動設定します。

```bash
cmake -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DINKLING_SANITIZE=ON
cmake --build build-asan -j8
ctest --test-dir build-asan -L host --output-on-failure
ctest --test-dir build-asan -L gpu --output-on-failure
```

---

## ディレクトリ構成

- `docs/`: `optimizations.md`（CUDA カーネル・最適化詳細）, `benchmarks.md`（実測ベンチマーク・検証履歴）, `server.md`（OpenAI 互換サーバ詳細）, `usage.md`（本書）
- `include/inkling/`: コア・サーバ・API・Vision・Paged K/V 等のヘッダ群
- `src/`: エンジン本体（`engine.cpp`, `dspark.cpp`, `dflash2.cpp`, `vision.cpp` 等）、OpenAI 互換サーバ（`server*.cpp`, `openai_api.cpp`, `json_grammar.cpp` 等）、CLI エントリポイント（`main.cpp`）
- `src/kernels/`: 量子化 GEMV/GEMM・FlashAttention・MoE・ループ制御・サンプラ・投機検証・DSpark/DFlash2・Vision の CUDA カーネル群
- `tests/`: CUDA カーネル統合テスト（`test_kernels.cu`）、OpenAI API ホストテスト（`test_server_api.cpp`）、変換ツール単体テスト（`test_hf_to_inkling_gguf.py`）
- `third_party/`: `stb_image.h`
- `tools/`: `hf_to_inkling_gguf.py`, `requant_nvfp4.py`, `verify_multimodal_llama_cpp.py`
