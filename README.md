# `inkling-engine` — RTX 2080 Ti (22GB) 向け専用 Inkling 2 高速 CUDA 推論エンジン

NVIDIA GeForce RTX 2080 Ti (22GB / Turing `sm_75`) 向けにスクラッチ（C++20 + CUDA）で開発した、**Inkling 2** アーキテクチャ専用の高スループット推論エンジンです。

Mainline 形式（`inkling2_loop`）・Unsloth 形式（`inkling2` + `num_loops`）・非ループ形式（`inkling2`）の GGUF を無改造で自動判別してロードでき、さらにランタイム改変パラメータ（`--loop-passes`, `--top-k`, `--override-config`, `--steering-vec`）、DSpark 投機的デコード、OpenAI 互換 HTTP/SSE サーバ、HuggingFace Safetensors → GGUF v3 変換スクリプトを備えています。

---

## 主な最適化と機能

各機能の実装の詳細は [docs/optimizations.md](docs/optimizations.md) にあります。

- **モデルフォーマット統合対応**: `inkling2_loop`（Mainline）、`inkling2`（Unsloth 形式：`loop_res_query` / `loop_kv_res_query` の自動リマップ対応）、および非ループモデルの 3 形式に対応。
- **SoA リパック＋融合 CUDA カーネル**: ロード時に `Q8_0` / `NVFP4` を Struct-of-Arrays へ変換し、FlashAttention・ループ制御・MoE・プリフィル GEMM・確率サンプラを融合カーネルで実行します。起動数は約 800 → 536 回/トークンです（[詳細](docs/optimizations.md#融合-cuda-カーネル)）。
- **DSpark 投機的デコード**（`--draft-model`、`run` / `serve` 両対応）: greedy は非投機と 100% トークン一致し、`temp > 0` は厳密な投機的棄却サンプリングです。適応ドラフト長と低ランク Markov ヘッドを備えます（[詳細](docs/optimizations.md#dspark-投機的デコード)）。DFlash2 ドラフト（`tools/hf_to_inkling_gguf.py --arch dflash2` で変換した GGUF）も同じ `--draft-model` で使え、GGUF の `general.architecture` で自動判別します（既定は最大 D=7・確信度 0.45 で打ち切り。文脈 K/V は 4096 スロットのリングで SWA 2048 を保持し、文脈長に依らず一定）。
- **OpenAI 互換 HTTP/1.1 + SSE サーバ**: POSIX ソケットのみで `/v1/chat/completions` などを提供します。任意長プレフィックスキャッシュ（`--prefix-cache-slots`, 既定 4）で共通の接頭辞を再利用します（[詳細](docs/optimizations.md#openai-互換サーバとプレフィックスキャッシュ)）。
- **連続バッチ処理（Stage 4B, `--max-batch N`, N ≤ 32）**: 最大 32 系列を 1 フォワードでデコードし、`B=32` で 500+ t/s を達成します。`max_batch = 1` は従来経路のままです（[詳細](docs/optimizations.md#連続バッチ処理)）。
- **Packed Prefill（`InklingEngine::prefill_slots_packed`）**: 複数スロットの prefill チャンクを 1 フォワードにまとめます（[詳細](docs/optimizations.md#packed-prefill)）。
- **KV キャッシュ量子化（Stage 5, `--kv-dtype f16|int8|int4`）**: K/V を 32 要素グループ単位で量子化し、1 行を f16 の 53.1%（`int8`）/ 31.25%（`int4`）にします。既定 `f16` は従来とビット一致します（[詳細](docs/optimizations.md#kv-キャッシュ量子化)）。
- **Paged KV + GPU 常駐プレフィックス共有（`--paged-kv`、`--max-batch > 1` で既定 ON）**: K/V を 16 トークン単位のブロックプールに置き、プレフィックス共有は K/V をコピーせずブロック参照で行います（[詳細](docs/optimizations.md#paged-kv-と-gpu-常駐プレフィックス共有)）。
- **HF → GGUF v3 変換（標準ライブラリのみ）**: `numpy` / `torch` なしで `.safetensors`（BF16/F16/F32 および `hf_quant_config.json` 付きパック済み MXFP8 `mxfp8_nearest` / NVFP4 `nvfp4_nearest` エキスパート）から `q8_0`/`f16`/`bf16`/`f32` GGUF をストリーミング生成可能。

---

## ビルド手順

> **GPU 注意事項**: RTX 2080 Ti (22GB) が GPU 1 にある環境では、すべての実行時に必ず `CUDA_VISIBLE_DEVICES=1` を指定してください。

```bash
cmake -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES="75;89"   # CMAKE_BUILD_TYPE 省略時は Release（-O3）
cmake --build build -j8

# Debug + AddressSanitizer / UndefinedBehaviorSanitizer（ホスト側 C++ のみ計装。CUDA コードは計装しない）
cmake -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DINKLING_SANITIZE=ON
cmake --build build-asan -j8 && ctest --test-dir build-asan -L host --output-on-failure
# GPU テストも ASan で実行（約 10 分。必要な ASAN_OPTIONS / LSAN_OPTIONS は CMake が設定する）
CUDA_VISIBLE_DEVICES=1 ctest --test-dir build-asan -L gpu --output-on-failure

# テスト 3 本をまとめて実行（GPU は ctest に渡す CUDA_VISIBLE_DEVICES で選ぶ）
CUDA_VISIBLE_DEVICES=1 ctest --test-dir build --output-on-failure
# GPU を使わない 2 本（test_server_api・HF → GGUF 変換）だけ実行
ctest --test-dir build -L host --output-on-failure

# 単体カーネル精度・帯域テスト
CUDA_VISIBLE_DEVICES=1 ./build/test_kernels   # 53 テスト・344 項目（実モデルがあれば prefill 競合 / verify logits / プレフィックス復元（512 境界・任意長・DSpark 文脈） / 連続バッチ / Packed Prefill / KV 量子化 / Paged K/V / 長文脈ビット一致 / DSpark（Graph・ペナルティ・logprobs・json_schema 整合性・Paged K/V・連続バッチ併用）/ DFlash2（リング SWA・conv・top-16 セレクタ・文脈チェックポイント・Paged K/V・サーバ経路）/ Tensor Core ViT Attention・量子化 mmproj 統合テストも実行）
# テスト名の一覧と、名前の部分文字列での個別実行（各テストは自分の乱数を使うので、単独でも全件と同じ入力になる）
./build/test_kernels --list
CUDA_VISIBLE_DEVICES=1 ./build/test_kernels dspark paged_kv
# OpenAI API 層のホスト側テスト（GPU 不使用。トークナイザ読み込みにモデル GGUF を使う。引数があればそのファイル）
./build/test_server_api                         # 1103 項目: chat template / tool_calls / JSON 文法（範囲・format・pattern）/ stop / chunked / Bearer 認証・SSE ガード / /metrics / logprobs / Vision API・画像デコード・JPEG EXIF Orientation・超大画像自動リサイズ・外部 http(s):// URL・SSRF 防御 / プレフィックスチェックポイント計画 / paged K/V
# HF → GGUF 変換スクリプト単体テスト（標準ライブラリのみ）
python3 -m unittest -v tests/test_hf_to_inkling_gguf.py   # 27 項目: MXFP8/NVFP4 パック済みエキスパート変換・BF16 回帰・エラー検証
```

テストが読むモデルは、環境変数 `INKLING_TEST_MODEL`（無ければ `INKLING_MODEL`）・`INKLING_TEST_DRAFT`・`INKLING_TEST_DFLASH2`・`INKLING_TEST_MMPROJ` を優先し、未設定なら CMake のキャッシュ変数 `INKLING_TEST_MODEL_DIR`（既定 `~/models/Inkling-2-Mini`。`cmake -B build -DINKLING_TEST_MODEL_DIR=...` で変更）の `Inkling-2-Mini-UD-Q4_K_XL.gguf`・`dspark-Inkling-2-Mini-Q8_0.gguf`・`dflash2-Inkling-2-Mini-Q8_0.gguf`・`mmproj-F16.gguf` を使う。ファイルが無いテストは SKIP と表示し、最後の集計行にスキップ件数を出す。

---

## CLI 使い方

### 1. テキスト生成 (`--mode run`)
```bash
MAINLINE="/path/to/Inkling-2-Mini-UD-Q4_K_XL.gguf_file"
DSPARK="/path/to/dspark-Inkling-2-Mini-Q8_0.gguf"   # または DFlash2: dflash2-Inkling-2-Mini-Q8_0.gguf

# 通常の高速デコード（--ctrl-dtype fp16 でループ制御重みを半精度化）
CUDA_VISIBLE_DEVICES=1 ./build/inkling-engine \
  --model "$MAINLINE" --chat --ctrl-dtype fp16 \
  --prompt "Explain looped transformers in 2 sentences." \
  --temp 0 -n 128

# DSpark 投機的デコード（既定: 最大 D=3・適応ドラフト長。greedy は非投機と 100% 同一トークン）
CUDA_VISIBLE_DEVICES=1 ./build/inkling-engine \
  --model "$MAINLINE" --draft-model "$DSPARK" \
  --chat --ctrl-dtype fp16 --temp 0 -n 128 \
  --prompt "Explain looped transformers in 2 sentences."

# temp > 0 も投機可能（厳密な棄却サンプリング）
CUDA_VISIBLE_DEVICES=1 ./build/inkling-engine \
  --model "$MAINLINE" --draft-model "$DSPARK" \
  --chat --ctrl-dtype fp16 --temp 0.7 --top-p 0.9 -n 128 --prompt "..."
```

ドラフト関連オプション（`--dspark-*` は DSpark 専用。DFlash2 で効くのは `--draft-*` と `--dspark-no-graph`）:

| オプション | 既定 | 説明 |
|---|---|---|
| `--draft-n <int>` | 3（DFlash2: 7） | 1 ブロックの最大ドラフト数 |
| `--draft-adaptive` / `--no-draft-adaptive` | on | 確信度による打ち切り＋通常デコードへの退避 |
| `--draft-conf <float>` | 0.45 | 確信度の累積積がこの値以上のスロットまで検証 |
| `--draft-probe <int>` | 8 | 退避中、何ステップ毎に投機を試すか（0 で退避しない）。退避は受理数とステップのコスト見積もりで決まり、実測時間には依らないので、同じ `--seed` なら実行ごとに同じ出力になる |
| `--dspark-rescore <int>` | 0 | `>0`: Markov 補正を基底ロジット上位 K 候補だけで評価（近似。D≥2 で受理率が約 9 割に低下） |
| `--dspark-no-lowrank` | — | rescore 0 時、低ランク `P` ではなく LM ヘッドをスロット毎に再計算 |
| `--dspark-rows <block\|d1>` | block | ノイズブロック行数（`d1` = D+1 行。EN で受理率 −5% のため既定は学習時の 8 行） |
| `--dspark-no-graph` | — | draft / inject の CUDA Graph を無効化（ON/OFF でドラフト結果は完全一致） |
| `--router-dtype <f32\|fp16>` | f32 | MoE ルータ重みの精度 |

### 2. OpenAI 互換 HTTP / SSE サーバ (`--mode serve`)
```bash
CUDA_VISIBLE_DEVICES=1 ./build/inkling-engine \
  --model "$MAINLINE" --mode serve --host 127.0.0.1 --port 8089 --ctrl-dtype fp16

# DSpark 投機デコード付き（greedy / temperature > 0、ストリーミング / 非ストリーミングすべて対応）
CUDA_VISIBLE_DEVICES=1 ./build/inkling-engine \
  --model "$MAINLINE" --draft-model "$DSPARK" --mode serve --port 8089 --ctrl-dtype fp16
```
**連続バッチ処理サーバ**（`--max-batch 2..32`。`--draft-model` との併用可：アクティブ 1 系列のときは自動的に DSpark 投機デコードで低遅延化し、複数同時リクエスト時は連続バッチへ自動切替）:
```bash
CUDA_VISIBLE_DEVICES=1 ./build/inkling-engine \
  --model "$MAINLINE" --mode serve --port 8089 --ctrl-dtype fp16 --max-batch 16   # 既定で paged K/V、--ctx 16384 --chunk 256
curl http://127.0.0.1:8089/health
# {"status":"ok",...,"max_batch":16,"active_slots":3,"queued":0,"prefix_cache_slots":4,
#  "paged_kv":{"full_used":913,"full_cached":12,"full_total":5958,"swa_used":246,"swa_cached":7,"swa_total":1296,...}}
```
Paged K/V のフラグ: `--paged-kv` / `--no-paged-kv`（既定は `--max-batch > 1` で ON）、`--kv-pool-mb <n>`（プールの大きさ。既定 0 = 他のバッファを確保した後の空き VRAM − 512 MiB、上限は `--max-batch × --ctx` 分）。paged では `--ctx` の既定が単一系列と同じ 16384 になり（1 系列がプールを使える上限）、`--prefix-cache-slots 0` でプレフィックス共有を止められる（GPU 上のエントリは最大 32、ブロック不足時に LRU で追い出し）。`--draft-model` 併用時は自動で 1600 MiB を追加予約してプールを確保し、ロールバック時は末尾ブロックを解放する（単一アクティブ時は投機デコード、複数同時時は連続バッチへ自動切替、`/health` は `"speculative": true`）。`/metrics` には `inkling_kv_blocks_{used,cached,total}{pool="full"|"swa"}` が増える。
**KV キャッシュ量子化**（`--kv-dtype int8|int4`。単一系列・連続バッチ・DSpark・プレフィックスキャッシュすべてで使える）:
```bash
# 16 スロット × 4096（int8）/ 8192（int4）。--ctx 省略時の既定は下の表
CUDA_VISIBLE_DEVICES=1 ./build/inkling-engine \
  --model "$MAINLINE" --mode serve --port 8089 --ctrl-dtype fp16 --max-batch 16 --kv-dtype int8 --ctx 4096 --chunk 256
# 単一系列の長文脈（int8 は 196608、int4 は 327680 まで載る）
CUDA_VISIBLE_DEVICES=1 ./build/inkling-engine \
  --model "$MAINLINE" --mode run --ctrl-dtype fp16 --kv-dtype int4 --ctx 327680 --chunk 256 --prompt "..."
curl http://127.0.0.1:8089/health   # {...,"prefix_cache_slots":4,"kv_dtype":"int8"}
```
`--kv-dtype` の別名: `fp16` → `f16`、`q8` / `q8_0` → `int8`、`q4` / `q4_0` → `int4`。`head_dim` が 32 の倍数でないモデルで `int8` / `int4` を指定するとエラーになる。

`--max-batch > 1 --no-paged-kv` で `--ctx` を省略したときの既定（paged K/V では 16384）:

| `--max-batch` | `f16` | `int8` | `int4` |
|---:|---:|---:|---:|
| 2〜8 | 4096 | 8192 | 16384 |
| 9〜16 | 1024 | 4096 | 8192 |
| 17〜32 | 512 | 1024 | 4096 |

同時リクエストは空きスロットへ割り当てられ（満杯なら待ち行列）、1 ステップごとに「新規リクエストのチャンク prefill 1 個 → 全デコード中スロットの `decode_batch`」を回す（デコード中の系列がいない間は 1 チャンク分のトークン数まで prefill を続ける）。トークンはリクエスト毎のキューで接続スレッドへ渡し、ソケット I/O は GPU ループを止めない。クライアント切断・停止シーケンスでスロットは次ステップで解放。プレフィックスキャッシュは計画した長さ（共通接頭辞 `K` / プロンプト全体 `L`）でチャンクを区切り、その位置に達した時点でそのスロットから取得する（`L` は最初のトークンを返した後）。

プレフィックスキャッシュ（既定 4 スロット、`--prefix-cache-slots 0` で無効）は任意長のチェックポイント（前ターンのプロンプト全体・直近プロンプトとの共通接頭辞）を再利用する。同じプロンプトの再送は、プロンプト全体のチェックポイントを丸ごと復元し、保存しておいた最初のトークンのロジットから選ぶので prefill をしない（`cached_tokens` はプロンプト全長）。ログは `prompt=1908 (cached=1536 restored in 61.0 ms, prefill=372, total 271.2 ms)` の形式で、`usage.prompt_tokens_details.cached_tokens` にも入る。ホスト側は合計 3 GiB（pinned）まで。
`curl` での呼び出し例：
```bash
curl http://127.0.0.1:8089/v1/models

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

#### OpenAI 互換機能（Tool Calling / Structured Outputs / stop ほか）

Open WebUI・Cline・Roo Code・LangChain・OpenAI SDK からそのまま使える。`/health` は `"tools":true,"structured_outputs":true,"vision":true|false` を返す。

**Tool Calling**（`tools` / `tool_choice` / `parallel_tool_calls`）。プロンプトは GGUF の `tokenizer.chat_template` と同一の形式で組み立てる（`tool_declare` はキーを再帰ソートした compact JSON、過去の `assistant.tool_calls` は `<|content_invoke_tool_json|>{"name":..,"args":{..}}`、`role:"tool"` は `name` か `tool_call_id` から関数名を引く）。モデル出力の `<|content_invoke_tool_json|>` ブロックを `tool_calls`（`id: call_…`、`arguments` は JSON 文字列）に変換し、`finish_reason:"tool_calls"`、非ストリーミングでは `content:null`。SSE は OpenAI と同じ `delta.tool_calls`（`id`/`type`/`name` と空 `arguments` のヘッダ chunk → `arguments` chunk）。
```bash
curl http://127.0.0.1:8089/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the weather in Tokyo?"}],
  "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
  "tool_choice": "auto"
}'
# → "message":{"role":"assistant","content":null,"reasoning_content":"...","tool_calls":[{"id":"call_…","type":"function",
#     "function":{"name":"get_weather","arguments":"{\"city\":\"Tokyo\"}"}}]},"finish_reason":"tool_calls"
# 2 ターン目: 返ってきた assistant メッセージと {"role":"tool","tool_call_id":"call_…","content":"{\"temp\":23}"} を足して再送
```
`tool_choice`: `"auto"`（既定）/ `"none"`（宣言しない・`tool_calls` を返さない）/ `"required"`（宣言 + 呼び出しを促す system 文）/ `{"type":"function","function":{"name":"foo"}}`（全ツール宣言を維持したまま末尾の system 文で `foo` の呼び出しを促すため Prefix Cache が維持される。未宣言の名前は 400）。`parallel_tool_calls:false` は最初の呼び出しで生成を止める。

**Structured Outputs**（`response_format`）: `{"type":"text"}`（既定）、`{"type":"json_object"}`、`{"type":"json_schema","json_schema":{"name":..,"schema":{..},"strict":true}}`。スキーマは `type`（union 配列含む）/ `properties` / `required` / `additionalProperties`（bool・スキーマ）/ `items` / `enum` / `const` / `anyOf` / `oneOf` / `allOf`（プロパティ・境界の積集合マージ）/ ローカル `$ref`（`#/$defs/…`・`#/definitions/…`・再帰）に加え、`minLength` / `maxLength`（コードポイント単位、UTF-8・エスケープ・サロゲートペア対応）、`minItems` / `maxItems`、`minProperties` / `maxProperties`、`minimum` / `maximum` / `exclusiveMinimum` / `exclusiveMaximum`（`integer` / `number`、境界付き数値は 10 進表記）、`format`（`date` / `time` / `date-time` / `uuid` / `email` / `ipv4` / `uri`、未知 `format` は無視）、`pattern`（ECMA-262 サブセット → dead-state 除去 DFA、状態上限 2048）に対応（`enum`/`const` は境界キーワードより優先、制約付き文字列は有効な UTF-8・単独サロゲート禁止）。
- 思考と分離: `<|content_thinking|>` 中は自由に考え（ターン終了トークンだけ禁止）、`<|content_text|>` に入った時点から JSON 文法でロジットをマスクする。ルート値が閉じるまで `<|end_message|>` は出せず、閉じた後は終了しか出せない。文法の指示文（スキーマ付き）も system メッセージで渡す
- マスクは厳密（無効トークンは決してサンプルされない）。先頭バイトでトークン群を絞ってから完全シミュレーションし、文字列内部は「`"`・`\`・制御文字を含まないトークン」を一括許可する。実測 0.56〜1.7 ms/トークン
- 該当リクエストだけホスト側でサンプリングする（単一系列は `decode_step` の logits、連続バッチは `decode_batch` の行ごとの logits 取得）。思考中は GPU がサンプルしたトークンが許可集合に入っていればそのまま採用する（厳密な棄却サンプリング）。単一系列の `--draft-model` 指定時もそのまま DSpark 投機デコードで動作する（greedy は非投機と完全一致、`temp > 0` はマスク済みターゲット分布に対する厳密棄却サンプリング）。指定のない通常リクエストの経路は変わらない
```bash
curl http://127.0.0.1:8089/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Profile of Maria, 29, engineer from Lisbon"}],
  "reasoning_effort": 0.7,
  "response_format": {"type": "json_schema", "json_schema": {"name": "profile", "strict": true, "schema": {
    "type": "object", "additionalProperties": false, "required": ["name", "age", "role"],
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"},
                   "role": {"type": "string", "enum": ["engineer", "designer"]}}}}}
}'
# → "content":"{\"name\":\"Maria\",\"age\":29,\"role\":\"engineer\"}"（reasoning_content も別に返る）
```

**その他**:
- `stop`: 文字列または最大 4 個の配列（chat は content チャネル、`/v1/completions` は本文に適用）。ストリーミングでも停止文字列の途中までを送らない（停止文字列の接頭辞になりうる末尾だけ保留）。一致したら手前までを返し `finish_reason:"stop"`
- `presence_penalty` / `frequency_penalty`（`[-2, 2]`）: 生成済みトークン（特殊トークン以外）に OpenAI と同じ加算ペナルティ。GPU 上でスロット毎の出現回数から softcap 後のロジットに適用し（`k_apply_penalties`、CUDA Graph 内でも回数・係数をデバイスから読む）、単一系列・連続バッチとも GPU サンプリングのまま（旧ホスト経路と出力はビット一致、単一系列の DSpark 併用時も verify 行ごとに厳密適用して投機デコード可能）。`response_format` 併用時はホスト側の TokenPolicy が適用する。0 のときは追加コストなし
- 受信側の `Transfer-Encoding: chunked`（上限 64 MiB、不正なフレーミングは 400）
- `seed`: DSpark の退避（`--draft-probe`）は受理数だけで決まるので、seed 付きのリクエストでも使う。`--max-batch > 1` では、次のように扱う。他のリクエストとまとめずに、単独のときと同じチャンクで prefill する。プレフィックスキャッシュは、seed 付きのリクエストが作ったものだけを復元する。temperature > 0 なら投機デコードをしない（単独のときだけ投機すると、乱数の引き方が他のリクエストの到着時刻で変わるため）。そのため、他のリクエストが同時に来ても、単独で送ったときと同じ応答になる。その代わり、同時に届いた seed 付きのリクエストは 1 件ずつ prefill するので、最初のトークンが遅れる（短いプロンプト 4 件の同時送信で、最初の本文が届くまでの中央値が 131 ms から 314 ms）。同じリクエストを続けて送ると、1 回目が保存したプロンプト全体のチェックポイントがキャッシュに残っている間は、それを丸ごと復元し、保存しておいた最初のトークンのロジットから選ぶので、1 回目と同じ応答になる。次の場合は同じになるとは限らない。
  - チェックポイントが追い出された後の再送（`--prefix-cache-slots` の枠、ホスト側の 3 GiB、paged の 32 エントリ）。そのとき残っている短い接頭辞から prefill し直す。
  - 先頭の 16 トークン以上を、それまでに来たプロンプトと共有するプロンプトの 1 回目。共有する位置で prefill を区切るか、残っている接頭辞を復元するので、それまでにどのプロンプトが来たかで応答が変わる。
  - paged K/V のブロックが足りず、生成が途中で打ち切られた場合（`finish_reason: "length"`）。
- `content: null`・テキスト / 画像 part 配列・`developer` ロール・`user` / `store` / `metadata` / `service_tier` を受け付ける。
- **Bearer 認証（`--api-key <key>`）＋ SSE 例外ガード**: `OPTIONS` と `GET`/`HEAD /health`（`/v1/health`）以外で `Authorization: Bearer <key>` を定数時間比較で検証（不正・欠落時は `401 Unauthorized` + `WWW-Authenticate: Bearer`）。また SSE 開始後の例外で 2 重の HTTP 応答を流さないようガードし、ストリーム途中の異常時はソケットを安全に切断する。
- **Prometheus メトリクス（`GET /metrics`）**: `text/plain; version=0.0.4; charset=utf-8` で稼働時間・エンドポイント／ステータス別リクエスト数・in-flight 数・アクティブ接続数・バッチスロット状況・トークン数・prefill/decode 累積秒数・Prefix/Vision キャッシュのヒット/ミス/使用量・DSpark 受理統計・GPU VRAM 使用量（CUDA 取得時）を出力。
- **`logprobs` / `top_logprobs` 返却**: `/v1/chat/completions`（`logprobs` bool + `top_logprobs` 0〜20、`content` チャネル対象、`bytes` 付き）および `/v1/completions`（`logprobs` 0〜20、`tokens` / `token_logprobs` / `top_logprobs` / `text_offset`）の非ストリーム・SSE 両対応（単発・連続バッチとも対応、単一系列の DSpark 併用時も verify ロジットから厳密計算して投機デコード可能）。
- **Vision 画像入力**（`--mmproj /path/to/mmproj.gguf`、`inkling2v` projector、GPU 常駐量子化対応: `F16`/`F32`/`BF16`/`Q8_0`/`Q6_K`/`Q5_K`/`Q4_K`/`Q4_0`/`IQ4_NL`/`IQ4_XS`/`MXFP4`/`NVFP4`、`F16` ~610 MiB / `Q8_0` ~328 MiB）:
  - Inkling 2 仕様準拠: アルファ透過の 8×8 チェッカーボード（`204`/`153`）合成、40px 単位（`patch=20 × merge=2`）のネイティブ解像度右・下パディング（`-1.0` fill）、CHW パッチ抽出、2D axial RoPE、Turing+ Tensor Core（`mma.sync m16n8k8`）タイル化双方向オンラインソフトマックス FlashAttention、2×2 空間マージ、LM `tok_norm` 後の直接埋め込み注入（既定 FP32 GEMM 累積、`--vision-fp16-accum` で ViT ブロック GEMM の FP16 累積を有効化）。量子化行列はブロック形式のまま GPU に保持し、GEMM 直前に共有スクラッチへ逆量子化する（`F16`/`F32`/`BF16` は無変換パス）。
  - JPEG の EXIF Orientation（1〜8）を自動補正（`stb_image` は EXIF を無視するため自前でパース。スマホ縦撮り写真も正しい向きでエンコーダに渡り、画像ハッシュも補正後の画素で計算）。
  - **超大画像の自動リサイズ（ダウンサンプリング）**: `kMaxPatches = 8192`（2048 LM トークン）を超える高解像度画像（4K スクリーンショット等）も HTTP 400 にせず、アスペクト比を維持した精密エリア平均ボックスフィルタで自動縮小（HTTP `/v1/chat/completions`・CLI `--image` 両対応、ハッシュも縮小後に再計算）。
  - CLI (`--mode run --mmproj ... --image a.png`)・DSpark 併用・HTTP `/v1/chat/completions`（`image_url` / `input_image` / `image` の `data:image/...;base64,...` URI、PNG/JPEG/BMP/GIF/WebP）・連続バッチ処理（`--max-batch`）・プレフィックスキャッシュ（画像ハッシュタグ付きで同解像度別画像の誤一致を防止）に対応。`--mmproj` 未指定時や `system`/`assistant` ロールは HTTP 400 を返す。
  - **外部 `http(s)://` 画像 URL（オプトイン: `--allow-image-urls`、`--image-url-timeout <1..120>` 既定 15 秒）**: 既定 OFF（`data:` URI 以外を HTTP 400 拒否）。有効時は `/health` に `"remote_image_urls": true` を返し、各ホップ（最大 5 リダイレクト）で `getaddrinfo` を 1 回だけ呼んで全解決 IP を検査し、非公開/ループバック/リンクローカル/CGNAT/ULA/IPv4-mapped/NAT64/6to4/Teredo 等が 1 つでも含まれれば接続前拒否（検証済み `sockaddr` へ直接接続し DNS リバインディングを防止）。OpenSSL TLS 検証（CA・SNI・ホスト名）・16 KiB ヘッダ上限・32 MiB ボディ上限・200 のみ・`image/*`/`octet-stream` 許可を強制する。
```bash
curl http://127.0.0.1:8089/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Count from 1 to 20"}],"stop":["11"],"stream":true}'
```

### 3. ベンチマーク & 整合性検証
```bash
# pp512 / tg128 ベンチマーク
CUDA_VISIBLE_DEVICES=1 ./build/inkling-engine \
  --model "$MAINLINE" --mode bench -p 512 -n 128 -r 3 --ctrl-dtype fp16

# 連続バッチ処理ベンチ: N 系列を P トークンずつ prefill し、G ステップ decode_batch
CUDA_VISIBLE_DEVICES=1 ./build/inkling-engine \
  --model "$MAINLINE" --mode bench-batch --max-batch 8 --batch 8 -p 128 -n 128 -r 2 --ctrl-dtype fp16
# 出力: B=8 | pp_total … t/s | decode_step … ms/step | per_seq … t/s | aggregate … t/s

# Mainline vs Unsloth + CUDA Graph ON vs OFF のロジット比較
CUDA_VISIBLE_DEVICES=1 ./build/inkling-engine \
  --mode compare-models --model "$MAINLINE" --model2 "$UNSLOTH" \
  --chat --prompt "Explain FlashAttention:" -n 1

# 改変モデルパラメータ・ステアリングの適用例
CUDA_VISIBLE_DEVICES=1 ./build/inkling-engine \
  --model "$MAINLINE" --mode run --ctrl-dtype fp16 \
  --loop-passes 2 --top-k 6 \
  --override-config '{"f_final_logit_softcapping":25.0}' \
  --steering-vec steer.bin --steering-layer 24 --steering-scale 0.5 \
  --prompt "Hello" --temp 0 -n 64
```

### 4. HuggingFace チェックポイント → Inkling GGUF 変換
```bash
python3 tools/hf_to_inkling_gguf.py /path/to/hf_checkpoint \
  --outtype q8_0 --arch auto --threads 8 --outfile custom-inkling.gguf
```
主なオプション:
`--outtype {bf16,f16,f32,q8_0}`, `--arch {auto,inkling2_loop,inkling2}`, `--num-hidden-layers`, `--core-start`, `--core-end`, `--num-loops`, `--num-experts`, `--num-experts-per-tok`, `--sliding-window`, `--shortconv-l-cache`, `--threads`, `--dry-run`。  
*(注: `hf_quant_config.json` を持つパック済み MXFP8 `mxfp8_nearest` / NVFP4 `nvfp4_nearest` エキスパートチェックポイントも、チャンク単位のストリーミング展開により事前 BF16 変換・`numpy`/`torch` なしで直接変換できます。)*

---

## RTX 2080 Ti (22GB) 実測ベンチマーク

モデル: `Inkling-2-Mini-UD-Q4_K_XL`（VRAM 使用量: Mainline/Unsloth 重み 16.36 GB + KV/作業領域 ~1.37 GB ≒ 17.72 GB / 22.0 GB（DSpark 併用ピーク 19.0 GiB は Stage 3B 計測））

### 全体比較（`-p 512 -n 128 -r 3` 等）
| 構成 | `pp512` | デコード速度 | 備考 |
|---|---:|---:|---|
| `llama.cpp` master（参考） | — | 37.28 t/s | ベースライン |
| `llama.cpp` `06f94e6`（参考） | 1501.46 t/s | 67.42 t/s | Mainline 形式のみ対応 |
| `inkling-engine` Mainline (`ctrl=f32`, CG ON) | 1959 t/s | **85.42 t/s** | `cos=1.00` 一致（短文） |
| `inkling-engine` Mainline (`ctrl=fp16`, CG ON, Stage 4A) | **2456.39 t/s** | **88.02 t/s** | `pp512` は Stage 3B 比 +25%、`06f94e6` 比 +64% |
| `inkling-engine` Unsloth (`ctrl=fp16`, CG ON, Stage 4A) | 2431.56 t/s | 87.82 t/s | Mainline と `cos=1.00000000` / `max_abs=0` |
| `inkling-engine` Mainline (`ctrl=fp16`, CG ON, Stage 3B) | 1959.20 t/s | 87.60 t/s | `pp512` は `06f94e6` 比 +31% |
| `inkling-engine` Mainline (`ctrl=fp16`, CG OFF) | 1944 t/s | 83.56 t/s | CUDA Graph 効果 |
| `inkling-engine` Unsloth (`ctrl=fp16`, CG ON) | 1942 t/s | **87.48 t/s** | `cos=1.00000000` / `max_abs=0` |
| `inkling-engine` 単発 `p=1` (`ctrl=fp16`) | — | **90.16 t/s** | プリフィル負荷なし |
| `inkling-engine` 実チャット非投機 (EN/JA, `n=64`) | — | **99.3〜99.4 t/s** | `--mode run` |
| `inkling-engine` + DSpark 適応 (EN, greedy, `n=64` / `n=128`) | — | **139.62 / 113.99 t/s** | 固定 D=3 `n=64`: **141.72 t/s**（非投機と 100% 一致） |
| `inkling-engine` + DSpark 適応 (JA, greedy, `n=64` / `n=128`) | — | **112.19 / 116.30 t/s** | 非投機と 100% 一致 |

コンテキスト長別・DSpark・連続バッチ・KV キャッシュ量子化・Paged KV・Vision などの日付つきの計測と検証の履歴は [docs/benchmarks.md](docs/benchmarks.md) にあります。

---

## ディレクトリ構成
- `docs/`: `optimizations.md`（主な最適化と機能の詳細）, `benchmarks.md`（日付つきの実測ベンチマークと検証の履歴）
- `include/inkling/`: `paged_kv.hpp`（Paged K/V のブロック・プレフィックス管理）, `gguf.hpp`, `config.hpp`, `tokenizer.hpp`, `weights.hpp`, `engine.hpp`, `dspark.hpp`, `sampling.hpp`, `server.hpp`, `server_auth.hpp`, `server_metrics.hpp`, `server_http.hpp`（HTTP/1.1 の受信・応答・SSE）, `server_common.hpp`（サーバの翻訳単位が共有する停止フラグ・生成の型・プレフィックスチェックポイントキャッシュ）, `server_generator.hpp`（単一系列の Generator）, `server_batch.hpp`（連続バッチの BatchScheduler）, `types.hpp`, `json.hpp`, `json_grammar.hpp`, `openai_api.hpp`, `logprobs.hpp`, `prefix_plan.hpp`（プレフィックスチェックポイントの配置計画）, `image_decode.hpp`, `stb_image_guard.hpp`（stb_image のチェック失敗を例外にし、確保済み領域を解放）, `image_fetch.hpp`, `vision.hpp`
- `src/`: `gguf.cpp`, `config.cpp`, `tokenizer.cpp`, `weights.cpp`, `engine.cpp`, `dspark.cpp`, `sampling.cpp`, `server.cpp`（OpenAI ハンドラ・接続処理・accept ループ）, `server_http.cpp`, `server_common.cpp`, `server_generator.cpp`, `server_batch.cpp`, `json.cpp`（JSON DOM / Python 互換 dump）, `json_grammar.cpp`（JSON Schema 文法・トークンマスク）, `openai_api.cpp`（リクエスト解析・チャネル分割・stop・chunked・ホストサンプリング）, `logprobs.cpp`, `image_decode.cpp`, `image_fetch.cpp`, `stb_image_impl.cpp`, `vision.cpp`, `main.cpp`
- `src/kernels/`: `common.cuh`, `kernels.cuh`, `kv_quant.cuh`, `repack.cu`, `gemv_quant.cu`, `gemm_prefill.cu`, `inkling_ops.cu`, `flash_attn.cu`, `moe.cu`, `moe_prefill.cu`, `sampler.cu`, `dspark_kernels.cu`, `dspark_kernels.cuh`, `vision_kernels.cu`, `vision_kernels.cuh`
- `tests/`: `test_kernels.cu`, `test_server_api.cpp`, `test_paths.hpp`（テストが読むモデルのパス）, `test_paged_kv.hpp`, `test_server_auth.hpp`, `test_server_metrics.hpp`, `test_logprobs.hpp`, `test_prefix_plan.hpp`, `test_exif_orientation.hpp`, `test_image_resize.hpp`, `test_image_fetch.hpp`, `test_json_grammar_ext.hpp`, `test_stbi_guard.hpp`, `test_hf_to_inkling_gguf.py`, `lsan_cuda.supp`（ASan ビルドで NVIDIA ドライバ内部のリーク報告を抑制）
- `third_party/`: `stb_image.h`
- `tools/`: `hf_to_inkling_gguf.py`, `verify_multimodal_llama_cpp.py`

---

## ライセンス

Copyright 2026 nakake

[Apache License 2.0](LICENSE) で提供します。同梱の `third_party/stb_image.h` は MIT License とパブリックドメインのデュアルライセンスで、条文は同ファイルの末尾にあります。
