# OpenAI 互換サーバ詳細 (`--mode serve`)

`sumer-inkling2-mini-2080ti22g` は外部 HTTP ライブラリを使わず POSIX ソケットのみで OpenAI 互換の HTTP/1.1 + SSE サーバを提供します。Open WebUI・Cline・Roo Code・LangChain・OpenAI SDK などからそのまま接続できます。

`/health` はサーバ構成に応じて `"tools":true,"structured_outputs":true,"vision":true|false` や `"speculative":true` などのステータスを返します。

---

## 起動例

```bash
# 基本構成
./build/sumer-inkling2-mini-2080ti22g \
  --model "$MODEL" --mode serve --host 127.0.0.1 --port 8089 --ctrl-dtype fp16

# 投機的デコード付き（DSpark / DFlash2。greedy / temp > 0、ストリーム / 非ストリーム対応）
./build/sumer-inkling2-mini-2080ti22g \
  --model "$MODEL" --draft-model "$DRAFT" --mode serve --port 8089 --ctrl-dtype fp16

# 連続バッチ処理サーバ（既定で Paged K/V、--ctx 16384 --chunk 256）
./build/sumer-inkling2-mini-2080ti22g \
  --model "$MODEL" --mode serve --port 8089 --ctrl-dtype fp16 --max-batch 16
```

---

## 連続バッチ処理・Paged K/V・KV キャッシュ量子化

### 連続バッチ処理（`--max-batch 2..32`）

同時リクエストを空きスロットへ割り当て（満杯なら待ち行列）、1 ステップごとに「新規リクエストのチャンク prefill → 全デコード中スロットの `decode_batch`」を実行します。トークンはリクエストごとのキューで接続スレッドへ渡されるため、ソケット I/O は GPU ループをブロックしません。クライアント切断や停止シーケンス一致でスロットは次ステップに解放されます。

- `--draft-model` 併用時は、アクティブ 1 系列のあいだは自動的に投機的デコードで低遅延化し、複数同時リクエスト時は連続バッチへ自動切替します（`/health` は `"speculative": true`）。

### Paged K/V（`--paged-kv` / `--no-paged-kv`）

- `--max-batch > 1` で既定 ON。K/V を 16 トークン単位のブロックプールに配置し、プレフィックス共有は K/V をコピーせずブロック参照で行います。
- `--kv-pool-mb <n>`: プール容量（既定 `0` = 他バッファ確保後の空き VRAM − 512 MiB、上限は `--max-batch × --ctx` 分）。
- `--ctx` の既定値は単一系列と同じ 16384（1 系列がプールを使える上限）になります。
- `--prefix-cache-slots 0` でプレフィックス共有を無効化できます（GPU 上のエントリは最大 32、ブロック不足時は LRU で追い出し）。
- `--draft-model` 併用時は自動で 1600 MiB を追加予約してプールを確保し、ロールバック時は末尾ブロックを解放します。
- `/health` に `"paged_kv":{"full_used":...,"full_cached":...,"full_total":...,"swa_used":...,"swa_cached":...,"swa_total":...}`、`/metrics` に `inkling_kv_blocks_{used,cached,total}{pool="full"|"swa"}` が出力されます。

### KV キャッシュ量子化（`--kv-dtype f16|int8|int4`）

単一系列・連続バッチ・投機的デコード・プレフィックスキャッシュすべてで利用できます。

- 別名: `fp16` → `f16`、`q8` / `q8_0` → `int8`、`q4` / `q4_0` → `int4`。
- `head_dim` が 32 の倍数でないモデルで `int8` / `int4` を指定するとエラーになります。

```bash
# 16 スロット × 4096（int8）/ 8192（int4）
./build/sumer-inkling2-mini-2080ti22g \
  --model "$MODEL" --mode serve --port 8089 --ctrl-dtype fp16 \
  --max-batch 16 --kv-dtype int8 --ctx 4096 --chunk 256

# 単一系列の長文脈（RTX 2080 Ti 22GB では int8 で 196608、int4 で 327680 まで収容可能）
./build/sumer-inkling2-mini-2080ti22g \
  --model "$MODEL" --mode run --ctrl-dtype fp16 --kv-dtype int4 --ctx 327680 --chunk 256 --prompt "..."
```

`--max-batch > 1 --no-paged-kv` で `--ctx` を省略したときの既定値（Paged K/V 有効時は 16384）:

| `--max-batch` | `f16` | `int8` | `int4` |
|---:|---:|---:|---:|
| 2〜8 | 4096 | 8192 | 16384 |
| 9〜16 | 1024 | 4096 | 8192 |
| 17〜32 | 512 | 1024 | 4096 |

### プレフィックスキャッシュ（`--prefix-cache-slots`、既定 4）

任意長のチェックポイント（前ターンのプロンプト全体・直近プロンプトとの共通接頭辞）を再利用します（`--prefix-cache-slots 0` で無効）。同じプロンプトの再送では、プロンプト全体のチェックポイントを丸ごと復元して保存済みロジットから最初のトークンを選ぶため、prefill を行いません（`cached_tokens` はプロンプト全長）。

- ホスト側は合計 3 GiB（pinned）まで保持します。
- 応答の `usage.prompt_tokens_details.cached_tokens` にキャッシュヒットしたトークン数が入ります。

---

## Tool Calling

`tools` / `tool_choice` / `parallel_tool_calls` に対応しています。

- プロンプトは GGUF の `tokenizer.chat_template` と同一の形式で組み立てます（`tool_declare` はキーを再帰ソートした compact JSON、過去の `assistant.tool_calls` は `<|content_invoke_tool_json|>{"name":..,"args":{..}}`、`role:"tool"` は `name` または `tool_call_id` から関数名を解決）。
- モデル出力の `<|content_invoke_tool_json|>` ブロックを `tool_calls`（`id: call_…`、`arguments` は JSON 文字列）へ変換し、`finish_reason: "tool_calls"` を返します（非ストリーミング時は `content: null`）。SSE は OpenAI 互換の `delta.tool_calls` を返します。
- `tool_choice`:
  - `"auto"`（既定）
  - `"none"`（宣言せず `tool_calls` も返さない）
  - `"required"`（宣言 + 呼び出しを促す system 文）
  - `{"type":"function","function":{"name":"foo"}}`（全ツール宣言を維持したまま末尾の system 文で `foo` を指定するため、プレフィックスキャッシュが維持されます。未宣言の名前は HTTP 400）
- `parallel_tool_calls: false` で最初の呼び出し完了時に生成を停止します。

```bash
curl http://127.0.0.1:8089/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the weather in Tokyo?"}],
  "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
  "tool_choice": "auto"
}'
```

---

## Structured Outputs (`response_format`)

`{"type":"text"}`（既定）、`{"type":"json_object"}`、`{"type":"json_schema","json_schema":{"name":..,"schema":{..},"strict":true}}` に対応しています。

- **対応スキーマキーワード**: `type`（union 配列含む）/ `properties` / `required` / `additionalProperties`（bool・スキーマ）/ `items` / `enum` / `const` / `anyOf` / `oneOf` / `allOf`（プロパティ・境界の積集合マージ）/ ローカル `$ref`（`#/$defs/…`・`#/definitions/…`・再帰）/ `minLength` / `maxLength`（コードポイント単位、UTF-8・エスケープ・サロゲートペア対応）/ `minItems` / `maxItems` / `minProperties` / `maxProperties` / `minimum` / `maximum` / `exclusiveMinimum` / `exclusiveMaximum`（`integer` / `number`、境界付き数値は 10 進表記）/ `format`（`date` / `time` / `date-time` / `uuid` / `email` / `ipv4` / `uri`、未知 `format` は無視）/ `pattern`（ECMA-262 サブセット → dead-state 除去 DFA、状態上限 2048）。`enum`/`const` は境界キーワードより優先され、制約付き文字列は有効な UTF-8（単独サロゲート禁止）を強制します。
- **思考チャネルとの分離**: `<|content_thinking|>` 中は自由に思考し（ターン終了トークンのみ禁止）、`<|content_text|>` に入った時点から JSON 文法でロジットをマスクします。ルート値が閉じるまで `<|end_message|>` を禁止し、閉じた後は終了トークンのみ許可します。
- **厳密マスク**: 無効トークンは決してサンプルされません（実測 0.56〜1.7 ms/トークン）。単一系列の `--draft-model` 指定時もそのまま投機的デコードで動作します（greedy は非投機と完全一致、`temp > 0` はマスク済みターゲット分布に対する厳密棄却サンプリング）。指定のない通常リクエストの経路には影響しません。

```bash
curl http://127.0.0.1:8089/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Profile of Maria, 29, engineer from Lisbon"}],
  "reasoning_effort": 0.7,
  "response_format": {"type": "json_schema", "json_schema": {"name": "profile", "strict": true, "schema": {
    "type": "object", "additionalProperties": false, "required": ["name", "age", "role"],
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"},
                   "role": {"type": "string", "enum": ["engineer", "designer"]}}}}}
}'
```

---

## Vision 画像入力 (`--mmproj`)

`--mmproj /path/to/mmproj.gguf`（`inkling2v` projector）を指定すると、CLI（`--mode run --image a.png`）および HTTP `/v1/chat/completions` の両方で画像入力が有効になります。

- **対応量子化形式**（GPU 常駐）: `F16` / `F32` / `BF16` / `Q8_0` / `Q6_K` / `Q5_K` / `Q4_K` / `Q4_0` / `IQ4_NL` / `IQ4_XS` / `MXFP4` / `NVFP4`（`F16` 約 610 MiB、`Q8_0` 約 328 MiB）。既定は FP32 GEMM 累積で、`--vision-fp16-accum` を付けると ViT ブロック GEMM の FP16 累積を有効化します。
- **前処理・エンコーダ**: アルファ透過の 8×8 チェッカーボード（`204`/`153`）合成、40px 単位の右・下パディング（`-1.0` fill）、CHW パッチ抽出、2D axial RoPE、Turing+ Tensor Core（`mma.sync m16n8k8`）タイル化双方向 FlashAttention、2×2 空間マージ、LM `tok_norm` 後の直接埋め込み注入。
- **JPEG EXIF Orientation 自動補正**: Orientation 1〜8 を自前パースして正しい向きに補正します（画像ハッシュも補正後の画素で計算）。
- **超大画像の自動リサイズ**: `kMaxPatches = 8192`（2048 LM トークン）を超える高解像度画像もエラーにせず、アスペクト比を維持したエリア平均ボックスフィルタで自動縮小します。
- **入力形式**: `image_url` / `input_image` / `image` の `data:image/...;base64,...` URI（PNG/JPEG/BMP/GIF/WebP）。連続バッチ・投機的デコード・プレフィックスキャッシュ（画像ハッシュタグ付き）すべてに対応します。`--mmproj` 未指定時や `system`/`assistant` ロールへの画像指定は HTTP 400 を返します。
- **外部 `http(s)://` 画像 URL（オプトイン）**: 既定 OFF（`data:` URI 以外を HTTP 400 拒否）。`--allow-image-urls`（タイムアウト `--image-url-timeout <1..120>` 既定 15 秒）で有効化でき、`/health` に `"remote_image_urls": true` を返します。SSRF 防御として各ホップ（最大 5 リダイレクト）で `getaddrinfo` の全解決 IP を検査し、非公開・ループバック・リンクローカル・CGNAT・ULA・IPv4-mapped・NAT64・6to4・Teredo 等が 1 つでも含まれれば接続前に拒否します（検証済み `sockaddr` へ直接接続し DNS リバインディングを防止）。OpenSSL TLS 検証（CA・SNI・ホスト名）、16 KiB ヘッダ上限、32 MiB ボディ上限、HTTP 200 のみ、`image/*` / `octet-stream` 許可を強制します。

---

## その他の API・運用機能

- **`stop`**: 文字列または最大 4 個の配列（chat は content チャネル、`/v1/completions` は本文に適用）。SSE でも停止文字列の接頭辞になりうる末尾のみ保留し、一致時は手前まで返して `finish_reason: "stop"`。
- **`presence_penalty` / `frequency_penalty`（`[-2, 2]`）**: 生成済みトークン（特殊トークン以外）に OpenAI と同じ加算ペナルティを GPU 上で適用（単一系列・連続バッチ・DSpark 併用対応、0 のときは追加コストなし）。`response_format` 併用時はホスト側の TokenPolicy が適用します。
- **`logprobs` / `top_logprobs`**: `/v1/chat/completions`（`logprobs` bool + `top_logprobs` 0〜20、`content` チャネル対象、`bytes` 付き）および `/v1/completions`（`logprobs` 0〜20）の非ストリーム・SSE 両対応（単発・連続バッチ・DSpark 併用対応）。
- **受信側 `Transfer-Encoding: chunked`**: 上限 64 MiB、不正なフレーミングは HTTP 400。
- **互換フィールド**: `content: null`・テキスト / 画像 part 配列・`developer` ロール・`user` / `store` / `metadata` / `service_tier` を受け付けます。
- **Bearer 認証（`--api-key <key>`）＋ SSE 例外ガード**: `OPTIONS` と `GET`/`HEAD /health`（`/v1/health`）以外で `Authorization: Bearer <key>` を定数時間比較で検証（不正・欠落時は `401 Unauthorized` + `WWW-Authenticate: Bearer`）。SSE 開始後の例外で 2 重 HTTP 応答を送らないようガードし、異常時は安全に切断します。
- **Prometheus メトリクス（`GET /metrics`）**: `text/plain; version=0.0.4; charset=utf-8` で稼働時間・エンドポイント/ステータス別リクエスト数・in-flight 数・アクティブ接続数・バッチスロット状況・トークン数・prefill/decode 累積秒数・Prefix/Vision キャッシュのヒット/ミス/使用量・投機受理統計・GPU VRAM 使用量を出力します。

### `seed` の再現性について

投機デコードの退避判定（`--draft-probe`）は受理数のみで決まるため、`seed` 付きリクエストでも利用されます。`--max-batch > 1` では、他リクエストとまとめずに単独時と同じチャンクで prefill し、`seed` 付きリクエストが作成したプレフィックスキャッシュのみを復元します（`temperature > 0` では投機デコードを無効化）。これにより同時リクエストがあっても単独送信時と同じ応答になります（ただし同時着信した `seed` 付きリクエストは 1 件ずつ prefill するため TTFT が延びます）。

なお、以下の場合は同一応答にならないことがあります。
- チェックポイントがキャッシュから追い出された後の再送（`--prefix-cache-slots`、ホスト側 3 GiB、Paged の 32 エントリ上限）。
- 先頭 16 トークン以上を既存プロンプトと共有するプロンプトの初回送信（共有位置で prefill が区切られるため）。
- Paged K/V のブロック不足で生成が途中打ち切り（`finish_reason: "length"`）になった場合。
