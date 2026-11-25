# `inkling-engine` — RTX 2080 Ti (22GB) 向け専用 Inkling 2 高速 CUDA 推論エンジン

NVIDIA GeForce RTX 2080 Ti (22GB / Turing `sm_75`) 向けにスクラッチ（C++20 + CUDA）で開発した、**Inkling 2** アーキテクチャ専用の高スループット推論エンジンです。

Mainline 形式（`inkling2_loop`）・Unsloth 形式（`inkling2` + `num_loops`）・非ループ形式（`inkling2`）の GGUF を無改造で自動判別してロードでき、さらにランタイム改変パラメータ（`--loop-passes`, `--top-k`, `--override-config`, `--steering-vec`）、DSpark 投機的デコード、OpenAI 互換 HTTP/SSE サーバ、HuggingFace Safetensors → GGUF v3 変換スクリプトを備えています。

---

## 主な最適化と機能

- **モデルフォーマット統合対応**: `inkling2_loop`（Mainline）、`inkling2`（Unsloth 形式：`loop_res_query` / `loop_kv_res_query` の自動リマップ対応）、および非ループモデルの 3 形式に対応。
- **SoA リパック＋融合 CUDA カーネル**:
  - ロード時に `Q8_0` / `NVFP4` を Struct-of-Arrays（`SOA_Q8_0`, `SOA_NVFP4`）へ変換し、`__dp4a`＋共有メモリ `Q8_1` 活性化と算術 UE4M3 スケール復元で実効メモリ帯域を引き上げ。
  - **オンライン RelPos + Dynamic Zero-Sink GQA FlashAttention**: 巨大な `kq_mask` 中間テンソルを排除し、`sigmoid(gate) * attn_out + Q8_1` 量子化まで融合。
  - **ループ制御融合 & 独立出力バッファ**: `DepthAttn`（`pass > 0` の `msg` をパス先頭で一括計算）、2 段階ループ制御（`down` + `gain_forget` + `RMSNorm` + `Q8_1`、プリフィル時は cuBLAS SGEMM）、QKV ポスト処理（L2 クリップ・log-scale `tau`・動的/静的 short-conv・KV 書込、プリフィル時はトークン並列 FIR conv）、`Wo + post-conv` 等を融合し、起動数を約 800 → 536 回/トークンへ削減（単一 CUDA Graph 対応、Stochastic サンプリング含む）。
  - **高速 MoE（Decode / Prefill）**: マルチ CTA 融合ルータ Top-K、`Gate+Up+SITU -> Q8_1`（SoA＋先読み）、L2 常駐 `Down + weighted-reduce + ffn_post_conv + residual` 融合（先読み）、およびプリフィル向けエキスパート・グループ化テンソルコアカーネル（`mma.sync m16n8k8`、FP16 累積を 64 積ごとに FP32 へフラッシュ、down 入力は 2^-8 事前スケールでオーバーフロー回避、全パディング n8 タイルの MMA 省略、[moe_prefill.cu](src/kernels/moe_prefill.cu)）。
  - **タイル化プリフィル Attention**（B > 16）: 16 クエリトークン × GQA 3 ヘッドで 32 キーの K/V タイルを共有メモリに 1 回だけ読み、`QK^T` / `PV` を `mma.sync`（Q / P は FP16 hi+lo 分割で FP32 相当精度）、オンライン RelPos・動的 sink・SWA リング・ゼロ sink シード・`sigmoid(gate)` を融合（[flash_attn.cu](src/kernels/flash_attn.cu)）。
  - **プリフィル GEMM**: cuBLAS を `CUBLAS_COMPUTE_16F`（GeForce Turing の全速テンソルコア）で実行、重み dequant / f32→f16 変換はベクトル化（ビット一致）。`--prefill-fp32-accum` で MoE / cuBLAS とも FP32 累積に戻せる。
  - **マルチ CTA GPU 確率サンプラ**（B=1, `temp > 0`）: softcap+最大値（64 CTA）→ exp 和＋候補圧縮 or Gumbel-max（64 CTA）→ 候補のバイトニックソートで `build_target_dist` と同じ `top_k → min_p → top_p` の厳密カット（1 CTA）。候補不足（平坦分布）時だけ二分探索フォールバックが動く。固定起動で CUDA Graph にそのまま入る（[sampler.cu](src/kernels/sampler.cu)）。
- **DSpark 投機的デコード**（`--draft-model`、`run` / `serve` 両対応）:
  - greedy は非投機と **100% トークン一致**（KV / short-conv 状態の正確なロールバック付き）。
  - `temp > 0` は厳密な投機的棄却サンプリング（Leviathan et al.）。ターゲット分布 `p` は `sample_host` と同じ `temperature → top_k → min_p → top_p`、ドラフト分布 `q` は候補 64 個上の同条件の分布、棄却時は全語彙の `max(0, p - q)` から再サンプル（[sampling.hpp](include/inkling/sampling.hpp)）。
  - **適応ドラフト長**: スロット毎の確信度（候補上の softmax 最大値）の累積積が `--draft-conf` 未満になった所で打ち切り、確信できる接頭辞だけを検証。さらに実測 t/s の EWMA で「投機 < 0.9 × 通常デコード」が続く区間は通常デコードへ退避し、8 ステップ毎に 4 ステップ試行して自動復帰。
  - **ドラフト高速化**（4.11 → 2.5 ms/step, D=3）: QKV / Gate+Up / K_ctx+V_ctx の重み縦積み（追加 VRAM なし）、Q/K 正規化＋RoPE＋KV 書込の融合、残差加算＋RMSNorm＋Q8_1 の融合、注意出力の Q8_1 融合、最終層は予測行（D 行）だけ計算、draft / 小 inject の CUDA Graph 化（位置・アンカーはデバイス側 `DraftCtl` から読む）。`k_draft_attn_dev` は 16 バイトベクトルロード・3 ヘッド GQA 共有・CUDA Graph 安全な固定 4 分割 Split-K に対応し、長文脈（10.6k）の draft を `3.54 → 2.80 ms/step`（−21%）へ短縮。
  - **低ランク Markov ヘッド**: `P = LM · W_ho`（201k × 256, Q8_0 51 MB）をロード時に事前計算し、スロット毎の 463 MB LM ヘッド再計算を 51 MB の GEMV に置換。全語彙・厳密なまま（受理率は従来の厳密版と同等）。
- **OpenAI 互換 HTTP/1.1 + SSE サーバ**: POSIX ソケットのみで `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`（`<|content_thinking|>` → `reasoning_content` 分離、SSE ストリーミング）を提供。`--draft-model` 指定時は全リクエストを投機デコード（`/health` に `"speculative": true`）。
  - **任意長プレフィックスキャッシュ**（`--prefix-cache-slots`, 既定 4）: プロンプトの任意位置の状態（Full 層 KV 全位置・SWA 層 KV 直近 `n_swa`・short-conv、DSpark 文脈 KV と extra feature）を pinned ホストメモリに保存し、次のリクエストがその接頭辞を共有すれば復元して残りだけ prefill。どこで取るかは [prefix_plan.hpp](include/inkling/prefix_plan.hpp) が決める（単一系列・連続バッチ共通）:
    - **プロンプト全体**（長さ `L`）: 次のターンのチャットが丸ごと再利用する（Turn 1 が 700 トークンなら Turn 2 は `cached_tokens=700`）。単一系列では生成後に snapshot から保存（SWA リングが上書きされない範囲なら TTFT に乗らない）、連続バッチでは最初のトークンを返した後に保存。
    - **直近プロンプトとの共通接頭辞**（長さ `K`）: 直近 16 件のプロンプト（トークンと画像タグのみ）との最長共通接頭辞を求め、今回のプロンプトの途中で分岐していれば prefill を `K` で区切ってその場で保存する。共通 system / tool プロンプト（A → B → C の 3 件目から system 部分を復元）や、同一プロンプトの再送（`K = L - 1` で 3 回目から最後の 1 トークンだけ prefill）に効く。画像スパンの途中では切らず、画像ハッシュが違えばそこで止める。キャッシュが 1 スロットなら `K` だけを残す。
    - 復元後の prefill は同じ位置で分割した prefill とビット一致する。ただし分割で以降のチャンク境界がキャッシュ無しとずれるため、キャッシュ無しとはチャンク形状の違いによる丸め差がある（チャンク 512 のキャッシュ無し prefill 自体がトークン逐次デコードと同程度に離れている。`test_kernels` の反復プロンプトで cos 0.96〜0.996、自然文で 0.996 以上、argmax 一致）。チェックポイントが 512 の倍数の位置なら従来どおりビット一致。`usage.prompt_tokens_details.cached_tokens` で報告。
- **連続バッチ処理（Stage 4B, `--max-batch N`, N ≤ 32）**: スロット毎に独立した KV（`[max_batch, cache_len, kv_dim]`）と short-conv 状態（`[max_batch, n_steps, …]`）を持ち、`decode_batch` で最大 32 系列を 1 フォワードでデコード。各行は自分の位置・スロットで QKV ポスト処理（`k_qkv_post_proj_slots`）、GQA attention（slot 対応 `k_attn_gqa`）、`Wo + attn_post_conv` / `MoE + ffn_post_conv`（slot 対応エピローグ）を行い、16 行までは `decode_step` とビット一致（4 系列同時 vs 単独で 96/96 トークン一致、temp 0.7 行を含む）。MoE は系列間でエキスパートを重複排除（1 エキスパート最大 4 トークンのエントリ、[moe.cu](src/kernels/moe.cu) `k_moe_route_groups`）。さらに `k_gemv_soa_q8_0` の K-タイリング、`k_moe_down_dedup` の動的 shared memory 化＋並列 `SLOTS` エピローグ、全行 greedy 時のバッチ化サンプラにより `B=32` で 500+ t/s を達成。`--mode serve` では 1 GPU ワーカースレッドのスケジューラがスロット割当・チャンク単位 prefill のインターリーブ・バッチデコード・SSE 切断キャンセル・スロット対応プレフィックスキャッシュを行う。`max_batch = 1` は従来経路のまま（追加 VRAM なし、CUDA Graph、DSpark）。
- **Packed Prefill（`InklingEngine::prefill_slots_packed`）**: 複数スロットの prefill チャンクを 1 フォワード（合計 `≤ prefill_chunk` 行）にまとめる。トークン単位の処理（DepthAttn・RMSNorm・ループ制御・QKV / sink / conv-tap 射影・`Wo`・MoE ルータとエキスパート・LM ヘッド）は全行で 1 回、系列の状態を持つ 4 つ（K/V short-conv + キャッシュ書込 `launch_qkv_post_proj`、attention、`attn_post_conv`、`ffn_post_conv`）だけをセグメント毎にそのスロットの KV / conv 状態で回す（MoE は `PackedConvSeg` を受けて全行の縮約後にセグメント毎の post-conv）。LM ヘッドは `want_last_logits` のセグメント末尾行だけ。`EmbedOverride`（Vision）もセグメント内オフセットのまま使える。1 セグメントなら `prefill_slot_chunk` そのもの。サーバの `prefill_step` は prefill 中のジョブを受付順に `prefill_chunk` トークンまで詰め、最初のトークンを全ジョブ分返してから（プロンプト末尾の）チェックポイントを取る。同じ系列を別スロット・別の行オフセットに詰めると logits・後続デコードがビット一致（全 KV 型・`B ≤ 8 / ≤ 16 / > 16` の各経路）。単独チャンクとは B に依存する GEMM / MoE 経路の違いだけずれる（argmax 一致、cos 0.995〜0.9999。単独 prefill をチャンク分割し直したときのずれと同程度）。
- **KV キャッシュ量子化（Stage 5, `--kv-dtype f16|int8|int4`）**: 本体 48 論理層の K/V を 32 要素グループ単位で量子化。`int8` は対称 `[-127, 127]` + グループ毎 `half` スケール（1 行 1088 B = f16 の 53.1%）、`int4` は非対称 `[0, 15]` + グループ毎 `half2(scale, min)`（640 B = 31.25%）。1 トークン行は `[データ | スケール]` の自己完結バイト列で、スロット・SWA リング・プレフィックスチェックポイントは行バイト数だけで扱う。書込は `k_qkv_post_proj*` の 1 ワープ反復 = 1 グループ（`warp_reduce_max` / `min`、共有メモリ不要）、読出は `k_attn_gqa` の 1 レーン（16 要素）が 1 グループ内に収まりスケール・`min` 括り出し（`q_sum` / `v_bias`）＋ log2 `exp2f` で高速化し、長文脈（8192 以上）では GQA 共有 + 16 split により `int8/int4` 32k で +4.1〜4.6% 向上。タイル化プリフィルは `kv_load8_h` の `i8x4_to_half2x2` / FP16 ビット差し込みで共有メモリ読込時だけ FP16 に戻す。量子化ロジックは [kv_quant.cuh](src/kernels/kv_quant.cuh) の 1 箇所。全カーネルが `KVCacheType` のテンプレート引数で分岐するので、既定 `f16` は従来とビット一致・追加分岐なし。DSpark のドラフト KV は f16 のまま。
- **Paged KV + GPU 常駐プレフィックス共有（`--paged-kv`、`--max-batch > 1` で既定 ON）**: 全論理層の K/V を 16 トークン単位のブロックプール（Full 層用と SWA 層用の 2 プール）に置き、スロット毎のブロックテーブルで引く。`max_batch × ctx` の静的確保をやめ、1 本の長い系列が短い系列の残したブロックを使える。SWA 層は窓を出たブロックを即プールに返す（スロット毎のリング `(n_swa + max(64, chunk) − 1) / 16 + 2` ブロック）。プレフィックスキャッシュは GPU 上のブロック参照（`cache_ref`）と short-conv スナップショット（約 3.5 MiB、pinned ホスト）だけで持ち、登録・復元とも K/V を 1 バイトもコピーしない。共有ブロックの途中から書くときだけ、その部分ブロックを 1 カーネル（`launch_kv_copy_block`）でコピーする（copy-on-write）。完全なブロックは連鎖ハッシュ（トークン + 画像タグ）で重複排除。プール不足時は LRU でプレフィックスを追い出し、スケジューラは空き + 追い出し可能ブロックで受付を判断する。管理部は CUDA 非依存の [paged_kv.hpp](include/inkling/paged_kv.hpp)。`--no-paged-kv` と `max_batch = 1` は従来経路のまま（ビット一致）。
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

# テスト 3 本をまとめて実行（GPU は ctest に渡す CUDA_VISIBLE_DEVICES で選ぶ）
CUDA_VISIBLE_DEVICES=1 ctest --test-dir build --output-on-failure
# GPU を使わない 2 本（test_server_api・HF → GGUF 変換）だけ実行
ctest --test-dir build -L host --output-on-failure

# 単体カーネル精度・帯域テスト
CUDA_VISIBLE_DEVICES=1 ./build/test_kernels   # 278 項目（実モデルがあれば prefill 競合 / verify logits / プレフィックス復元（512 境界・任意長・DSpark 文脈） / 連続バッチ / Packed Prefill / KV 量子化 / Paged K/V / 長文脈ビット一致 / DSpark（Graph・ペナルティ・logprobs・json_schema 整合性・Paged K/V・連続バッチ併用）/ Tensor Core ViT Attention・量子化 mmproj 統合テストも実行）
# OpenAI API 層のホスト側テスト（GPU 不使用。トークナイザ読み込みにモデル GGUF を使う。引数があればそのファイル）
./build/test_server_api                         # 1103 項目: chat template / tool_calls / JSON 文法（範囲・format・pattern）/ stop / chunked / Bearer 認証・SSE ガード / /metrics / logprobs / Vision API・画像デコード・JPEG EXIF Orientation・超大画像自動リサイズ・外部 http(s):// URL・SSRF 防御 / プレフィックスチェックポイント計画 / paged K/V
# HF → GGUF 変換スクリプト単体テスト（標準ライブラリのみ）
python3 -m unittest -v tests/test_hf_to_inkling_gguf.py   # 27 項目: MXFP8/NVFP4 パック済みエキスパート変換・BF16 回帰・エラー検証
```

テストが読むモデルは、環境変数 `INKLING_TEST_MODEL`（無ければ `INKLING_MODEL`）・`INKLING_TEST_DRAFT`・`INKLING_TEST_MMPROJ` を優先し、未設定なら CMake のキャッシュ変数 `INKLING_TEST_MODEL_DIR`（既定 `~/models/Inkling-2-Mini`。`cmake -B build -DINKLING_TEST_MODEL_DIR=...` で変更）の `Inkling-2-Mini-UD-Q4_K_XL.gguf`・`dspark-Inkling-2-Mini-Q8_0.gguf`・`mmproj-F16.gguf` を使う。ファイルが無いテストは SKIP と表示し、最後の集計行にスキップ件数を出す。

---

## CLI 使い方

### 1. テキスト生成 (`--mode run`)
```bash
MAINLINE="/path/to/Inkling-2-Mini-UD-Q4_K_XL.gguf_file"
DSPARK="/path/to/dspark-Inkling-2-Mini-Q8_0.gguf"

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

DSpark 関連オプション:

| オプション | 既定 | 説明 |
|---|---|---|
| `--draft-n <int>` | 3 | 1 ブロックの最大ドラフト数 |
| `--draft-adaptive` / `--no-draft-adaptive` | on | 確信度による打ち切り＋通常デコードへの退避 |
| `--draft-conf <float>` | 0.45 | 確信度の累積積がこの値以上のスロットまで検証 |
| `--draft-probe <int>` | 8 | 退避中、何ステップ毎に投機を試すか（0 で退避しない。退避は実測速度で決まるので、同じ `--seed` の出力を実行ごとに揃えたいときは 0） |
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

同時リクエストは空きスロットへ割り当てられ（満杯なら待ち行列）、1 ステップごとに「新規リクエストのチャンク prefill 1 個 → 全デコード中スロットの `decode_batch`」を回す（デコード中の系列がいない間は 1 チャンク分のトークン数まで prefill を続ける）。トークンはリクエスト毎のキューで接続スレッドへ渡し、ソケット I/O は GPU ループを止めない。クライアント切断・停止シーケンスでスロットは次ステップで解放。プレフィックスキャッシュは計画した長さ（共通接頭辞 `K` / プロンプト全体 `L`）でチャンクを区切り、その位置に達した時点でそのスロットから取得する（`L` は最初のトークンを返した後）。

プレフィックスキャッシュ（既定 4 スロット、`--prefix-cache-slots 0` で無効）は任意長のチェックポイント（前ターンのプロンプト全体・直近プロンプトとの共通接頭辞）を再利用する。ログは `prompt=1908 (cached=1536 restored in 61.0 ms, prefill=372, total 271.2 ms)` の形式で、`usage.prompt_tokens_details.cached_tokens` にも入る。ホスト側は合計 3 GiB（pinned）まで。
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

### DSpark 投機デコード（Stage 3A + 3B, `--mode run --chat --ctrl-dtype fp16`, 2026-11-23）

ピーク VRAM（ターゲット＋ドラフト＋低ランク `P`, ctx 16384）: **19.0 GiB**（19,463 MiB）/ 22 GiB。全 greedy 構成で FNV-1a トークンハッシュが非投機と一致。
`draft` / `verify` は 1 ステップあたり ms（`verify` は accept・inject 込み）。

| 構成 | EN n=64 | EN n=128 | JA n=64 | JA n=128 |
|---|---:|---:|---:|---:|
| 非投機 | 99.28 | 98.85 | 99.39 | 98.91 |
| Stage 3A: D=2, rescore 0（draft 3.18 ms） | 118.82 | 99.62 | 96.85 | 106.56 |
| Stage 3A: D=3, rescore 0（draft 4.11 ms） | 129.47 | — | 91.36 | — |
| 3B 固定 D=1（draft 2.09 ms） | 121.39 | 105.97 | 101.73 | 106.62 |
| 3B 固定 D=2（draft 2.35 ms） | 126.46 | 105.79 | 102.06 | 113.04 |
| 3B 固定 D=3（draft 2.59 ms） | **141.72** | 106.31 | 100.27 | 107.00 |
| 3B 固定 D=3, rescore 64（draft 2.21 ms） | 126.92 | 95.87 | 95.77 | 101.31 |
| **3B 適応（既定: D≤3, conf 0.45）** | 139.62 | **113.99** | **112.19** | **116.30** |

`temp 0.7 / top-p 0.9, n=128`: EN 76.49 → **99.80 t/s**、JA 76.49 → **84.49 t/s**（Stage 3B 時点。当時の非投機は 1 トークン約 13 ms のホスト側サンプリングで重かったため投機の方が速かった。Stage 4A の GPU 確率サンプラで非投機 temp 0.7 も約 99 t/s になっている）。

補足:
- 平均受理（固定 D=3）: rescore 0 は EN 1.952 / JA 1.067、rescore 64 は 1.583 / 0.938。`dspark-eval`（128 ブロック）でも rescore 64 は D≥2 で厳密版の約 89–90% に落ちるため既定は 0（低ランク厳密版）。
- 1 ステップの大半は検証（B=2: 13.4 ms, B=3: 15.8 ms, B=4: 18.2 ms; 通常デコード 10.1 ms）。ドラフトの下限は LM ヘッド 1 回（463 MB, ≈1.0 ms）＋ドラフト 3 層の重み（≈250 MB）。
- `bench -p 512 -n 128 -r 3 --ctrl-dtype fp16`: pp512 **1959.20** / tg128 **87.60** t/s（Stage 3A ビルドの同時計測 1942.42 / 87.53、回帰なし）。
- マルチチャンク prefill: `forward_batch` が次チャンクの位置を pinned バッファに書き戻してから前チャンクの非同期 H2D が走る競合を修正（位置はカーネル引数で書く `launch_fill_iota`）。8 トークンチャンクの prefill がトークン逐次デコードとビット一致することを `test_kernels` で検証。`--chunk 100` vs `--chunk 512`（1853 トークン）は top1 一致・cos 0.99989（B>8 の cuBLAS / WMMA 経路の丸め差。同一チャンク長では実行間で完全一致）。

### コンテキスト長別（Mainline, `ctrl=fp16`, `-n 64 -r 1`）
| コンテキスト長 | プリフィル Stage 3B | プリフィル Stage 4A | デコード |
|---:|---:|---:|---:|
| 512 | 1959 t/s | **2456 t/s** | 88.0 t/s |
| 4096 | 1484 t/s | **2278 t/s** | 84.9 t/s |
| 8192 | 1342 t/s | **2208 t/s** | 83.1 t/s |
| 16384 (`--ctx 16512`) | 1133 t/s | **2091 t/s** | 79.7 t/s |

### Stage 4A（2026-11-23）

- **GPU 確率サンプラ**（非投機 `--mode run --chat --ctrl-dtype fp16 -n 128`, `temp 0.7 / top-p 0.9`）: EN 76.60 → **98.88 t/s**、JA 76.51 → **98.96 t/s**（greedy 99.6 t/s とほぼ同等、CG OFF でも 95.6 t/s）。サンプラ単体は約 55–72 µs/トークン（従来約 3 ms）。`build_target_dist` との TV 距離は 100k サンプルで 0.0026–0.0084（フォールバック 2 構成は順位 5 ビンで 0.0036）。
- **プリフィル pp512 の内訳**（nsys, 1 パス）: MoE grouped 108.6 → 約 58 ms、Attention 32 → 約 7 ms、q8_0 dequant 約 7 ms。
- **精度**: 1323 トークン教師強制 NLL 1.597138 → **1.597097**（`--prefill-fp32-accum` 時 1.597384）。verify-logits は top1 一致、cos は Stage 3B 比 0.9993–0.9997。Stage 3B 自身もチャンク長 512 → 256 / 128 で cos 0.9993 になる（丸め順序への感度と同水準）。
- **SWA リング長の修正**: `n_swa + 64` → `n_swa + max(64, chunk)`。512 トークンチャンクは位置 1088 以降、先頭クエリがまだ読む鍵を自チャンクの書き込みで上書きしていた（`nll` モードは 64 トークンチャンクのため影響なし）。
- **プレフィックスキャッシュ**（1890 トークンのシステム＋ユーザー、Turn 2 は +18〜116 トークン）: Turn 2 の prefill 933〜968 ms → **266〜304 ms**（復元 61 ms / 212 MB、残り 354〜470 トークンを prefill）。キャッシュ有無・DSpark 有無の 4 通りで出力が完全一致。
- greedy の FNV-1a: JA は Stage 3B と同一。EN は prefill の丸め差で途中のトークンが変わる（`--prefill-fp32-accum --no-tiled-attn` で Stage 3B とビット一致）。DSpark greedy は全構成で非投機と一致。

### Stage 4B 連続バッチ処理（2026-11-23, Mainline, `ctrl=fp16`）

**CLI**: `--max-batch <1..32>`（既定 1）、`--batch <n>`（`bench-batch` で同時にデコードする系列数、既定 `--max-batch`）、`--mode bench-batch`。`--max-batch > 1` で `--ctx` / `--chunk` を省略すると下表の既定値になる（明示値は常に優先）。

`bench-batch -p 128 -n 128 -r 2`（`decode_step` は全 B 行の 1 ステップ、`aggregate = B × 1000 / decode_step`）:

| `--max-batch` / `--ctx` / `--chunk` | B | decode_step | per_seq | aggregate | KV + 作業領域 | VRAM（cudaMemGetInfo / nvidia-smi ピーク） |
|---|---:|---:|---:|---:|---:|---:|
| 8 / 4096 / 512 | 1 | 10.81 ms | 92.52 t/s | 92.52 t/s | 2944 + 651 MiB | 21866 / 20803 MiB |
| 8 / 4096 / 512 | 4 | 18.01 ms | 55.53 t/s | 222.14 t/s | 〃 | 〃 |
| 8 / 4096 / 512 | 8 | 24.31 ms | 41.14 t/s | 329.12 t/s | 〃 | 〃 |
| 16 / 1024 / 256 | 16 | 38.83 ms | 25.75 t/s | 412.03 t/s | 3072 + 425 MiB | 21784 / 20721 MiB |
| 32 / 512 / 256 | 32 | 67.93 ms | 14.72 t/s | 471.07 t/s | 3072 + 492 MiB | 21850 / 20787 MiB |
| 32 / 512 / 256（`INKLING_BATCH_MOE_GROUPED_MIN_B=24`） | 32 | 62.44 ms | 16.01 t/s | **512.46 t/s** | 〃 | 〃 |

- `bench-batch` の合成プロンプトはデコードが似たトークンに収束し、1 層あたりのエキスパートが B=32 で約 34 種と少ない。実チャット 32 並列ではエキスパートが散るため、グループ化テンソルコア MoE（`INKLING_BATCH_MOE_GROUPED_MIN_B`）は重複排除カーネルより遅かった（HTTP 32 並列 × 256 トークン: 300 vs 330 t/s）。既定は重複排除カーネル。
- **HTTP 実負荷**（`--max-batch 16 --ctx 1024 --chunk 256`、16 並列 × `max_tokens 256`、greedy、prefill 込み）: **316.8 t/s**（4096 トークン / 12.93 s、デコード部分は各リクエスト約 21 t/s）。32 並列（`--max-batch 32`）は 329.6 t/s。
- **HTTP 16 並列 + 時間差 6 件 + 途中切断 1 件**（EN/JA、greedy / temp 0.7、SSE / 非ストリーム混在）: 全リクエスト正常終了、切断は `finish=abort` でスロット解放、`/health` は実行中 `active_slots=16`、終了後 `0`。システムプロンプト共有リクエストの再送で `cached_tokens=512`（チェックポイント 99.7 MB / 81 ms）。`SIGTERM` で `exit=0`、GPU 1 は 0 MiB に戻る。
- **出力一致**: バッチ時の greedy 出力は単独サーバ（`max_batch=1`, 同じ `--chunk`）と 8/8 一致。temp 0.7 は `--no-cuda-graph` の単独サーバと 8/8 一致。計測時点では CUDA Graph ありの単独サーバと temp 0.7 が一致しなかった（B=1 デコードグラフが seed を capture 時の値で固定していた）。その後 seed をデバイス側スカラ `d_rng_seed_` から読むようにし、temp 0.7 の CUDA Graph ON / OFF は FNV-1a で一致する（Stage 5 で EN/JA とも再確認）。
- **`max_batch = 1` の回帰なし**: `bench -p 512 -n 128 -r 3` は Stage 4A ビルドと交互計測で pp512 2421.73 / 2413.22 vs 2411.18 / 2406.33 t/s、tg128 87.79 / 87.67 vs 87.71 / 87.56 t/s。greedy・temp 0.7・DSpark greedy（EN/JA）の FNV-1a は Stage 4A と完全一致。

**22 GB VRAM 構成ガイド**（WSL2 実測）: CUDA コンテキストが 1220 MiB を予約し、重みを載せた時点で 18174 MiB。残り約 4.3 GiB に KV と作業領域を収める。1 スロットの KV は「48 論理層 × リング長 × 4 KiB」。`ctx ≤ n_swa (1024)` なら SWA リングにスラックが要らない（リング長 = ctx）。WSL2 は VRAM を超えた `cudaMalloc` を失敗させずにシステム RAM へ溢れさせ、帯域が約 6 GB/s に落ちる。そのため `--max-batch > 1` では割り当て後の空き VRAM が 160 MiB 未満だと明示エラーで止める。

| `--max-batch` | 既定 `--ctx` / `--chunk` | KV / スロット | KV + 作業領域 |
|---:|---|---:|---:|
| 2〜8 | 4096 / 512 | 368 MiB | 8 スロットで 3595 MiB |
| 9〜16 | 1024 / 256 | 192 MiB | 16 スロットで 3497 MiB |
| 17〜32 | 512 / 256 | 96 MiB | 32 スロットで 3564 MiB |

`--max-batch 16 --ctx 2048 --chunk 256` は KV 4224 MiB（264 MiB/スロット）+ 作業領域 425 MiB = 4649 MiB で収まらず、上記ガードでエラーになる。Stage 5 からガードは `max_batch = 1` でも `ctx > 16384` なら効く（既定 ctx 16384 と DSpark 併用は対象外）。`--kv-dtype int8 / int4` 時の既定 `--ctx` は Stage 5 の表を参照。

**チューニング用環境変数**（既定は上記実測で決めた値）: `INKLING_BATCH_MOE_GROUP`（重複排除エントリあたりのトークン数、既定 4。1/2/8 は B=8・16 で遅い）、`INKLING_BATCH_MOE_GROUPED_MIN_B`、`INKLING_BATCH_CUBLAS_MIN_B`、`INKLING_BATCH_PGEMM_MIN_B`（それぞれ指定行数以上で grouped MoE / cuBLAS FP16 / SGEMM 制御器を使う。B=16/32 ではいずれも遅いか同等だったため既定は無効）。

### Stage 5 KV キャッシュ量子化（2026-11-24, Mainline, `ctrl=fp16`, GPU 1 = RTX 2080 Ti 22 GB）

**形式**（`n_head_kv = 8`, `head_dim = 128` の 1 トークン 1 層あたり、K と V それぞれ）:

| `--kv-dtype` | 量子化 | データ + スケール | 1 行 | f16 比 | 同じ VRAM での文脈長 |
|---|---|---:|---:|---:|---:|
| `f16`（既定） | なし | 2048 + 0 B | 2048 B | 100% | 1× |
| `int8` | 32 要素毎・対称、`half` スケール | 1024 + 64 B | 1088 B | 53.1% | 1.88× |
| `int4` | 32 要素毎・非対称、`half2(scale, min)` | 512 + 128 B | 640 B | 31.25% | 3.2× |

**品質**（`--mode nll`、1322 トークン教師強制、prefill は 64 トークンチャンク / decode は先頭 256 トークン）:

| `--kv-dtype` | prefill mean NLL | top1 | decode mean NLL (n=256) |
|---|---:|---:|---:|
| `f16` | 1.596931 | 0.6687 | 1.766106 |
| `int8` | 1.595867（−0.0011） | 0.6694 | 1.771301（+0.0052） |
| `int4` | 1.599521（+0.0026） | 0.6641 | 1.745967（−0.0201） |

- f16 の NLL は Stage 4B ビルドと全桁一致。int8 / int4 の差はどちらも丸め順序を変えたときの揺れと同程度。
- greedy `n=128` のチャット出力（EN / JA）は 3 形式とも自然で、思考の流れもほぼ同じ（途中の言い回しだけ分岐）。各形式の中では greedy と DSpark greedy、temp 0.7 の CUDA Graph ON / OFF がそれぞれ FNV-1a で一致。
- 単体テスト: 書込値の誤差は量子化ステップ比で最大 int8 0.29 / int4 0.49（理論上限 0.5）、f16 行に対する相対 RMS は int8 0.0057 / int4 0.082。N(0,1) の K/V での attention 出力は f16 比 cos int8 0.99995 / int4 0.988。prefix チェックポイント（L=1536）は f16 211.7 MB → int8 114.2 MB / int4 68.7 MB で、復元後の prefill はコールド prefill とビット一致。4 系列連続バッチ vs 単独は int8 / int4 とも 96/96 トークン一致・prefill logits ビット一致。

**f16 の回帰なし**: `bench -p 512 -n 128 -r 3` を Stage 4B ビルドと交互に 2 回ずつ: pp512 2409.16 / 2406.13（旧）vs 2405.03 / 2401.22 t/s（新）、tg128 87.63 / 87.59 vs 87.65 / 87.65 t/s。greedy・temp 0.7（CG ON / OFF）・DSpark greedy の EN/JA FNV-1a 8 本が旧ビルドと完全一致。F16 のタイル化 prefill カーネルは SASS が旧ビルドと同一、`k_attn_gqa` の F16 版はレジスタ数・命令数が同じ（レジスタ割り当ての違いのみ）。

**単一系列のコンテキスト長別**（`bench -n 64 -r 1`、`-p 16384` は `--ctx 16512`、ピークは nvidia-smi）:

| `-p` | f16 pp / tg | int8 pp / tg | int4 pp / tg | ピーク f16 / int8 / int4 |
|---:|---:|---:|---:|---:|
| 512 | 2462 / 87.63 | 2404 / 87.65 | 2391 / 87.49 | 18693 / 18309 / 18101 MiB |
| 4096 | 2270 / 85.05 | 2236 / 85.04 | 2218 / 85.16 | 〃 |
| 16384 | 2085 / 79.71 | 2023 / 80.03 | 2008 / 80.39 | 18725 / 18309 / 18133 MiB |
| 32768（`--ctx 65536`） | 1890 / 73.57 | 1804 / 74.09 | 1792 / 74.57 | 20229 / 19109 / 18581 MiB |

prefill は逆量子化の分 1〜5% 遅く、decode は長文脈ほど読む KV が減って速くなる（32768 で +0.7% / +1.4%）。

**最大文脈**（`--chunk 256`、割り当て後の空き 160 MiB ガードで判定）:

| `--kv-dtype` | 載る `--ctx` | KV | ピーク | 長文脈での実測 | 載らない `--ctx`（ガードでエラー） |
|---|---:|---:|---:|---|---:|
| `f16` | 98304 | 3.20 GB | 21013 MiB | — | 131072 |
| `int8` | **196608** | 3.29 GB | 21045 MiB | `-p 131072`: pp 1077.54 / tg64 50.85 t/s | 229376 |
| `int4` | **327680** | 3.19 GB | 20897 MiB | `-p 262144`: pp 726.30 / tg64 37.02 t/s | 393216 |

どの構成も `-p 512` の tg64 は 87.6 t/s で、システム RAM への溢れ（約 6 GB/s）は起きていない。

**連続バッチ**（`bench-batch -p 128 -n 128 -r 2`、`--chunk 256`。VRAM は cudaMemGetInfo の使用量 / nvidia-smi ピーク）:

| `--kv-dtype` / `--max-batch` / `--ctx` | B | decode_step | per_seq | aggregate | KV + 作業領域 | VRAM |
|---|---:|---:|---:|---:|---:|---:|
| f16 / 16 / 1024 | 16 | 38.16 ms | 26.20 t/s | 419.24 t/s | 3072 + 425 MiB | 21784 / 20721 MiB |
| f16 / 32 / 512 | 32 | 66.73 ms | 14.99 t/s | 479.54 t/s | 3072 + 492 MiB | 21850 / 20787 MiB |
| int8 / 8 / 8192（既定, chunk 512） | 8 | 23.87 ms | 41.89 t/s | 335.09 t/s | 2108 + 651 MiB | 21130 / 20067 MiB |
| int8 / 16 / 4096 | 16 | 38.17 ms | 26.20 t/s | 419.18 t/s | 2788 + 425 MiB | 21560 / 20497 MiB |
| int8 / 16 / 6144（16 スロットで試した最大） | 16 | 38.21 ms | 26.17 t/s | 418.75 t/s | 3332 + 425 MiB | 22104 / 21041 MiB |
| int8 / 32 / 1024 | 32 | 66.48 ms | 15.04 t/s | 481.34 t/s | 3264 + 492 MiB | 22042 / 20979 MiB |
| int4 / 8 / 16384（既定, chunk 512） | 8 | 23.57 ms | 42.44 t/s | 339.48 t/s | 1880 + 651 MiB | 20842 / 19779 MiB |
| int4 / 16 / 8192 | 16 | 37.84 ms | 26.43 t/s | 422.85 t/s | 2280 + 425 MiB | 21112 / 20049 MiB |
| int4 / 16 / 15360（1024 刻みでの上限） | 16 | 37.83 ms | 26.43 t/s | 422.94 t/s | 3400 + 425 MiB | 22232 / 21169 MiB |
| int4 / 32 / 4096 | 32 | 66.30 ms | 15.08 t/s | 482.66 t/s | 3280 + 492 MiB | 22138 / 21075 MiB |

`int4 / 16 / 16384` は KV 3560 MiB で空きが 138 MiB になりガードでエラー。短いプロンプトでのデコード速度は 3 形式で同等で、量子化の効果はスロットあたりの文脈長（同じ 16 スロットで f16 1024 → int8 4096〜6144 → int4 8192〜15360、32 スロットで 512 → 1024 → 4096）に出る。

`--max-batch > 1 --no-paged-kv` で `--ctx` を省略したときの既定（paged K/V では 16384）:

| `--max-batch` | `f16` | `int8` | `int4` |
|---:|---:|---:|---:|
| 2〜8 | 4096 | 8192 | 16384 |
| 9〜16 | 1024 | 4096 | 8192 |
| 17〜32 | 512 | 1024 | 4096 |

**HTTP 実負荷**（`--max-batch 16 --chunk 256`、約 820 トークンの共通システムプロンプト + EN/JA 16 並列、greedy / temp 0.7、SSE / 非ストリーム混在、`max_tokens 96`）: `int8 --ctx 4096`・`int4 --ctx 8192` とも `/health` が `"kv_dtype"` を返し、実行中 `active_slots=16`、全 16 件が 13.7 s で完了（111.9 t/s、prefill 込み）。同じシステムプロンプトの再送で `cached_tokens=768`。`SIGTERM` で `exit=0`、GPU 1 は 0 MiB に戻る。

### OpenAI API 拡張の検証（2026-11-24, GPU 1 = RTX 2080 Ti, `--kv-dtype int8`）

| 項目 | 結果 |
| :--- | :--- |
| `test_kernels` / `test_server_api` | 191 / 191 PASS、125 / 125 PASS |
| 実モデル E2E 単一系列（`--max-batch 1`） | 66 / 66 PASS（tool calling EN/JA × effort 0.7/0 × 非ストリーム/SSE × 2 ターン、`tool_choice` none/required/指名、`json_schema` EN/JA × effort 0.7/0、`json_object`、`stop`、chunked POST、ペナルティ、`/health`） |
| 実モデル E2E 連続バッチ（`--max-batch 8`） | 67 / 67 PASS（上記 + tool / json / 通常の 5 同時リクエスト） |
| DSpark（`--draft-model`） | 18 / 18 PASS。tool calling は投機デコードのまま 143〜149 t/s（旧版時点では `response_format` は迂回） |
| デコード速度（単一系列） | 通常 94〜96 t/s、`json_schema` / `json_object` 89〜91 t/s（JSON 本文のマスク 0.56〜1.7 ms/トークン）、ペナルティ指定 81 t/s |
| 回帰 `bench -p 512 -n 128 -r 3 --ctrl-dtype fp16` | pp512 = 2400.29 t/s、tg128 = 87.60 t/s |

- **DSpark フル OpenAI API 対応（Wave 3A, 2026-11-25, GPU 1 = RTX 2080 Ti, `Inkling-2-Mini`, `dspark-Q8_0`）**:
  - 整合性: `penalties`（pres 0.8 / freq 0.6, greedy n=96）**96/96 一致**（49/69 受理）、`logprobs`（top5, greedy n=64）**64/64 一致・max logprob 差 0.0**（38/47 受理）、`json_schema`（effort 0.5, greedy）**221/221 一致**（115/146 受理、59 マスクステップ）、複合（`json_schema` + `presence` + `logprobs` + `temp 0.7`, 3 シード）すべて有効 JSON・有限 logprob 確認。
  - HTTP スループット（非投機 → `--draft-model`）: plain greedy `96.1 → 111.4 t/s`、penalties greedy `95.1 → 98.2 t/s`、logprobs greedy `84.9 → 94.6 t/s`、`json_schema`（思考込み）`89.6 → 104.3 t/s`（`temp 0.7` + penalties / logprobs はホスト側行処理分 `94.5 → 86.7` / `84.5 → 81.0 t/s`）。

### CUDA レビュー修正・最適化（Pack 1〜3, 2026-11-24, GPU 1 = RTX 2080 Ti）

- **Pack 1（安全性・境界検証・整理）**: `d_moe_counter_` を `std::max(kMaxVerify, max_batch_)` で確保、`launch_embedding_lookup` 未対応量子化型の明示例外、`launch_f16_to_f32` アライメント判定＋スカラーフォールバック、`n_conv` / `head_dim` / `R` 境界検証、`c_ue4m3_half_lut`・`p_to_expert` 削除と `norm_q8_1_row_f4` 統合。
- **Pack 2（連続バッチ `B=16/32` 高速化）**（`bench-batch -p 128 -n 128 -r 2 --ctrl-dtype fp16 --chunk 256`、旧新交互 2 往復実測）:
  - `B=8` `decode_step`: `24.34 / 24.42 ms` → **`23.84 / 23.84 ms`**（−2.2%）
  - `B=16` `decode_step`: `38.88 / 38.97 ms` → **`37.12 / 37.15 ms`**（−4.6%）
  - `B=32` `decode_step`: `68.07 / 68.67 ms` → **`63.79 / 64.00 ms`**（−6.5%）、aggregate **`470.1 / 466.0` → `501.6 / 500.0 t/s`**（+7%）
  - `B=1` `tg128`: `87.30 / 87.29` → `87.33 / 87.29 t/s`（回帰なし）、`B ≤ 16` ビット一致維持。
- **Pack 3（KV 量子化・長文脈 Attention・DSpark）**（新旧交互実測）:
  - `int8 p16k ctx64k`: `1998 / 79.60` → **`2059 / 80.84 t/s`**（+3.1% / +1.6%）
  - `int8 p32k ctx64k`: `1767 / 73.22` → **`1848 / 76.27 t/s`**（+4.6% / +4.2%）
  - `int4 p16k ctx64k`: `1981 / 79.82` → **`2034 / 81.32 t/s`**（+2.7% / +1.9%）
  - `int4 p32k ctx64k`: `1756 / 73.69` → **`1833 / 76.69 t/s`**（+4.4% / +4.1%）
  - DSpark 長文（10.6k, `-n 64`）: `105.1 → 107.6 t/s`、draft **`3.54 → 2.80 ms/step`（−21%）**、greedy 完全一致。
  - `f16` 経路はビット同一（5.1k 教師強制 NLL `0.568410` 完全一致）。
  - テスト合計: `test_kernels` **213 / 213 PASS**、`test_server_api` **126 / 126 PASS**（ビルド警告 0）。

### Packed Prefill（2026-11-24, GPU 1 = RTX 2080 Ti）

HTTP 16 同時リクエスト（`--max-batch 16 --kv-dtype int8 --ctx 4096 --ctrl-dtype fp16`、SSE、greedy、`max_tokens 32`、`reasoning_effort 0`）。TTFT は最初のテキスト差分までのクライアント計測、burst は 16 件すべての完了まで。Before = `82d87ca`（同じビルド設定）、各 3 回の中央値（ウォームアップ 1 回を除く）。

| ケース | | p50 TTFT | max TTFT | burst 完了 |
| :--- | :--- | ---: | ---: | ---: |
| A: 初見 16 件 × 26〜29 トークン | Before | 864 ms | 1692 ms | 2642 ms |
| | **After** | **403 ms** | **580 ms** | **1612 ms** |
| B: 共通システム 634 トークン復元 + 22〜25 トークン × 16 | Before | 1700 ms | 3006 ms | 4051 ms |
| | **After** | **1440 ms** | **1898 ms** | **3009 ms** |
| A（`--chunk 512`） | Before | 871 ms | 1698 ms | 2646 ms |
| | **After** | **500 ms** | **506 ms** | **1555 ms** |
| B（`--chunk 512`） | Before | 1694 ms | 3008 ms | 4052 ms |
| | **After** | 1784 ms | **1802 ms** | **2917 ms** |

- `--max-batch ≥ 16` の既定チャンクは 256 なので、先に 1 件だけ受け付けられてデコードに入ると残り 15 件は 2 パスに分かれる。`--chunk 512` なら 1 パスに収まり、全員がほぼ同時に最初のトークンを得る（p50 ≈ max）。
- B の TTFT の残りの大半は、各ジョブの受付時の復元（19.4 ms × 16、受付スレッドで直列）と、最初のトークン後に取るフルプロンプトのチェックポイント（69 MB の D2H、約 52 ms × 16）。最初の可視テキストは 2 トークン目以降なので、次のデコードステップ前に入るこのコピーが TTFT に乗る（Before でも同じ）。
- 出力は Before / After とも 16 件 × 32 トークンで、内容は同じ書き出しの自然な英文。生成速度・単一リクエストの経路は変更なし（1 セグメントは従来の `prefill_slot_chunk`）。
- テスト: `test_kernels` 251 項目 PASS（Packed Prefill: 単独チャンク比較 11 件 = 3 KV 型 × 長さ構成 3 + Vision `EmbedOverride` 2、行オフセット不変性のビット一致 12 件、入力検証 1 件）、`test_server_api` 562 / 562 PASS、ビルド警告 0。

### Paged KV + GPU 常駐プレフィックス共有（2026-11-24, GPU 1 = RTX 2080 Ti）

**16 同時リクエスト**（`--max-batch 16 --kv-dtype int8 --ctx 4096 --ctrl-dtype fp16`、既定 `--chunk 256`、SSE、greedy、`max_tokens 32`、`reasoning_effort 0`）。TTFT は最初のテキスト差分（`content` / `reasoning_content`）までのクライアント計測、burst は 16 件すべての完了まで。各 3 回の中央値（共有プレフィックスの温め 1 件 + 未計測バースト 1 回の後）。Before = `f0b0400`。

| ケース | | p50 TTFT | max TTFT | burst 完了 | cached_tokens | ピーク VRAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| B: 共通システム 634 トークン + 22〜25 トークン × 16 | Before（`--prefix-cache-slots 32`） | 1468 ms | 1922 ms | 3041 ms | 634 | 20497 MiB |
| | Before（既定 4 スロット） | 4686 ms | 8710 ms | 9414 ms | 0 | 20497 MiB |
| | **After（paged）** | **278 ms** | **465 ms** | **1538 ms** | 634 | 20497 MiB |
| A: 初見 16 件 × 33〜37 トークン | Before | 599 ms | 611 ms | 1646 ms | 0 | 20497 MiB |
| | **After（paged）** | **368 ms** | **552 ms** | **1571 ms** | 0〜16 | 20497 MiB |

- B の Before に残っていた受付時の H2D 復元（69 MB、約 19 ms × 16）と最初のトークン後の D2H チェックポイント（約 52 ms × 16）が、ブロック参照の付け替えと short-conv の 3.5 MiB コピー（約 0.4 ms）に置き換わった。`--no-paged-kv` の新ビルドは Before と同じ（1503 / 1927 / 3041 ms）。
- 既定 4 スロットのホストキャッシュは、16 件のフルプロンプトのチェックポイントが共有 634 トークンのチェックポイントを LRU で追い出すため B が全く当たらない。paged の GPU キャッシュは 1 エントリが 3.5 MiB のホストメモリしか使わないので最大 32 エントリ持つ。
- A で After の cached が 16 になる件は、先頭 16 トークン（テンプレート + 共通の単語）の一致による（ブロック 1 個分の共有）。
- ピーク VRAM は同じ: `--ctx 4096` ではプールが `16 × 4096` 分（上限）で頭打ちになる。`--ctx` 省略（16384）時はプールが空き VRAM まで広がり、full 5958 / SWA 1296 ブロック（約 95k トークン分の full 層 KV）、ピーク 21011 MiB。

**長短混在**（`--max-batch 16 --kv-dtype int8 --ctrl-dtype fp16`、paged 既定 `--ctx 16384`）: 11696 トークン 1 件 + 129〜133 トークン 15 件を同時送信、`max_tokens 64`、3 回とも 16/16 が HTTP 200。p50 TTFT 901 ms、長い 1 件の TTFT 10.3 s（prefill）、burst 11.4 s。実行中の `/health` は `active_slots=16`、`full_used` 最大 913 / 5958、`swa_used` 最大 246 / 1296。Before（既定 `--ctx 4096`）では長い 1 件が `prompt has 11696 tokens, which exceeds the context window (4096)` で 400。

**Vision + paged**（`--mmproj mmproj-F16.gguf --max-batch 4 --kv-dtype int8`）: 同じ画像 + 共通テキストの 3 件目が `cached_tokens=88`（画像スパン込み）、同じ解像度の別画像は `cached_tokens=0`（誤一致なし）、その別画像の 3 件目は 91。応答は「Red circle.」「Blue square」。

**プール枯渇**（`--kv-pool-mb 256 --max-batch 8 --kv-dtype int8` = full 163 / SWA 160 ブロック）: 656〜702 トークン × 8 件（`max_tokens 96`、合計約 6200 位置 = 約 390 ブロック）を同時送信。受付は最大 3 件まで、残りは最大 5 件が待ち行列で待ち、8 件すべて HTTP 200・96 トークン（7.4 s）。予約（プロンプト + 256 トークン）を超えてデコードが伸びた場合（`max_tokens 1400` × 3）は、ブロックが尽きた時点で新しい方の要求から `finish_reason=length` で打ち切り（611 / 303 トークン）、最古の 1 件は 1400 トークンまで完走、クラッシュなし。

**回帰**: `max_batch = 1` は経路が同じ（`--mode run` の greedy 96 トークン FNV-1a `c022cba35d135f3c` が Before と一致、`bench -p 512 -n 128 -r 3` pp512 2387 → 2399 t/s、tg128 87.25 → 87.29 t/s）。`bench-batch -p 128 -n 128 -r 2 --max-batch 16 --kv-dtype int8 --ctx 4096`: decode_step Before 35.96 ms / `--no-paged-kv` 36.10 ms / paged 36.21 ms（+0.7%、ブロックテーブル参照分）、pp_total 1361 / 1355 / 1349 t/s。

**テスト**: `test_server_api` 619 / 619 PASS（ブロック管理の単体テスト 53 件 + `/metrics` の paged ゲージ 4 件を追加）、`test_kernels` 260 項目 PASS（paged 9 件: 連続 KV と paged の bitwise 一致 3 KV 型 × [prefill 1700 トークン・不揃いチャンクで SWA リング周回、packed prefill、decode_batch 40 ステップ]、GPU プレフィックス共有 P=58 / 634 を 3 スロットへ復元して非キャッシュ実行と bitwise 一致・ゼロコピー・copy-on-write 8 回・リセット後の参照漏れ 0、ホストチェックポイントの paged 復元、小プールでの LRU 追い出し + bitwise 一致 + 参照漏れ 0）、ビルド警告 0。

**DSpark × Paged KV × 連続バッチ併用（2026-11-25）**: `--mode serve --max-batch 8 --kv-dtype int8 --paged-kv --draft-model "$DSPARK" --ctrl-dtype fp16` で起動し、ピーク VRAM `20147 MiB`、プール `1470 MiB`（`full_total 1654` / `swa_total 776`）、`/health` `"speculative": true`。単発 greedy 96 トークンは **`122.9` / `116.0 t/s`**（非投機 `93.8` / `94.2 t/s`）、4 並列バーストは全件 HTTP 200・`active_slots=4`・約 `52 t/s`/req・完了 `2.05 s`（非投機 `2.03 s`）、バースト後の単発は **`124.1` / `111.6 t/s`** で投機デコードへ自動復帰。全出力が非投機サーバとバイト一致。

### 改変モデル・動的変更（Mainline, `-p 64 -n 64 -r 1`, `ctrl=fp16`）
| 設定 | `pp64` | `tg64` |
|---|---:|---:|
| `--loop-passes 1` (24 論理層) | 1688.26 t/s | 171.78 t/s |
| `--loop-passes 2` (36 論理層) | 1001.55 t/s | 114.68 t/s |
| `--loop-passes 3` (48 論理層) | 723.50 t/s | 86.26 t/s |
| `--loop-passes 4` (60 論理層) | 563.65 t/s | 68.63 t/s |
| `--top-k 4` | 866.12 t/s | 102.65 t/s |
| `--top-k 6` | 784.49 t/s | 94.93 t/s |
| `--top-k 8` | 721.64 t/s | 86.21 t/s |

### Vision（inkling2v）実装・Tensor Core 最適化（2026-11-24, GPU 1 = RTX 2080 Ti）

- **Attention カーネル単体**（23 層 × `N=2305`, `head_dim=64`, Tensor Core `mma.sync m16n8k8`）: `525.3 ms → 12.6 ms`（**41.6×**）
- **ViT 画像エンコード（ウォーム平均, `--ctrl-dtype fp16`）**:
  - `320×320` (64 tok): `13.9 → 7.7 ms`（`--vision-fp16-accum`: `6.8 ms`）
  - `640×480` (192 tok): `68.4 → 19.0 ms`（`--vision-fp16-accum`: `16.9 ms`）
  - `640×640` (256 tok): `123.0 → 30.6 ms`（`--vision-fp16-accum`: `23.4 ms`）
  - `1024×768` (520 tok): `431.6 → 50.0 ms`（`--vision-fp16-accum`: `48.3 ms`）
  - `1280×720` (576 tok): `526.4 → 61.1 ms`（`--vision-fp16-accum`: `53.4 ms`）
  - `1600×1200` (1200 tok): `2155.3 → 138.4 ms`（**15.6×**, `--vision-fp16-accum`: `132.3 ms`）
- **HTTP `/v1/chat/completions` E2E TTFT（`--ctx 4096 --ctrl-dtype fp16`, 既定 FP32 累積, VRAM `18921 / 22528 MiB`）**:
  - `640×640`: `300.0 → 200.0 ms` / `1024×768`: `755.1 → 372.1 ms` / `1280×720`: `866.6 → 399.4 ms`（キャッシュヒット時 `141.1 ms`） / `1600×1200`: `2808.7 → 771.6 ms`（**3.6×**）
- **テスト・認識検証**: `test_kernels` 219 項目 PASS（`8e` `640×640` FP16/FP32 累積一致 `cos=0.999718`）、`test_server_api` 243 / 243 PASS、HTTP 実画像認識（赤丸・青四角・`"42"`）確認済み
- **`llama.cpp` マルチモーダル logit 数値照合**（[verify_multimodal_llama_cpp.py](tools/verify_multimodal_llama_cpp.py)、Mainline GGUF + `llama.cpp 06f94e6`、プロンプトトークン一致、48 ステップ教師強制）:
  - `320×320 RGB`: prefill cos `0.999946`, top1 一致, top5 5/5, greedy **49/49**, max decode KL `9.1e-3`（`--vision-fp16-accum`: cos `0.999927`, greedy 49/49）
  - `333×217 RGB`（`-1.0` パディング境界）: prefill cos `0.999288`, top1 一致, top5 4/5, greedy 48/49（step 35 近接タイ反転）
  - `160×120 RGBA`（`204/153` チェッカーボード合成）: prefill cos `0.998956`, top1 一致, top5 4/5, greedy **49/49**, max decode KL `7.4e-3`
- **JPEG EXIF Orientation 実モデル E2E**（`240×360` 縦長画像、`--ctrl-dtype fp16`）: `EXIF=6`（格納 `360×240`）と `EXIF=3` が両方 `[Vision] 240×360 -> 9×6 = 54 tok` として認識され、正立 `EXIF=1` に対し prefill cos `0.999940` / `0.999942`・top1 一致・top5 5/5・出力内容一致（EXIF 無し横倒し対照は `360×240`, cos `0.987`）。
- **超大画像自動リサイズ**: `3840×2160 → 2400×1350`（8160 patches）、`4032×3024 → 2080×1560`（8112 patches）、`8192×1024 → 5120×640`（8192 patches）。
- **量子化 `mmproj`**（`Inkling-2-Mini`, `llama-quantize b12588` vs `mmproj-F16`）:
  - `Q8_0`: VRAM **`609.7 → 327.5 MiB`**（−46%）、`640×640` 埋め込み cos **`0.999845`**（max_abs `0.036`）、ウォームエンコード `640×640` `28.9 → 31.7 ms` / `1600×1200` `138 → 140.3 ms`、`verify-logits`（prefill + 16 ステップ、2 画像）prefill cos `0.999893` / `0.999885`・decode top1 **16/16**・max KL `2.9e-3` / `5.6e-3`。
  - 参考: `Q6_K` `254.6 MiB`（cos `0.99844`）、`Q4_K_M` `203.6 MiB`（cos `0.98351`、混在 QKV 経路）。

---

## ディレクトリ構成
- `include/inkling/`: `paged_kv.hpp`（Paged K/V のブロック・プレフィックス管理）, `gguf.hpp`, `config.hpp`, `tokenizer.hpp`, `weights.hpp`, `engine.hpp`, `dspark.hpp`, `sampling.hpp`, `server.hpp`, `server_auth.hpp`, `server_metrics.hpp`, `server_http.hpp`（HTTP/1.1 の受信・応答・SSE）, `server_common.hpp`（サーバの翻訳単位が共有する停止フラグ・生成の型・プレフィックスチェックポイントキャッシュ）, `server_generator.hpp`（単一系列の Generator）, `server_batch.hpp`（連続バッチの BatchScheduler）, `types.hpp`, `json.hpp`, `json_grammar.hpp`, `openai_api.hpp`, `logprobs.hpp`, `prefix_plan.hpp`（プレフィックスチェックポイントの配置計画）, `image_decode.hpp`, `image_fetch.hpp`, `vision.hpp`
- `src/`: `gguf.cpp`, `config.cpp`, `tokenizer.cpp`, `weights.cpp`, `engine.cpp`, `dspark.cpp`, `sampling.cpp`, `server.cpp`（OpenAI ハンドラ・接続処理・accept ループ）, `server_http.cpp`, `server_common.cpp`, `server_generator.cpp`, `server_batch.cpp`, `json.cpp`（JSON DOM / Python 互換 dump）, `json_grammar.cpp`（JSON Schema 文法・トークンマスク）, `openai_api.cpp`（リクエスト解析・チャネル分割・stop・chunked・ホストサンプリング）, `logprobs.cpp`, `image_decode.cpp`, `image_fetch.cpp`, `stb_image_impl.cpp`, `vision.cpp`, `main.cpp`
- `src/kernels/`: `common.cuh`, `kernels.cuh`, `kv_quant.cuh`, `repack.cu`, `gemv_quant.cu`, `gemm_prefill.cu`, `inkling_ops.cu`, `flash_attn.cu`, `moe.cu`, `moe_prefill.cu`, `sampler.cu`, `dspark_kernels.cu`, `dspark_kernels.cuh`, `vision_kernels.cu`, `vision_kernels.cuh`
- `tests/`: `test_kernels.cu`, `test_server_api.cpp`, `test_paged_kv.hpp`, `test_server_auth.hpp`, `test_server_metrics.hpp`, `test_logprobs.hpp`, `test_prefix_plan.hpp`, `test_exif_orientation.hpp`, `test_image_resize.hpp`, `test_image_fetch.hpp`, `test_json_grammar_ext.hpp`, `test_hf_to_inkling_gguf.py`
- `third_party/`: `stb_image.h`
- `tools/`: `hf_to_inkling_gguf.py`, `verify_multimodal_llama_cpp.py`
