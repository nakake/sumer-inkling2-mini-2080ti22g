# 主な最適化と機能の詳細

[README](../README.md#主な最適化と機能) の各項目の実装の詳細です。

## 融合 CUDA カーネル

- **SoA リパック＋融合 CUDA カーネル**:
  - ロード時に `Q8_0` / `NVFP4` を Struct-of-Arrays（`SOA_Q8_0`, `SOA_NVFP4`）へ変換し、`__dp4a`＋共有メモリ `Q8_1` 活性化と算術 UE4M3 スケール復元で実効メモリ帯域を引き上げ。
  - **オンライン RelPos + Dynamic Zero-Sink GQA FlashAttention**: 巨大な `kq_mask` 中間テンソルを排除し、`sigmoid(gate) * attn_out + Q8_1` 量子化まで融合。
  - **ループ制御融合 & 独立出力バッファ**: `DepthAttn`（`pass > 0` の `msg` をパス先頭で一括計算）、2 段階ループ制御（`down` + `gain_forget` + `RMSNorm` + `Q8_1`、プリフィル時は cuBLAS SGEMM）、QKV ポスト処理（L2 クリップ・log-scale `tau`・動的/静的 short-conv・KV 書込、プリフィル時はトークン並列 FIR conv）、`Wo + post-conv` 等を融合し、起動数を約 800 → 536 回/トークンへ削減（単一 CUDA Graph 対応、Stochastic サンプリング含む）。
  - **高速 MoE（Decode / Prefill）**: マルチ CTA 融合ルータ Top-K、`Gate+Up+SITU -> Q8_1`（SoA＋先読み）、L2 常駐 `Down + weighted-reduce + ffn_post_conv + residual` 融合（先読み）、およびプリフィル向けエキスパート・グループ化テンソルコアカーネル（`mma.sync m16n8k8`、FP16 累積を 64 積ごとに FP32 へフラッシュ、down 入力は 2^-8 事前スケールでオーバーフロー回避、全パディング n8 タイルの MMA 省略、[moe_prefill.cu](../src/kernels/moe_prefill.cu)）。
  - **タイル化プリフィル Attention**（B > 16）: 16 クエリトークン × GQA 3 ヘッドで 32 キーの K/V タイルを共有メモリに 1 回だけ読み、`QK^T` / `PV` を `mma.sync`（Q / P は FP16 hi+lo 分割で FP32 相当精度）、オンライン RelPos・動的 sink・SWA リング・ゼロ sink シード・`sigmoid(gate)` を融合（[flash_attn.cu](../src/kernels/flash_attn.cu)）。
  - **プリフィル GEMM**: cuBLAS を `CUBLAS_COMPUTE_16F`（GeForce Turing の全速テンソルコア）で実行、重み dequant / f32→f16 変換はベクトル化（ビット一致）。`--prefill-fp32-accum` で MoE / cuBLAS とも FP32 累積に戻せる。
  - **マルチ CTA GPU 確率サンプラ**（B=1, `temp > 0`）: softcap+最大値（64 CTA）→ exp 和＋候補圧縮 or Gumbel-max（64 CTA）→ 候補のバイトニックソートで `build_target_dist` と同じ `top_k → min_p → top_p` の厳密カット（1 CTA）。候補不足（平坦分布）時だけ二分探索フォールバックが動く。固定起動で CUDA Graph にそのまま入る（[sampler.cu](../src/kernels/sampler.cu)）。

## DSpark 投機的デコード

- **DSpark 投機的デコード**（`--draft-model`、`run` / `serve` 両対応）:
  - greedy は非投機と **100% トークン一致**（KV / short-conv 状態の正確なロールバック付き）。
  - `temp > 0` は厳密な投機的棄却サンプリング（Leviathan et al.）。ターゲット分布 `p` は `sample_host` と同じ `temperature → top_k → min_p → top_p`、ドラフト分布 `q` は候補 64 個上の同条件の分布、棄却時は全語彙の `max(0, p - q)` から再サンプル（[sampling.hpp](../include/inkling/sampling.hpp)）。host 側の行処理（penalty・logprobs・TokenPolicy）が無いときは判定を GPU で行い（`InklingEngine::verify_speculative_slot`、[spec_verify.cu](../src/kernels/spec_verify.cu)）、行ごとの判定結果（約 200 B）だけを戻す。`top_k` / `top_p` は候補の圧縮＋ソートで同じカットを double で作り、候補が収まらない行だけ host の `build_target_dist` に戻す。`temperature` / `min_p` だけなら語彙を 64 チャンクに分けた部分和からの逆 CDF で、フォールバックは無い。
  - **適応ドラフト長**: スロット毎の確信度（候補上の softmax 最大値）の累積積が `--draft-conf` 未満になった所で打ち切り、確信できる接頭辞だけを検証。さらに「1 ステップの出力トークン数の EWMA < 0.9 × ステップコスト見積もり（通常デコード比 `1.38 + 0.19·d`、ドラフト 0 本なら 1.26）の EWMA」が続く区間は通常デコードへ退避し、8 ステップ毎に 6 ステップ試行して自動復帰（`SpecGate`）。実測時間を見ないので、同じ seed なら退避も含めて毎回同じ出力になる。
  - **ドラフト高速化**（4.11 → 2.5 ms/step, D=3）: QKV / Gate+Up / K_ctx+V_ctx の重み縦積み（追加 VRAM なし）、Q/K 正規化＋RoPE＋KV 書込の融合、残差加算＋RMSNorm＋Q8_1 の融合、注意出力の Q8_1 融合、最終層は予測行（D 行）だけ計算、draft / 小 inject の CUDA Graph 化（位置・アンカーはデバイス側 `DraftCtl` から読む）。`k_draft_attn_dev` は 16 バイトベクトルロード・3 ヘッド GQA 共有・CUDA Graph 安全な固定 4 分割 Split-K に対応し、長文脈（10.6k）の draft を `3.54 → 2.80 ms/step`（−21%）へ短縮。
  - **低ランク Markov ヘッド**: `P = LM · W_ho`（201k × 256, Q8_0 51 MB）をロード時に事前計算し、スロット毎の 463 MB LM ヘッド再計算を 51 MB の GEMV に置換。全語彙・厳密なまま（受理率は従来の厳密版と同等）。

## OpenAI 互換サーバとプレフィックスキャッシュ

- **OpenAI 互換 HTTP/1.1 + SSE サーバ**: POSIX ソケットのみで `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`（`<|content_thinking|>` → `reasoning_content` 分離、SSE ストリーミング）を提供。`--draft-model` 指定時は全リクエストを投機デコード（`/health` に `"speculative": true`）。
  - **任意長プレフィックスキャッシュ**（`--prefix-cache-slots`, 既定 4）: プロンプトの任意位置の状態（Full 層 KV 全位置・SWA 層 KV 直近 `n_swa`・short-conv、DSpark 文脈 KV と extra feature）を pinned ホストメモリに保存し、次のリクエストがその接頭辞を共有すれば復元して残りだけ prefill。どこで取るかは [prefix_plan.hpp](../include/inkling/prefix_plan.hpp) が決める（単一系列・連続バッチ共通）:
    - **プロンプト全体**（長さ `L`）: 次のターンのチャットが丸ごと再利用する（Turn 1 が 700 トークンなら Turn 2 は `cached_tokens=700`）。同じプロンプトの再送は、これを丸ごと復元して保存しておいた最初のトークンのロジットから選ぶので prefill をしない（`cached_tokens` = `L`）。単一系列では生成後に snapshot から保存（SWA リングが上書きされない範囲なら TTFT に乗らない）、連続バッチでは最初のトークンを返した後に保存。
    - **直近プロンプトとの共通接頭辞**（長さ `K`）: 直近 16 件のプロンプト（トークンと画像タグのみ）との最長共通接頭辞を求め、今回のプロンプトの途中で分岐していれば prefill を `K` で区切ってその場で保存する。共通 system / tool プロンプト（A → B → C の 3 件目から system 部分を復元）に効く。画像スパンの途中では切らず、画像ハッシュが違えばそこで止める。キャッシュが 1 スロットなら `K` だけを残す。
    - 復元後の prefill は同じ位置で分割した prefill とビット一致する。ただし分割で以降のチャンク境界がキャッシュ無しとずれるため、キャッシュ無しとはチャンク形状の違いによる丸め差がある（チャンク 512 のキャッシュ無し prefill 自体がトークン逐次デコードと同程度に離れている。`test_kernels` の反復プロンプトで cos 0.96〜0.996、自然文で 0.996 以上、argmax 一致）。チェックポイントが 512 の倍数の位置なら従来どおりビット一致。`usage.prompt_tokens_details.cached_tokens` で報告。

## 連続バッチ処理

- **連続バッチ処理（Stage 4B, `--max-batch N`, N ≤ 32）**: スロット毎に独立した KV（`[max_batch, cache_len, kv_dim]`）と short-conv 状態（`[max_batch, n_steps, …]`）を持ち、`decode_batch` で最大 32 系列を 1 フォワードでデコード。各行は自分の位置・スロットで QKV ポスト処理（`k_qkv_post_proj_slots`）、GQA attention（slot 対応 `k_attn_gqa`）、`Wo + attn_post_conv` / `MoE + ffn_post_conv`（slot 対応エピローグ）を行い、16 行までは `decode_step` とビット一致（4 系列同時 vs 単独で 96/96 トークン一致、temp 0.7 行を含む）。MoE は系列間でエキスパートを重複排除（1 エキスパート最大 4 トークンのエントリ、[moe.cu](../src/kernels/moe.cu) `k_moe_route_groups`）。さらに `k_gemv_soa_q8_0` の K-タイリング、`k_moe_down_dedup` の動的 shared memory 化＋並列 `SLOTS` エピローグ、全行 greedy 時のバッチ化サンプラにより `B=32` で 500+ t/s を達成。`--mode serve` では 1 GPU ワーカースレッドのスケジューラがスロット割当・チャンク単位 prefill のインターリーブ・バッチデコード・SSE 切断キャンセル・スロット対応プレフィックスキャッシュを行う。`max_batch = 1` は従来経路のまま（追加 VRAM なし、CUDA Graph、DSpark）。

## Packed Prefill

- **Packed Prefill（`InklingEngine::prefill_slots_packed`）**: 複数スロットの prefill チャンクを 1 フォワード（合計 `≤ prefill_chunk` 行）にまとめる。トークン単位の処理（DepthAttn・RMSNorm・ループ制御・QKV / sink / conv-tap 射影・`Wo`・MoE ルータとエキスパート・LM ヘッド）は全行で 1 回、系列の状態を持つ 4 つ（K/V short-conv + キャッシュ書込 `launch_qkv_post_proj`、attention、`attn_post_conv`、`ffn_post_conv`）だけをセグメント毎にそのスロットの KV / conv 状態で回す（MoE は `PackedConvSeg` を受けて全行の縮約後にセグメント毎の post-conv）。LM ヘッドは `want_last_logits` のセグメント末尾行だけ。`EmbedOverride`（Vision）もセグメント内オフセットのまま使える。1 セグメントなら `prefill_slot_chunk` そのもの。サーバの `prefill_step` は prefill 中のジョブを受付順に `prefill_chunk` トークンまで詰め、最初のトークンを全ジョブ分返してから（プロンプト末尾の）チェックポイントを取る。同じ系列を別スロット・別の行オフセットに詰めると logits・後続デコードがビット一致（全 KV 型・`B ≤ 8 / ≤ 16 / > 16` の各経路）。単独チャンクとは B に依存する GEMM / MoE 経路の違いだけずれる（argmax 一致、cos 0.995〜0.9999。単独 prefill をチャンク分割し直したときのずれと同程度）。

## KV キャッシュ量子化

- **KV キャッシュ量子化（Stage 5, `--kv-dtype f16|int8|int4`）**: 本体 48 論理層の K/V を 32 要素グループ単位で量子化。`int8` は対称 `[-127, 127]` + グループ毎 `half` スケール（1 行 1088 B = f16 の 53.1%）、`int4` は非対称 `[0, 15]` + グループ毎 `half2(scale, min)`（640 B = 31.25%）。1 トークン行は `[データ | スケール]` の自己完結バイト列で、スロット・SWA リング・プレフィックスチェックポイントは行バイト数だけで扱う。書込は `k_qkv_post_proj*` の 1 ワープ反復 = 1 グループ（`warp_reduce_max` / `min`、共有メモリ不要）、読出は `k_attn_gqa` の 1 レーン（16 要素）が 1 グループ内に収まりスケール・`min` 括り出し（`q_sum` / `v_bias`）＋ log2 `exp2f` で高速化し、長文脈（8192 以上）では GQA 共有 + 16 split により `int8/int4` 32k で +4.1〜4.6% 向上。タイル化プリフィルは `kv_load8_h` の `i8x4_to_half2x2` / FP16 ビット差し込みで共有メモリ読込時だけ FP16 に戻す。量子化ロジックは [kv_quant.cuh](../src/kernels/kv_quant.cuh) の 1 箇所。全カーネルが `KVCacheType` のテンプレート引数で分岐するので、既定 `f16` は従来とビット一致・追加分岐なし。DSpark のドラフト KV は f16 のまま。

## Paged KV と GPU 常駐プレフィックス共有

- **Paged KV + GPU 常駐プレフィックス共有（`--paged-kv`、`--max-batch > 1` で既定 ON）**: 全論理層の K/V を 16 トークン単位のブロックプール（Full 層用と SWA 層用の 2 プール）に置き、スロット毎のブロックテーブルで引く。`max_batch × ctx` の静的確保をやめ、1 本の長い系列が短い系列の残したブロックを使える。SWA 層は窓を出たブロックを即プールに返す（スロット毎のリング `(n_swa + max(64, chunk) − 1) / 16 + 2` ブロック）。プレフィックスキャッシュは GPU 上のブロック参照（`cache_ref`）と short-conv スナップショット（約 3.5 MiB、pinned ホスト）だけで持ち、登録・復元とも K/V を 1 バイトもコピーしない。共有ブロックの途中から書くときだけ、その部分ブロックを 1 カーネル（`launch_kv_copy_block`）でコピーする（copy-on-write）。完全なブロックは連鎖ハッシュ（トークン + 画像タグ）で重複排除（プロンプト全体のエントリと seed 付きのリクエストのエントリは、登録したスロットのブロックをそのまま持つ）。プール不足時は LRU でプレフィックスを追い出し、スケジューラは空き + 追い出し可能ブロックで受付を判断する。管理部は CUDA 非依存の [paged_kv.hpp](../include/inkling/paged_kv.hpp)。`--no-paged-kv` と `max_batch = 1` は従来経路のまま（ビット一致）。
