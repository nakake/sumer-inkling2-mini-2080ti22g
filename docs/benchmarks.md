# RTX 2080 Ti (22GB) 実測ベンチマーク

日付つきの計測と検証の履歴です。全体比較の表は [README](../README.md#全体比較-p-512--n-128--r-3-等) にあります。

モデル: `Inkling-2-Mini-UD-Q4_K_XL`（VRAM 使用量: Mainline/Unsloth 重み 16.36 GB + KV/作業領域 ~1.37 GB ≒ 17.72 GB / 22.0 GB（DSpark 併用ピーク 19.0 GiB は Stage 3B 計測））

## DSpark 投機デコード（Stage 3A + 3B, `--mode run --chat --ctrl-dtype fp16`, 2026-11-23）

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

## コンテキスト長別（Mainline, `ctrl=fp16`, `-n 64 -r 1`）
| コンテキスト長 | プリフィル Stage 3B | プリフィル Stage 4A | デコード |
|---:|---:|---:|---:|
| 512 | 1959 t/s | **2456 t/s** | 88.0 t/s |
| 4096 | 1484 t/s | **2278 t/s** | 84.9 t/s |
| 8192 | 1342 t/s | **2208 t/s** | 83.1 t/s |
| 16384 (`--ctx 16512`) | 1133 t/s | **2091 t/s** | 79.7 t/s |

## Stage 4A（2026-11-23）

- **GPU 確率サンプラ**（非投機 `--mode run --chat --ctrl-dtype fp16 -n 128`, `temp 0.7 / top-p 0.9`）: EN 76.60 → **98.88 t/s**、JA 76.51 → **98.96 t/s**（greedy 99.6 t/s とほぼ同等、CG OFF でも 95.6 t/s）。サンプラ単体は約 55–72 µs/トークン（従来約 3 ms）。`build_target_dist` との TV 距離は 100k サンプルで 0.0026–0.0084（フォールバック 2 構成は順位 5 ビンで 0.0036）。
- **プリフィル pp512 の内訳**（nsys, 1 パス）: MoE grouped 108.6 → 約 58 ms、Attention 32 → 約 7 ms、q8_0 dequant 約 7 ms。
- **精度**: 1323 トークン教師強制 NLL 1.597138 → **1.597097**（`--prefill-fp32-accum` 時 1.597384）。verify-logits は top1 一致、cos は Stage 3B 比 0.9993–0.9997。Stage 3B 自身もチャンク長 512 → 256 / 128 で cos 0.9993 になる（丸め順序への感度と同水準）。
- **SWA リング長の修正**: `n_swa + 64` → `n_swa + max(64, chunk)`。512 トークンチャンクは位置 1088 以降、先頭クエリがまだ読む鍵を自チャンクの書き込みで上書きしていた（`nll` モードは 64 トークンチャンクのため影響なし）。
- **プレフィックスキャッシュ**（1890 トークンのシステム＋ユーザー、Turn 2 は +18〜116 トークン）: Turn 2 の prefill 933〜968 ms → **266〜304 ms**（復元 61 ms / 212 MB、残り 354〜470 トークンを prefill）。キャッシュ有無・DSpark 有無の 4 通りで出力が完全一致。
- greedy の FNV-1a: JA は Stage 3B と同一。EN は prefill の丸め差で途中のトークンが変わる（`--prefill-fp32-accum --no-tiled-attn` で Stage 3B とビット一致）。DSpark greedy は全構成で非投機と一致。

## Stage 4B 連続バッチ処理（2026-11-23, Mainline, `ctrl=fp16`）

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

## Stage 5 KV キャッシュ量子化（2026-11-24, Mainline, `ctrl=fp16`, GPU 1 = RTX 2080 Ti 22 GB）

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

[README の KV キャッシュ量子化](../README.md#2-openai-互換-http--sse-サーバ---mode-serve) に、`--max-batch > 1 --no-paged-kv` で `--ctx` を省略したときの既定の表があります。

**HTTP 実負荷**（`--max-batch 16 --chunk 256`、約 820 トークンの共通システムプロンプト + EN/JA 16 並列、greedy / temp 0.7、SSE / 非ストリーム混在、`max_tokens 96`）: `int8 --ctx 4096`・`int4 --ctx 8192` とも `/health` が `"kv_dtype"` を返し、実行中 `active_slots=16`、全 16 件が 13.7 s で完了（111.9 t/s、prefill 込み）。同じシステムプロンプトの再送で `cached_tokens=768`。`SIGTERM` で `exit=0`、GPU 1 は 0 MiB に戻る。

## OpenAI API 拡張の検証（2026-11-24, GPU 1 = RTX 2080 Ti, `--kv-dtype int8`）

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

## CUDA レビュー修正・最適化（Pack 1〜3, 2026-11-24, GPU 1 = RTX 2080 Ti）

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

## Packed Prefill（2026-11-24, GPU 1 = RTX 2080 Ti）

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

## Paged KV + GPU 常駐プレフィックス共有（2026-11-24, GPU 1 = RTX 2080 Ti）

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

## 改変モデル・動的変更（Mainline, `-p 64 -n 64 -r 1`, `ctrl=fp16`）
| 設定 | `pp64` | `tg64` |
|---|---:|---:|
| `--loop-passes 1` (24 論理層) | 1688.26 t/s | 171.78 t/s |
| `--loop-passes 2` (36 論理層) | 1001.55 t/s | 114.68 t/s |
| `--loop-passes 3` (48 論理層) | 723.50 t/s | 86.26 t/s |
| `--loop-passes 4` (60 論理層) | 563.65 t/s | 68.63 t/s |
| `--top-k 4` | 866.12 t/s | 102.65 t/s |
| `--top-k 6` | 784.49 t/s | 94.93 t/s |
| `--top-k 8` | 721.64 t/s | 86.21 t/s |

## Vision（inkling2v）実装・Tensor Core 最適化（2026-11-24, GPU 1 = RTX 2080 Ti）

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
- **`llama.cpp` マルチモーダル logit 数値照合**（[verify_multimodal_llama_cpp.py](../tools/verify_multimodal_llama_cpp.py)、Mainline GGUF + `llama.cpp 06f94e6`、プロンプトトークン一致、48 ステップ教師強制）:
  - `320×320 RGB`: prefill cos `0.999946`, top1 一致, top5 5/5, greedy **49/49**, max decode KL `9.1e-3`（`--vision-fp16-accum`: cos `0.999927`, greedy 49/49）
  - `333×217 RGB`（`-1.0` パディング境界）: prefill cos `0.999288`, top1 一致, top5 4/5, greedy 48/49（step 35 近接タイ反転）
  - `160×120 RGBA`（`204/153` チェッカーボード合成）: prefill cos `0.998956`, top1 一致, top5 4/5, greedy **49/49**, max decode KL `7.4e-3`
- **JPEG EXIF Orientation 実モデル E2E**（`240×360` 縦長画像、`--ctrl-dtype fp16`）: `EXIF=6`（格納 `360×240`）と `EXIF=3` が両方 `[Vision] 240×360 -> 9×6 = 54 tok` として認識され、正立 `EXIF=1` に対し prefill cos `0.999940` / `0.999942`・top1 一致・top5 5/5・出力内容一致（EXIF 無し横倒し対照は `360×240`, cos `0.987`）。
- **超大画像自動リサイズ**: `3840×2160 → 2400×1350`（8160 patches）、`4032×3024 → 2080×1560`（8112 patches）、`8192×1024 → 5120×640`（8192 patches）。
- **量子化 `mmproj`**（`Inkling-2-Mini`, `llama-quantize b12588` vs `mmproj-F16`）:
  - `Q8_0`: VRAM **`609.7 → 327.5 MiB`**（−46%）、`640×640` 埋め込み cos **`0.999845`**（max_abs `0.036`）、ウォームエンコード `640×640` `28.9 → 31.7 ms` / `1600×1200` `138 → 140.3 ms`、`verify-logits`（prefill + 16 ステップ、2 画像）prefill cos `0.999893` / `0.999885`・decode top1 **16/16**・max KL `2.9e-3` / `5.6e-3`。
  - 参考: `Q6_K` `254.6 MiB`（cos `0.99844`）、`Q4_K_M` `203.6 MiB`（cos `0.98351`、混在 QKV 経路）。

## 他エンジンとの比較（公開値、2026-11-26 調べ）

`llama.cpp`・[Strata](https://github.com/Niko1221/Strata)・[octoling](https://github.com/mikan-919/octoling) が公開している Inkling 2 Mini の値との比較です。GPU も重みも揃っていないので、各エンジンの最速値を並べています。他エンジンの値はこちらでは再計測していません。

### 各エンジンの最速値（t/s）

| エンジン | GPU / 重み | 単発・投機なし | 単発・投機あり | prefill | 同時実行の合計 |
|---|---|---:|---:|---:|---:|
| `inkling-engine` | RTX 2080 Ti 22 GB / UD-Q4_K_XL | 99.4 | 141.7（HTTP の tool calling で 143〜149） | 2462 | 512（B=32） |
| octoling（`2354069` / `969c383`） | RTX 5060 Ti 16 GB / SQ-10 | 98.3 | 142.1（合成入力では 311.5） | 約 2060 | 非対応 |
| Strata（0.2.19 時点） | RTX 5090 32 GB / SQ-10・SQ-20 | 公開値なし | 250.3（SQ-10）、198.9（SQ-20） | 11306（SQ-20） | 4089.7（64 並列、SQ-20） |
| `llama.cpp` master（`2d5b3ddde`） | RTX PRO 6000 Blackwell / IQ4_NL | 102.9 | 90.9（RTX 5070 Ti、AD-IQ3_S） | 4994（pp512） | 公開値なし |
| `llama.cpp` + PR #33060（未マージ） | 同上 | 132.4 | — | 5930（pp512） | — |

- `inkling-engine` の 512 t/s は `INKLING_BATCH_MOE_GROUPED_MIN_B=24` を指定した値で、既定設定は約 500 t/s、HTTP 実負荷（32 並列）は 330 t/s。
- octoling の prefill は 1,000 トークン 485 ms からの換算。
- Strata の 250.3 t/s はコード生成の値。同じ表の RTX PRO 5000 では chat 154.4 に対し math 214.5 で、入力の種類で大きく変わる。

### 条件が近い比較

| 相手 | 相手の値 | `inkling-engine` |
|---|---|---|
| Strata、RTX 2080 Ti 11 GB、SQ-10 hybrid | 単発 42.8 / prefill 1304 / 16 並列 145+ | 単発 99〜142 / prefill 2462 / 16 並列 419 |
| Strata 0.2.21、RTX 4090、UD-Q4_K_XL、32K プロンプト後 | 92 | 73.6（`-p 32768`、f16、投機なし） |
| Strata 0.2.21、RTX 5090、UD-Q4_K_XL の prefill | 6967 | 2462 |
| `llama.cpp`、同じ RTX 2080 Ti（自前計測、[README](../README.md#全体比較-p-512--n-128--r-3-等)） | master 37.28 / `06f94e6` 67.42、pp512 1501 | tg128 88.02、pp512 2456 |
| Strata 0.1.66、RTX 5060 Ti、SQ-10（octoling による計測） | 投機あり 78〜114 | —（octoling は同条件で 100〜142） |
| Maya（Strata とは別のエンジン）、RTX 3090、UD-Q4_K_XL | 投機なし 128.7 / prefill 2742（4K） | 投機なし 99.4 / prefill 2278（4K） |

Strata の RTX 2080 Ti は VRAM 11 GB で expert の一部を RAM に置く構成なので、22 GB に全部載せているこちらとは対等ではありません。

### 読むときの注意

- **GPU の世代差**: デコードはメモリ帯域で頭打ちになる。公称仕様からの概算で、RTX 5090 と RTX PRO 6000 Blackwell は約 1792 GB/s、RTX 3090 は 936 GB/s、RTX 2080 Ti は 616 GB/s、RTX 5060 Ti は 448 GB/s。
- **重みの違い**: SQ-10 は 10.5 GB、UD-Q4_K_XL は 16.4 GB で、1 トークンあたりに読む量が違う。SQ-10 は Strata の公開値で WikiText-2 の perplexity が +0.320（6.141 → 6.461）。
- **投機ありの値**: コードや繰り返しで伸び、散文では伸びない。エンジンごとに測った入力が違う。
- **出力の一致**: `inkling-engine` は greedy で投機なしと 100% 一致する。octoling と Strata は、投機ありの出力が投機なしと変わりうると明記している。
- **`llama.cpp` の値**: 公式のベンチ表はなく、PR・issue のコメントから拾った。Inkling 2 向けの高速化 PR は多くが未マージ。
- **Strata の値の時点**: Hugging Face の表は 0.2.19 時点。0.2.21 で小さいカードが大きく速くなったとあるので、RTX 2080 Ti の 42.8 t/s は古い可能性がある。

### 出典

- octoling: [README](https://github.com/mikan-919/octoling#性能)
- Strata: リリースノート [v0.2.19](https://github.com/Niko1221/Strata/releases/tag/v0.2.19)・[v0.2.21](https://github.com/Niko1221/Strata/releases/tag/v0.2.21)、[Hugging Face のモデルカード](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata)
- Maya: [UnbiasedStrata の `bench/inkling/README.md`](https://github.com/robertkarl/UnbiasedStrata/blob/main/bench/inkling/README.md)
- `llama.cpp`: [PR #33060](https://github.com/ggml-org/llama.cpp/pull/33060)（master と PR の tg128 / pp512）、[PR #32218](https://github.com/ggml-org/llama.cpp/pull/32218)（DSpark、RTX 5070 Ti）
