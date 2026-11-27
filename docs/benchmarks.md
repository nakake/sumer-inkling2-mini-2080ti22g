# RTX 2080 Ti (22GB) 実測ベンチマーク

NVIDIA GeForce RTX 2080 Ti (22GB / Turing `sm_75`) での実測値まとめです。

- **対象モデル**: `Inkling-2-Mini-UD-Q4_K_XL`（Mainline / Unsloth）
- **基本 VRAM 使用量**: 重み 16.36 GB + KV / 作業領域 約 1.37 GB ≒ **17.72 GB / 22.0 GB**（DSpark 併用時ピーク 19.0 GiB）
- **基本フラグ**: 特に注記のない限り `--ctrl-dtype fp16`・CUDA Graph ON

---

## 1. 単一系列（基本性能・コンテキスト長・KV 量子化）

### 全体比較（`-p 512 -n 128 -r 3` 等）

| 構成 | `pp512` | デコード速度 | 備考 |
|---|---:|---:|---|
| `llama.cpp` master（参考・同 GPU） | — | 37.28 t/s | ベースライン |
| `llama.cpp` `06f94e6`（参考・同 GPU） | 1501.46 t/s | 67.42 t/s | Mainline 形式のみ対応 |
| `sumer-inkling2-mini-2080ti22g` Mainline (`ctrl=fp16`, CG ON) | **2456.39 t/s** | **88.02 t/s** | 上記 `llama.cpp` 比 `pp512` +64% |
| `sumer-inkling2-mini-2080ti22g` Unsloth (`ctrl=fp16`, CG ON) | 2431.56 t/s | 87.82 t/s | Mainline と `cos=1.00000000` / `max_abs=0` |
| `sumer-inkling2-mini-2080ti22g` Mainline (`ctrl=fp16`, CG OFF) | 1944 t/s | 83.56 t/s | CUDA Graph の効果確認 |
| `sumer-inkling2-mini-2080ti22g` 単発 `p=1` (`ctrl=fp16`) | — | **90.16 t/s** | プリフィル負荷なし |
| `sumer-inkling2-mini-2080ti22g` 実チャット（EN/JA, `n=64`, greedy） | — | **99.3〜99.4 t/s** | `--mode run --chat` |
| `sumer-inkling2-mini-2080ti22g` 実チャット（EN/JA, `n=128`, `temp 0.7 / top-p 0.9`） | — | **98.9〜99.0 t/s** | GPU 確率サンプラ（約 55〜72 µs/トークン） |

### コンテキスト長・KV 量子化別（`--mode bench -n 64 -r 1`）

| `-p` | `f16` (pp / tg) | `int8` (pp / tg) | `int4` (pp / tg) | ピーク VRAM (`f16` / `int8` / `int4`) |
|---:|---:|---:|---:|---:|
| 512 | **2462** / 87.63 t/s | 2404 / 87.65 t/s | 2391 / 87.49 t/s | 18693 / 18309 / 18101 MiB |
| 4096 | **2270** / 85.05 t/s | 2236 / 85.04 t/s | 2218 / 85.16 t/s | 18693 / 18309 / 18101 MiB |
| 16384 | **2085** / 79.71 t/s | 2059 / **80.84 t/s** | 2034 / **81.32 t/s** | 18725 / 18309 / 18133 MiB |
| 32768 (`--ctx 65536`) | **1890** / 73.57 t/s | 1848 / **76.27 t/s** | 1833 / **76.69 t/s** | 20229 / 19109 / 18581 MiB |

- prefill は逆量子化コストのぶん `int8` / `int4` が 1〜4% ほど遅い一方、長文脈デコードでは読み込む KV 容量が減るため `int8` / `int4` の方が高速になります（`32k` で +3.7% / +4.2%）。

### 最大コンテキスト長と品質（22 GB VRAM、`--chunk 256`）

| `--kv-dtype` | 1 行あたり (K/V 各) | f16 比 | 載る最大 `--ctx` | ピーク VRAM | 長文脈実測 | 1322 tok NLL (prefill / decode) |
|---|---:|---:|---:|---:|---|---:|
| `f16`（既定） | 2048 B | 100% | 98,304 | 21013 MiB | — | 1.5969 / 1.7661 |
| `int8` | 1088 B | 53.1% | **196,608** | 21045 MiB | `-p 131072`: pp 1077.5 / tg64 50.85 t/s | 1.5959 / 1.7713 |
| `int4` | 640 B | 31.25% | **327,680** | 20897 MiB | `-p 262144`: pp 726.3 / tg64 37.02 t/s | 1.5995 / 1.7460 |

- `int8` / `int4` とも NLL 差は丸め順序の揺れと同程度で、各形式内で greedy と DSpark greedy、および `temp 0.7` の CUDA Graph ON / OFF が完全一致します。

---

## 2. 投機的デコード（DSpark）

条件: `--mode run --chat --ctrl-dtype fp16`、モデル `Inkling-2-Mini-UD-Q4_K_XL` + `dspark-Inkling-2-Mini-Q8_0`（ピーク VRAM 19.0 GiB）。全 greedy 構成で非投機と 100% トークン一致（FNV-1a ハッシュ一致）を確認済み。

| 構成 | EN `n=64` | EN `n=128` | JA `n=64` | JA `n=128` | draft 時間/step |
|---|---:|---:|---:|---:|---:|
| 非投機 | 99.28 t/s | 98.85 t/s | 99.39 t/s | 98.91 t/s | — |
| 固定 `D=1` | 121.39 t/s | 105.97 t/s | 101.73 t/s | 106.62 t/s | 2.09 ms |
| 固定 `D=2` | 126.46 t/s | 105.79 t/s | 102.06 t/s | 113.04 t/s | 2.35 ms |
| 固定 `D=3` | **141.72 t/s** | 106.31 t/s | 100.27 t/s | 107.00 t/s | 2.59 ms |
| 固定 `D=3, rescore=64`（近似） | 126.92 t/s | 95.87 t/s | 95.77 t/s | 101.31 t/s | 2.21 ms |
| **適応（既定: `D≤3, conf=0.45`）** | 139.62 t/s | **113.99 t/s** | **112.19 t/s** | **116.30 t/s** | — |

- **長文脈（10.6k, `-n 64`）**: **107.6 t/s**（draft 2.80 ms/step、greedy 完全一致）。
- **OpenAI API 機能との併用（HTTP, greedy, 非投機 → DSpark）**:
  - 通常チャット: `96.1 → 111.4 t/s`
  - Tool Calling: `143〜149 t/s`
  - `json_schema`（思考込み）: `89.6 → 104.3 t/s`（221/221 一致）
  - `penalties`（pres 0.8 / freq 0.6）: `95.1 → 98.2 t/s`（96/96 一致）
  - `logprobs`（top 5）: `84.9 → 94.6 t/s`（64/64 一致、max logprob 差 `0.0`）
- **Paged K/V + 連続バッチ併用**（`--max-batch 8 --kv-dtype int8 --paged-kv --draft-model`, ピーク 20147 MiB）:
  - 単発リクエスト時は自動で投機デコード（**116〜124 t/s**、非投機 94 t/s）
  - 4 並列バースト時は自動で連続バッチへ切替（約 52 t/s/req、全件非投機とバイト一致）

---

## 3. 連続バッチ処理・Paged K/V・Packed Prefill

### 連続バッチスループット（`--mode bench-batch -p 128 -n 128 -r 2 --ctrl-dtype fp16`）

| 構成 (`--kv-dtype` / `--max-batch` / `--ctx`) | B | `decode_step` | `per_seq` | `aggregate` | ピーク VRAM |
|---|---:|---:|---:|---:|---:|
| `f16` / 8 / 4096 | 1 | 10.81 ms | 92.52 t/s | 92.52 t/s | 20803 MiB |
| `f16` / 8 / 4096 | 4 | 18.01 ms | 55.53 t/s | 222.14 t/s | 20803 MiB |
| `f16` / 8 / 4096 | 8 | 23.84 ms | 41.95 t/s | 335.57 t/s | 20803 MiB |
| `f16` / 16 / 1024 | 16 | 37.12 ms | 26.94 t/s | 431.03 t/s | 20721 MiB |
| `f16` / 32 / 512 | 32 | 63.79 ms | 15.68 t/s | **501.65 t/s** | 20787 MiB |
| `f16` / 32 / 512（`INKLING_BATCH_MOE_GROUPED_MIN_B=24`） | 32 | 62.44 ms | 16.01 t/s | **512.46 t/s** | 20787 MiB |
| `int8` / 16 / 4096 | 16 | 38.17 ms | 26.20 t/s | 419.18 t/s | 20497 MiB |
| `int8` / 32 / 1024 | 32 | 66.48 ms | 15.04 t/s | 481.34 t/s | 20979 MiB |
| `int4` / 16 / 8192 | 16 | 37.84 ms | 26.43 t/s | 422.85 t/s | 20049 MiB |
| `int4` / 32 / 4096 | 32 | 66.30 ms | 15.08 t/s | 482.66 t/s | 21075 MiB |

- **HTTP 実負荷**（実チャット・prefill 込み・`max_tokens 256`）: 16 並列 **316.8 t/s**、32 並列 **329.6 t/s**（実チャットではエキスパートが分散するため、既定の重複排除カーネルが最速）。
- **Paged K/V のオーバーヘッド**: `bench-batch`（`B=16`, `int8`, `ctx=4096`）で `decode_step` 36.10 ms → 36.21 ms（**+0.3%**）。

### Paged K/V + Packed Prefill による TTFT 短縮

条件: HTTP 16 同時リクエスト（`--max-batch 16 --kv-dtype int8 --ctx 4096 --chunk 256`, SSE, greedy, `max_tokens 32`、3 回中央値）。

| ケース | 方式 | p50 TTFT | max TTFT | burst 完了 | `cached_tokens` |
|---|---|---:|---:|---:|---:|
| 共通システム 634 tok + 22〜25 tok × 16 | 従来（ホストキャッシュ 32 枠） | 1468 ms | 1922 ms | 3041 ms | 634 |
| 共通システム 634 tok + 22〜25 tok × 16 | **Paged K/V + Packed Prefill** | **278 ms** | **465 ms** | **1538 ms** | 634 |
| 初見 16 件 × 33〜37 tok | 従来 | 599 ms | 611 ms | 1646 ms | 0 |
| 初見 16 件 × 33〜37 tok | **Paged K/V + Packed Prefill** | **368 ms** | **552 ms** | **1571 ms** | 0〜16 |

- Paged K/V では GPU 上のブロック参照付け替えと short-conv コピー（約 0.4 ms）のみでプレフィックスを共有するため、ホスト H2D/D2H 転送が不要になります。
- **長短混在（Paged K/V 既定 `--ctx 16384`）**: 11,696 tok × 1 件 + 約 130 tok × 15 件を同時処理し、16/16 正常完了（p50 TTFT 901 ms、burst 11.4 s）。
- 22 GB VRAM での非 Paged 時の既定 `--ctx` 表は [docs/server.md](server.md#kv-キャッシュ量子化--kv-dtype-f16int8int4) を参照してください。

---

## 4. Vision（`inkling2v`）

### 解像度別エンコード時間・HTTP E2E TTFT

| 解像度（LM トークン数） | ViT エンコード (FP32 累積) | ViT エンコード (`--vision-fp16-accum`) | HTTP E2E TTFT（既定 FP32 累積） |
|---|---:|---:|---:|
| `320×320` (64 tok) | 7.7 ms | 6.8 ms | — |
| `640×480` (192 tok) | 19.0 ms | 16.9 ms | — |
| `640×640` (256 tok) | 30.6 ms | 23.4 ms | 200.0 ms |
| `1024×768` (520 tok) | 50.0 ms | 48.3 ms | 372.1 ms |
| `1280×720` (576 tok) | 61.1 ms | 53.4 ms | 399.4 ms（キャッシュ時 141.1 ms） |
| `1600×1200` (1200 tok) | 138.4 ms | 132.3 ms | 771.6 ms |

### 量子化 `mmproj` 比較（`mmproj-F16` 基準）

| 形式 | VRAM | `640×640` 埋め込み cos | `640×640` / `1600×1200` エンコード |
|---|---:|---:|---:|
| `F16` | 609.7 MiB | 1.000000 | 28.9 / 138.0 ms |
| `Q8_0` | **327.5 MiB**（−46%） | **0.999845** | 31.7 / 140.3 ms |
| `Q6_K` | 254.6 MiB | 0.99844 | — |
| `Q4_K_M` | 203.6 MiB | 0.98351 | — |

### `llama.cpp` とのマルチモーダル数値照合

[verify_multimodal_llama_cpp.py](../tools/verify_multimodal_llama_cpp.py) による `llama.cpp 06f94e6` との 48 ステップ教師強制比較:

| テスト画像 | prefill cos | top1 一致 | greedy 一致 | max decode KL |
|---|---:|---:|---:|---:|
| `320×320 RGB` | 0.999946 | 一致 | 49 / 49 | 9.1e-3 |
| `333×217 RGB`（パディング境界） | 0.999288 | 一致 | 48 / 49 | — |
| `160×120 RGBA`（透過合成） | 0.998956 | 一致 | 49 / 49 | 7.4e-3 |

---

## 5. ランタイム改変（`--loop-passes` / `--top-k`）

条件: Mainline, `-p 64 -n 64 -r 1`, `--ctrl-dtype fp16`

| 設定 | `pp64` | `tg64` |
|---|---:|---:|
| `--loop-passes 1`（24 論理層） | 1688.26 t/s | 171.78 t/s |
| `--loop-passes 2`（36 論理層） | 1001.55 t/s | 114.68 t/s |
| `--loop-passes 3`（48 論理層・既定） | 723.50 t/s | 86.26 t/s |
| `--loop-passes 4`（60 論理層） | 563.65 t/s | 68.63 t/s |
| `--top-k 4` | 866.12 t/s | 102.65 t/s |
| `--top-k 6` | 784.49 t/s | 94.93 t/s |
| `--top-k 8`（既定） | 721.64 t/s | 86.21 t/s |
