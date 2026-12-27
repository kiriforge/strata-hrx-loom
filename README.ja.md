# Strata HRX-Loom

[English (README.md)](README.md) | **日本語**

[![Version](https://img.shields.io/badge/version-v0.3.1-blue.svg)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://img.shields.io/badge/CI-offline%20%2B%20hygiene-informational.svg)](.github/workflows/ci.yml)

[ROCm/hrx-system](THIRD_PARTY_NOTICES.md)（HRX-Loom）を基盤とする、AMD GPU 向けの**GGUF 変換不要・スタンドアロン高速推論エンジン**です。
**Qwen4-35B-A3B**（MoE + PLE + MTP）、**Meta Muse Glimmer 1.5 30B**（`muse-glimmer`）、および**汎用 Dense Transformer**（`gemma3`, `gemma2`, `gemma`, `llama`, `qwen2`, `qwen3`, `mistral`）を変換なしで直接実行します。

- **RDNA4（`gfx1201`）Wave32 WMMA 行列コア・バッチプレフィル＋FlashAttention-2＋16-WG GPU MoE グルーピング**
- **再利用可能な `SpeculativeGate`＋`blk.40` MTP `T=4` ゼロスナップショット検証＋ゼロ VRAM `SuffixDrafter`**
- **VRAM 超過モデルの自動オフロード**（VRAM → GTT ホスト共有メモリ → 再利用 DMA ステージング）および**単一ファイル内蔵 PLE 自動検出**
- **ゼロ外部依存 OpenAI 互換 API サーバー**（[`server.py`](server.py)、Python 標準ライブラリのみ）：`tools`/`tool_calls`、`reasoning_content` 分離、Prefix Cache、`--alias`、`--auto-unload`、`POST /api/unload`、Anthropic `POST /v1/messages` 互換アダプタ対応
- **マルチターゲット移植性ゲート**（[`verify_gate.py`](verify_gate.py)）：全 92 `.loom` を `amdgpu:gfx1201`（Wave32）、`amdgpu:gfx11-generic`（Wave32）、`amdgpu:gfx942`（Wave64）で検証

---

## 検証済みベンチマークハイライト（AMD Radeon RX 9070 XT, 16 GB VRAM）

「Linux」と書いた表以外は、Windows + AMD Radeon RX 9070 XT（`gfx1201`, 64 CU, 16 GB VRAM）での実測値です。他エンジンの数値は性能を測る参考指標として同一 GPU 上で併記しています。

> **表記の補足**: **`E2E`**（End-to-End）= トークナイズ・ホスト側オーバーヘッドを含む全体処理速度、**`GPU-only`** = GPU 実行時間のみの速度、**`ppN`** = N トークン入力のプレフィル速度、**`tgN`** = N トークン生成（デコード）速度。

### `v0.3.0` Linux 同一マシン A/B ベンチマーク（vs `llama.cpp b13714` Vulkan/RADV）

- **環境**: Ubuntu 24.04.5 LTS（Kernel `7.0.0-56-generic`）、AMD Ryzen 7 9700X、Radeon RX 9070 XT（`gfx1201`, 16,304 MiB）、Mesa `25.2.8`、`hrx-loom 0.3.0`
- **条件**: `llama.cpp b13714`（`26d4e0308`）`-dev Vulkan0 -ngl 999 -ctk f16 -ctv f16 -fa 1 -r 3` / Strata F16 KV, FA ON, greedy（`--temp 0`）, `n=3`（注記: `llama-bench -n 128` は `n_prompt=0, n_depth=0`、Strata `tg128` は 37–40 tok プロンプト後に計測）
- **実効帯域の算出基準**: `token_embd` を除いた 1 step 実読込重みサイズ基準（`Muse-Glimmer-1.5-30B Q4_K_XL`: `14.917 GB` / total `15.673 GB`、`IQ3_XXS`: `12.355 GB` / total `13.111 GB`）。公称 `640 GB/s` および 5 秒連続実測上限 `633.2 GB/s` に対する割合を併記。

| モデル | バックエンド / 配置 | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) | 実効帯域 (`-token_embd`) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` | Strata（`52/52` VRAM, `14.041 GiB`） | `1,335.03` (+41.8%) | `1,288.40` (+38.8%) | `40.08 ± 0.05` (+10.1%) | `597.9 GB/s` (93.4% / 94.4%) |
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` | `llama.cpp b13714` (Vulkan) | `941.26 ± 2.55` | `928.55 ± 1.56` | `36.41 ± 0.01` | `543.1 GB/s` (84.9%) |
| `Muse-Glimmer-1.5-30B-UD-IQ3_XXS` | Strata（`52/52` VRAM, `11.655 GiB`） | `1,345.04` (+42.6%) | `1,299.80` (+40.1%) | `45.47 ± 0.03` (+10.3%) | `561.8 GB/s` (87.8% / 88.7%) |
| `Muse-Glimmer-1.5-30B-UD-IQ3_XXS` | `llama.cpp b13714` (Vulkan) | `942.97 ± 1.56` | `927.69 ± 0.71` | `41.24 ± 0.01` | `509.5 GB/s` (79.6%) |
| `Qwen4-35B-A3B-UD-IQ2_XS` (`12.95+11.52 GB`) | Strata `--mtp 0`（`40/40` VRAM, `11.452 GiB`） | `3,246.66` (+17.6%) | `2,130.10` (-27.7%) | `142.56 ± 1.60` E2E (+21.9%) | — |
| `Qwen4-35B-A3B-UD-IQ2_XS` (`12.95+11.52 GB`) | Strata `--mtp 3`（`41/41` VRAM, `11.911 GiB`, accept `45.1%`, `2.37 tok/step`） | `3,089.02` (+11.9%) | `2,092.29` (-29.0%) | `180.30 ± 12.03` avg / `185.55` med (+54.2% / 1.54×, med 1.59×) | — |
| `Qwen4-35B-A3B-UD-IQ2_XS` (`12.95+11.52 GB`) | `llama.cpp b13714` (Vulkan) | `2,759.94 ± 39.73` | `2,946.92 ± 9.70` | `116.93 ± 0.14` | — |
| `Qwen2.5-VL-7B-Instruct-Q4_K_M` (`+mmproj-F16`) | Strata（`28/28` VRAM, `4.292 GiB`） | `4,221.39` (+71.3%) | `3,976.75` (+18.3%) | `118.79 ± 0.17` (+3.1%) | — |
| `Qwen2.5-VL-7B-Instruct-Q4_K_M` (`+mmproj-F16`) | `llama.cpp b13714` (Vulkan) | `2,464.40 ± 559.79` | `3,362.14 ± 4.39` | `115.23 ± 4.09` | — |
| `Phi-4-mini-instruct-Q4_K_M` | Strata（`32/32` VRAM, `2.816 GiB`） | `7,533.94` (+8.1%) | `6,957.43` (+6.9%) | `189.98` (+1.8%) | — |
| `Phi-4-mini-instruct-Q4_K_M` | `llama.cpp b13714` (Vulkan) | `6,970.20 ± 107.70` | `6,507.57 ± 4.41` | `186.54 ± 0.94` | — |

### `v0.3.0` Muse Glimmer 1.5 30B（Linux、投機なしの純デコード）

`--max-seq 4096`、`--dp4a-ultra`、F16 KV、prefill `chunk=512`、重みと KV はすべて VRAM、128 トークン生成、5 回の中央値。

| モデル | 入力 | プレフィル | **デコード E2E / GPU-only** |
| :--- | :--- | ---: | ---: |
| `UD-Q4_K_XL` | 34 トークン入力 | `258.8 tok/s` | **`39.64 / 39.66 tok/s`** |
| `UD-Q4_K_XL` | 2131 トークン入力 | `1,223.5 tok/s` | **`38.61 / 38.63 tok/s`** |
| `UD-Q4_K_XL` | 34 トークン入力、`--temp 0.7 --top-k 40 --top-p 0.95` | `257.9 tok/s` | **`39.23 / 39.46 tok/s`** |
| `UD-IQ3_XXS` | 34 トークン入力 | `224.1 tok/s` | **`45.42 / 45.44 tok/s`** |
| `UD-IQ3_XXS` | 2131 トークン入力 | `1,216.2 tok/s` | **`44.04 / 44.06 tok/s`** |
| `UD-IQ3_XXS` | 34 トークン入力、`--temp 0.7 --top-k 40 --top-p 0.95` | `222.5 tok/s` | **`44.84 / 45.01 tok/s`** |

他のプログラムの VRAM 使用が多く、KV がシステムメモリ（GTT）に移ると、長文入力後のデコードは約 28.3 ms/token（`UD-Q4_K_XL`）、25.6 ms/token（`UD-IQ3_XXS`）、つまり 35 / 39 tok/s に下がります。

> **以前の表について**: `v0.3.0` より前の Dense モデルの `E2E` デコード値は、プレフィルの結果である最初の 1 トークンを含みます。`N/(N-1)` だけ高く、`tg64` で 1.6 %、128 トークンで 0.8 % の過大表示です。

### 1. バッチプレフィル（RDNA4 Wave32 WMMA + FlashAttention-2、2w+5r ウォーム中央値）

| モデル / 条件 | **Strata HRX-Loom E2E** | **Strata HRX-Loom GPU-only** | 参考実測（同一 GPU） | 参考比 |
| :--- | ---: | ---: | ---: | :--- |
| `Qwen4 Q2_K_XL` `pp512`（`chunk=512, mtp=3`） | **`3,347.53 tok/s`** | **`3,890.24 tok/s`** | `RustingStrata v1.8.8`: `2,382.3` | **E2E +40.5% / GPU 1.63×** |
| `Qwen4 Q2_K_XL` `pp512`（`chunk=512, mtp=0`） | **`3,402.56 tok/s`** | **`3,860.97 tok/s`** | `RustingStrata v1.8.8`: `2,361.4` | **E2E +44.1% / GPU 1.64×** |
| `Qwen4 Q2_K_XL` `pp2048`（`chunk=1024, mtp=3`） | **`3,633.10 tok/s`** | **`4,133.79 tok/s`** | `RustingStrata v1.8.8`: `2,871.6` | **E2E +26.5% / GPU 1.44×** |
| `Qwen4 Q2_K_XL` `pp2048`（`chunk=1024, mtp=0`） | **`3,692.08 tok/s`** | **`4,204.57 tok/s`** | `RustingStrata v1.8.8`: `2,990.0` | **E2E +23.5% / GPU 1.41×** |
| `Gemma 3 4B Q4_K_M` `pp512`（`chunk=512`） | **`7,315.73 tok/s`** | **`7,675.27 tok/s`** | `llama.cpp Vulkan`: `7,432.67` | **GPU-only +242.6 tok/s** |
| `Gemma 3 4B Q4_K_M` `pp2048`（`chunk=1024`） | **`8,618.27 tok/s`** | **`9,073.97 tok/s`** | `llama.cpp Vulkan`: `7,892.03` | **E2E +9.2% / GPU 1.15×** |
| `Gemma 3 4B Q4_K_M` `pp2048`（`chunk=2048`） | **`8,822.33 tok/s`** | **`9,325.02 tok/s`** | `llama.cpp Vulkan`: `7,892.03` | **E2E +11.8% / GPU 1.18×** |
| `Gemma 3 27B Q4_K_M` `pp256`（`GTT 25L, c=64`） | **`202.51 tok/s`** | **`202.98 tok/s`** | — | **初期 DP4A 比 6.7×** |

### 2. デコード・投機デコード（`Qwen4-35B-A3B`）

| モード / エンジン | 合成（`synth`） | 自然文（`natural`） | 備考 |
| :--- | ---: | ---: | :--- |
| **Strata HRX-Loom (`T=1`)** | — | **`146–153 tok/s`** | 4 量子化モデル横断 |
| **Strata HRX-Loom (`MTP=3 + Suffix`)** | **`393.85 tok/s`** | **`197.04 tok/s`** | `draft_vocab=65536`、`SuffixDrafter` 全ヒット時 |
| **Strata HRX-Loom (`MTP=3`, `--max-seq 4096`)** | **`362.45–363.80 tok/s`** | **`225.45–227.43 tok/s`** | `moe_experts_t4.loom` 最適化版・パリティ 100% |
| `Strata v0.2.37`（参考） | `211.71 tok/s` | `146.82 tok/s` | 外部比較ベースライン |
| `RustingStrata v1.8.8`（参考） | `282.5 tok/s` | — | 外部比較ベースライン |

### 3. Meta Muse Glimmer 1.5 30B（`muse-glimmer`）（参考: `llama.cpp Vulkan`）

| モデル | 指標 | **Strata HRX-Loom E2E / GPU-only** | `llama.cpp Vulkan`（参考） | 参考比 |
| :--- | :--- | ---: | ---: | :--- |
| `UD-IQ3_XXS`（`12.21 GiB`, 52/52 VRAM） | `pp512`（`chunk=512`） | **`1,314.41 / 1,335.54 tok/s`** | `1,245.69 ± 29.85` | **E2E +5.5% / GPU +7.2%** |
| `UD-IQ3_XXS`（`12.21 GiB`, 52/52 VRAM） | `pp2048`（`chunk=1024`） | **`1,316.15 / 1,333.18 tok/s`** | `1,261.42 ± 0.62` | **E2E +4.3% / GPU +5.7%** |
| `UD-IQ3_XXS`（`12.21 GiB`, 52/52 VRAM） | `tg64` | **`36.58 / 36.31 tok/s`** *(`wmma=off`: `36.81 / 36.57`)* | `38.09 ± 1.70` | 96.0–96.6%・EN/JA 完全一致 |
| `UD-Q4_K_XL`（`14.60 GiB`, GTT 3L） | `pp512`（`chunk=256`） | **`732.95 / 739.03 tok/s`** | `614.92 ± 0.93` | **E2E +19.2% / GPU +20.2%** |
| `UD-Q4_K_XL`（`14.60 GiB`, GTT 3L） | `tg64` | **`17.42 / 17.23 tok/s`** | `8.88 ± 0.07` | **E2E 1.96×** |

### 4. 大型 VRAM 超過モデル（16 GB VRAM 上で `> 15 GiB`）

| モデル | サイズ / 構成 | 配置 | 実測スループット | 備考 |
| :--- | :--- | :--- | ---: | :--- |
| `Qwen4 Uncensored-ja-IQ3_XXS` | `24.07 GiB`（単一ファイル PLE） | `12.87 GiB` VRAM (`40/40`) | **JA `96.34` / EN `97.83 tok/s`** | 内蔵 PLE 自動回避・OOM ゼロ |
| `Qwen4 GSQ-RCO-IQ3_S` | `15.47 GiB`（境界超過 MoE） | GTT 4 層 + `MTP=3` | **`110.82 tok/s`** | `accept=64.6%` |
| `Qwen4 UD-IQ4_XS` | `19.11 GiB`（K-quant MoE） | GTT 13 層 / `staging` 14 層 | **GTT `67.37` / `staging` `25.77 tok/s`** | `blk.40 Q5_K` 安全 `T=1` フォールバック |
| `Gemma 3 4B Q4_K_M` | `2.32 GiB`（Dense） | VRAM (`34/34`) | **JA `142.12` / EN `124.96 tok/s`** | `llama.cpp` JA 比 96.3%・完全一致 |
| `Gemma 3 27B Q4_K_M` | `15.41 GiB`（Dense） | GTT 25 層 / `staging` 26 層 | **GTT `4.26–4.85` / `staging` `3.22 tok/s`** | OOM ゼロ・英日正常 |

> **注記**: 実効スループットは量子化構成・プロンプト長・受容率・`--max-seq` により変動します。

---

## 対応アーキテクチャ・量子化マトリクス

### アーキテクチャ
- **`qwen4exp`**: Qwen4-35B-A3B 系（40 層 / `blk.40` MTP 込み 41 層、`n_embd=2048`）、PLE/Engram、HyperConnections、GDN + QSA ハイブリッド Attention。
- **`muse-glimmer`**: Meta Muse Glimmer 1.5 30B（Gated-GQA、SWA×3+NoPE 周期 + Normal RoPE、`post_norm_eps=1e-8`、無重み Embedding RMSNorm `1e-5`、`logit_scale` + `softcap=20`、`inkling2` GPT-4o 風プリトークナイザ、`eot`/`eos` 停止）。
- **汎用 Dense Transformer**（[`dense_transformer.hpp`](dense_transformer.hpp)）: `gemma3`, `gemma2`, `gemma`, `llama`, `qwen2`, `qwen3`, `mistral`（SentencePiece / BPE 自動切替、Tied Embedding、SWA+Global 5:1 + Linear RoPE scaling、QK-Norm、Post-Attn/FFN Norm、GeGLU/SwiGLU、QKV Bias、Logit Softcap）。
- **`v0.3.0` で追加**: `mistral3`, `granite`, `phi3`, `olmo2`, `gemma4`, `gpt-oss`, `qwen3moe`, `qwen2vl`（および `--ngram auto` の 2 分割シャード `00001-of-NNNNN.gguf` → `00002-of-NNNNN.gguf` 自動検出）。`Qwen2.5-VL-7B-Instruct-Q4_K_M`（`qwen2vl` + `mmproj-F16`）および `Phi-4-mini-instruct-Q4_K_M`（`phi3`）は実 GGUF で動作確認済み。その他の追加アーキテクチャは小さな合成 GGUF（`vocab=256`, `head_dim=64`）で Python 参照実装と比較検証しており（[`tools/verify_synth_gguf.py`](tools/verify_synth_gguf.py)）、**実物のモデルの重みでは未検証**です。

### 量子化マトリクス
| 区分 | 対応形式 |
| :--- | :--- |
| 密行列 / 共通層 | `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_XXS`, `IQ3_S`, `IQ2_S`, `F16`, `BF16`, `F32` |
| ルーテッド MoE | `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`, `IQ4_XS`, `Q4_K`, `Q5_K` |
| PLE / Engram テーブル | `Q8_0` (`136 B/row`), `IQ4_NL` (`72 B/row`)（外部探索 / 単一 GGUF 内蔵 PLE 自動判別） |
| トークン埋め込み (`token_embd`) | 上記 12 型すべて（オーバーフロー安全な汎用 CPU 1 行デコーダ・Tied Embedding 対応） |

---

## 移植性 3 原則

1. **ターゲット固有定数・個人パスのハードコード禁止**: 形状・タイル・WG サイズは `.loom` の `config.def` へ外出しし、wave 幅は `target.subgroup.size` を参照します。
2. **汎用層と固有層の厳密分離**: 汎用ランタイム（[`speculative_gate.hpp`](speculative_gate.hpp), [`hrx_hal_runtime.c`](hrx_hal_runtime.c), [`dense_transformer.hpp`](dense_transformer.hpp)）と汎用 17 `.loom` は Wave32（`gfx1201`, `gfx11-generic`）・Wave64（`gfx942`）両対応。RDNA4 WMMA カーネル 3 本は `*_gfx12.loom` に分離配置し、非 `gfx12` 環境では汎用 DP4A バッチへ自動フォールバックします（`54/54 PASS, skipped 6 arch-specific`）。
3. **非破壊共存**: すべての最適化・デコード/プレフィル/オフロード方式は CLI フラグまたは `STRATA_HRX_*` 環境変数で切替可能です。

---

## Linux x64 ポータブル配布パッケージ Quickstart（14 MB）

フル ROCm インストール不要です（Linux `x86_64`、`glibc >= 2.39` / Ubuntu 24.04+、標準カーネル `amdgpu`/`KFD` ドライバのみ。HTTP サーバー利用時のみ標準 Python 3 が必要）。

```bash
tar xzf strata-hrx-loom-v0.3.1-linux-x64.tar.gz
cd strata-hrx-loom-v0.3.1-linux-x64
./strata --model /path/to/model.gguf --prompt "Hello" --max-tokens 128
```

`LD_LIBRARY_PATH` や `STRATA_HRX_LOOM_BIN_DIR` の環境変数設定は不要です。

---

## ビルド方法

### 必要環境
- Clang / LLVM-MinGW（Windows）または Clang / GCC（Linux）、C17 / C++20
- CMake 3.20 以上 / Ninja
- [ROCm/hrx-system](https://github.com/ROCm/hrx-system) の HRX-Loom ランタイム & コンパイラ（**Loom v0.3.0** 固定、他の版は未検証）。同梱していません。`HRX_SYSTEM_DIR` にソースツリー（ヘッダは `loom/binding/c/include` と `runtime/src`）、`HRX_LOOM_BIN_DIR` にビルド済みバイナリ（`loomc.dll` / `libloomc.so`、`iree.dll` / `libiree.so`、`loom-compile`）のフォルダを指定します

### Windows（PowerShell）

```powershell
$env:HRX_SYSTEM_DIR   = "<path-to>/hrx-system"
$env:HRX_LOOM_BIN_DIR = "<path-to>/hrx-loom-bin"

cmake -S . -B build -G Ninja
cmake --build build -j 8
cmake --install build --prefix <install-dir>
```

個別 `-DHRX_LOOMC_INCLUDE_DIR`, `-DHRX_IREE_INCLUDE_DIR`, `-DHRX_LOOMC_DLL`, `-DHRX_IREE_DLL` 指定にも対応。旧 `T=1` 専用 `strata_hrx_e2e` は既定 `OFF`（`-DSTRATA_HRX_BUILD_LEGACY_E2E=ON` で有効）。

### Linux

```bash
export HRX_SYSTEM_DIR=/path/to/hrx-system
export HRX_LOOM_BIN_DIR=/path/to/hrx-loom-bin

cmake -S . -B build -G Ninja
cmake --build build -j "$(nproc)"

export LD_LIBRARY_PATH="$HRX_LOOM_BIN_DIR:$LD_LIBRARY_PATH"
export PATH="$HRX_LOOM_BIN_DIR:$PATH"
```

---

## CLI の使い方

```powershell
$env:PATH = "<path-to>/hrx-loom-bin;$env:PATH"

./build/strata_hrx_mtp.exe `
  --model "<path-to>/model-00001-of-00002.gguf" `
  --ngram auto `
  --dp4a-ultra `
  --max-seq 4096 `
  --mtp 3 `
  --draft-vocab 65536 `
  --prefill-wmma auto `
  --offload auto `
  --prompt "日本の首都はどこですか？一言で答えてください。" `
  --max-tokens 128
```

### 主なオプション & 環境変数

| フラグ | 環境変数 | 説明 |
| :--- | :--- | :--- |
| `--model <path.gguf>` | `STRATA_HRX_MODEL` | メイン GGUF（シャード 1） |
| `--ngram <path\|auto>` | `STRATA_HRX_NGRAM` | PLE/Engram GGUF（`auto` で近傍探索または内蔵 PLE 利用） |
| `--device <uri>` | `STRATA_HRX_DEVICE` | HAL デバイス URI（未指定時は `amdf-info` 自動検出） |
| `--prompt <text>` / `--prompt-file <path>` | — | UTF-8 テキスト（Windows `GetCommandLineW` 対応）またはファイル入力 |
| `--max-seq <N>` | `STRATA_HRX_MAX_SEQ` | コンテキスト上限（`256..65536`、既定 `4096`） |
| `--mtp <0\|3>` | — | `0`=`T=1`、`3`=`SpeculativeGate` + `blk.40` MTP 投機デコード |
| `--draft-vocab <K>` | — | ドラフト LM Head 疎語彙サイズ（`0`=全語彙、例: `65536`） |
| `--mtp-hnorm <stream\|pooled>` | — | MTP 隠れ状態 RMSNorm（既定 `stream`） |
| `--suffix` / `--no-suffix` | — | ゼロ VRAM `SuffixDrafter` 切替（既定 ON） |
| `--temperature` / `--temp`, `--top-p`, `--top-k`, `--seed` | — | `temp > 0` でホスト nucleus sampling（`<= 0` で高速 GPU argmax/MTP） |
| `--prefill-chunk <N>` | `STRATA_HRX_PREFILL_CHUNK` | バッチプレフィルチャンク（`0`=自動、`1`=逐次、`2..2048`） |
| `--prefill-wmma <auto\|on\|off>` | `STRATA_HRX_PREFILL_WMMA` | RDNA4 WMMA プレフィル切替（非 `gfx12` は DP4A フォールバック） |
| `--bench-pp <N>` / `--bench-pp-iters <K>` | `STRATA_HRX_BENCH_PP_ITERS` | 純粋プレフィル計測（cold + ウォーム中央値、既定 `K=5`） |
| `--vram-budget-mb <N>` | `STRATA_HRX_VRAM_BUDGET_MB` | VRAM 常駐予算 MiB（`0`=自動判定） |
| `--offload <auto\|gtt\|staging\|none>` | `STRATA_HRX_OFFLOAD` | 超過層オフロード方式（既定 `auto`） |
| `--serve-stdio` | — | 常駐 JSON-lines ワーカーモード |
| `--json-out <file.json>` | — | 計測結果・`generated_ids`・`oracle_top5` 出力 |
| `--version` / `--help` | — | バージョン（`0.3.1`）・ヘルプ表示 |

その他の環境変数: `STRATA_HRX_KERNEL_DIR`, `STRATA_HRX_LOOM_BIN_DIR`, `STRATA_HRX_BARRIER_SCOPE=1|0`（既定 `1`）, `STRATA_HRX_BARRIER_MODE=2`, `STRATA_HRX_MMAP=1`, `STRATA_HRX_PROFILE=1`, `STRATA_HRX_PROFILE_T4=1`, `STRATA_HRX_PROFILE_PF=1|2`, `STRATA_HRX_KV_TYPE`（Dense / Qwen4 QSA で `q4rot` 対応）, `STRATA_HRX_KV_FP8_PAD_BYTES`（オプトイン、既定 `0`）, `STRATA_HRX_SLRU_SLOTS=auto|<N>|0`（既定 `auto`）, `STRATA_HRX_DV_TIER1`（`TwoTierVocabIndex` オプトイン、既定 `0`）, `STRATA_HRX_PF_WMMA_FP8_FAST=0|1`（オプトイン、既定 `0`）, `STRATA_HRX_FUSED_ROUTER_MWG`（Qwen4 は既定 ON、Dense MoE はオプトイン既定 OFF）, `STRATA_HRX_HC_UP_Q8_T4` / `STRATA_HRX_MOE_GU_Q8` / `STRATA_HRX_MOE_GU_Q8_T4` / `STRATA_HRX_SHEXP_KQ_FUSE` / `STRATA_HRX_SHEXP_IQ_FUSE`（既定 `1`）, `STRATA_HRX_FA2_HD128_TRANSPOSED=0|1` / `STRATA_HRX_FA2_HD128_TR_1P=0|1`（オプトイン、既定 `0`）。

---

## OpenAI 互換 API サーバー（`server.py`）

[`server.py`](server.py) は **Python 標準ライブラリのみ（外部 pip 不要）** で動作します。

```powershell
$env:STRATA_HRX_MODEL        = "<path-to>/model-00001-of-00002.gguf"
$env:STRATA_HRX_NGRAM        = "auto"
$env:STRATA_HRX_LOOM_BIN_DIR = "<path-to>/hrx-loom-bin"

python server.py --port 8088 --alias my-local-model --mtp 3 --draft-vocab 65536 --auto-unload 600
```

### エンドポイント
| メソッド | パス | 説明 |
| :--- | :--- | :--- |
| `GET` | `/health` | 死活・ロード状態（`unloaded` 時も `200`、クラッシュ時のみ `503`） |
| `POST` | `/api/unload` | 子プロセスを即停止して VRAM/RAM を解放（`{"status":"ok","unloaded":true}`） |
| `GET` | `/v1/models`, `/v1/models/<id>` | ロード済みモデル情報（不一致時 `404`） |
| `POST` | `/v1/completions` | テキスト補完（`stream: true/false`） |
| `POST` | `/v1/chat/completions` | チャット補完（`stream: true/false`、テンプレート自動切替、`tools`/`tool_calls`、`reasoning_effort`、`reasoning_content`） |
| `POST` | `/v1/messages` | Anthropic Messages API 互換アダプタ（非ストリーム & SSE） |

### 主な機能
- **テンプレート自動切替**: `ready.arch` から `qwen` / `gemma` / `llama3` / `muse` を自動判定（`--chat-template` で上書き可）。
- **`reasoning_content` 自動分離**: `<think>...</think>` および `muse-glimmer` `to=self` チャネルを非ストリーム・SSE 双方で分離（`--raw-think` で生出力）。
- **ツール呼び出し & `reasoning_effort`**: OpenAI `tools`/`tool_choice`/`role: "tool"` 注入と `message.tool_calls` 抽出、`reasoning_effort: "off"` 即答プレフィックスに対応。
- **Prefix Cache**: コミット同期 `cache_text` + 履歴 SHA-256 LRU（`--no-chat-prefix-cache` で無効化可）。Qwen4 4 ターン連続 HIT（`TTFT 4,298 → 226.6 ms`, **19.0×**）および Muse Glimmer Turn 2 HIT（`TTFT 3,239 → 109.4 ms`, **29.6×**）を実測確認済み。
- **運用・セキュリティ**: `--alias`、`--auto-unload <秒>`（次回リクエストで透過的再ロード）、`--api-key` Bearer 認証、`--max-body-bytes` (`413`)、入力検証 (`400`)、異常終了検知＋自動再起動、`timings` 出力。

---

## 検証ゲート・オフラインテスト

```bash
# GPU・モデル・loom-compile 不要のオフライン単体テスト
python -m py_compile server.py verify_gate.py
python server.py --self-test
python verify_gate.py --self-test

# 全 92 .loom のマルチターゲットコンパイルゲート（CPU のみ）
export STRATA_HRX_LOOM_BIN_DIR=/path/to/hrx-loom-bin
python verify_gate.py --compile-only

# マニフェスト駆動フル検証
python verify_gate.py --manifest models.json --max-seq 4096 --mtp 3 --draft-vocab 65536 --out-md results/gate.md
```

`tests/test_offline_core.cpp` も [CI](.github/workflows/ci.yml) で Linux / Windows 両方で自動実行されます。

最新の `v0.3.0` 検証結果（RX 9070 XT `gfx1201`）:
- オフライン単体テスト（`tests/test_offline_core.cpp`）: **53/53 PASS**（`qwen2vl` 判定・分割シャード `00002-of-NNNNN` 自動検出を含む）
- GPU 合成回帰テスト（`tools/verify_synth_gguf.py`）: **40/40 PASS**
- 実 GGUF VLM スモーク（`Qwen2.5-VL-7B-Instruct-Q4_K_M` + `mmproj-F16`）: CLI（エンコード後 VRAM 残留 `0 B`）および OpenAI 互換 HTTP サーバー（`tools/strata_vlm_server.py` `/v1/chat/completions` HTTP `200`）通過。

---

## 既知の制限事項
- **非線形 RoPE スケーリング**: Llama 3.1 以降の `rope_freqs.weight` は周波数除数として適用されるようになりました（LongRoPE の `mscale` 補正は掛けません）。`rope_freqs.weight` を持たない `rope.scaling.type == "llama3"` は警告を表示して補正なし RoPE で動作します（Gemma 3 の `linear` は完全対応）。
- **Qwen4 の安全 `T=1` フォールバック**: `blk.40.nextn.eh_proj.weight` が非 `Q4_K` または `blk.0..39.hc_*_down_inject.weight` が非 `Q8_0` のモデルは自動で `T=1` デコードにフォールバックします。
- **Prefix Cache 分岐巻き戻し**: Dense モデルは共通の先頭部分を再利用します。SWA 層のリングが一周した後は、再開位置の直前の窓が残っている場合だけ再利用し、残っていなければ全文を処理し直します。
- **検証環境**: 実機検証済みは主に RX 9070 XT（`gfx1201`, 16 GB）です。Strix Halo（`gfx1151`）等は未検証です（コミュニティによるテスト報告歓迎）。
- **`Qwen4-35B-A3B` の `pp2048`**: 現状 `llama.cpp` Vulkan より約 27.7% 遅い結果（`--mtp 0` 時 `2,130.10` vs `2,946.92 tok/s`）であり、`v0.3.1` 以降の改善対象です。
- **Linux 配布バイナリ要件**: `glibc >= 2.39`（Ubuntu 24.04+）を要求します。
- **実物の Gemma 4**: `gemma-4-E2B-it-Q4_K_M`（`head_dim=512`、層ごとの配列 `feed_forward_length`、`shared_kv_layers=20`、PLE、`rope_freqs.weight`）は RX 9070 XT 上で `f32`/`f16`/`q8_0`/`q4_0` KV すべて動作確認済みです（`f16` KV で `267.83 E2E / 270.54 GPU tok/s`）。大型の Gemma 4（26B/31B 等）は未検証です。
- **`v0.3.0` で追加したアーキテクチャのチャットテンプレート**: モデルから自動で選びますが、実物の重みでは確認していません。
- **未知のコマンドラインフラグ**は標準エラーに `[WARN]` を出力して無視されます。効果がないときは綴りを確認してください。
- **内蔵 GPU 搭載の Ryzen**: 自動選択が別のデバイスを選ぶことがあります。`--device`（または `STRATA_HRX_DEVICE`）で指定してください。
- **サンプリング経路**: `temperature > 0` はホスト側サンプリング（`T=1` 経路。Dense モデルで `1 <= top_k <= 128` なら候補選びは GPU）、`<= 0` で高速 GPU argmax / MTP=3 経路です。

---

## コントリビュート・お問い合わせ・ライセンス

- [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md) · [RELEASE_NOTES_v0.1.0.md](RELEASE_NOTES_v0.1.0.md)
- **お問い合わせ**: バグ報告・機能要望・ご質問は、本リポジトリの Issues / Discussions よりどうぞ。個別のご相談がある場合は GitHub プロフィール（[github.com/kiriforge](https://github.com/kiriforge)）経由でご連絡ください。
- [MIT License](LICENSE) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
