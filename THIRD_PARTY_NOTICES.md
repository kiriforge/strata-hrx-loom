# Third-Party Notices

This project interacts with or references the following third-party software and specifications. Each retains its own license and copyright.

1. **ROCm / hrx-system & `hrx-loom` 0.3.0 (`libloomc.so` / `loomc.dll`, `libiree.so` / `iree.dll`, `amdf-info`, runtime headers)**
   - Used as the compiler and HAL runtime foundation (not redistributed in the source repository; the prebuilt Linux x64 release archive bundles unmodified `libloomc.so`, `libiree.so`, and `amdf-info` from PyPI `hrx-loom==0.3.0` for standalone execution).
   - Upstream: `https://github.com/ROCm/hrx-system` (`hrx-loom` 0.3.0).
   - License: **`Apache-2.0 WITH LLVM-exception`** (from `hrx-loom` 0.3.0 `METADATA`; upstream repository `LICENSE` is Apache License 2.0 with LLVM Exception).
   - Linux runtime requirements noted by upstream `hrx-loom`: `x86-64`, `glibc >= 2.39`, `libstdc++` providing `GLIBCXX_3.4.31` (e.g., Ubuntu 24.04+).

2. **GGUF / ggml quantization formats and lookup tables (`ggml_quant_tables_all.h`)**
   - Standard block layouts and i-quant lookup tables (`Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q3_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`, `MXFP4`) compatible with `ggml` / `llama.cpp`.
   - Upstream: `ggml-org/llama.cpp` (MIT License).
   - Upstream copyright & license notice:

   ```text
   MIT License

   Copyright (c) 2023-2024 The ggml authors

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in all
   copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
   SOFTWARE.
   ```

3. **Ported kernel component (`kernels/qwen4_mtp_shortlist_gfx12.loom`)**
   - `kernels/qwen4_mtp_shortlist_gfx12.loom` is ported to HRX-Loom IR from `src/kernels/mtp_shortlist.hip` in **`hibobmaster/9070XT-Qwen4-35B-A3B-EXL3`** (modified for Loom IR and `gfx12` Wave32 target; no upstream `NOTICE` file).
   - Upstream: `https://github.com/hibobmaster/9070XT-Qwen4-35B-A3B-EXL3`
   - License: **`Apache-2.0`** (`Copyright 2026 hibobmaster`).

   ```text
   Copyright 2026 hibobmaster

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
   ```

4. **Technique references / acknowledgements (reimplemented in Loom IR / C++; no upstream source code bundled)**
   - **`Chromadera/nib`** (`https://github.com/Chromadera/nib`) — **`Apache-2.0`** (`Copyright 2026 Nib Contributors`). Referenced for per-expert `exp_amax[e]` FP8 MoE scaling and minimum finite `amax` threshold in `kernels/prefill_moe_fp8_iq_gfx12.loom`.
   - **`yassinsolim/caldera`** (`https://github.com/yassinsolim/caldera`) — **`MIT`** (`Copyright (c) 2026 Jesús Gulfo`). Referenced for direct `E2M1 -> FP8 E4M3` single `v_perm_b32` decode idea in `kernels/prefill_moe_mxfp4_fp8_gfx12.loom`.
   - **`jarojarojaro-jaro/enigma-labz`** (`https://github.com/jarojarojaro-jaro/enigma-labz`) — **`MIT`** (`Copyright (c) 2026 jarojarojaro-jaro`). Referenced for draft-tree likeliest-first reordering (`dflash_drafter.hpp`) and adjacent-position weight-sharing pair concept (`kernels/moe_experts_t4.loom`).

5. **Benchmark reference engines**
   - `Niko1221/Strata` (MIT) and `RustingStudio/RustingStrata` are referenced only as external comparison baselines and are not bundled here.
