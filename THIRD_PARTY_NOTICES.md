# Third-Party Notices

This project interacts with or references the following third-party software and specifications. Each retains its own license and copyright.

1. **ROCm / hrx-system (`loomc.dll`, `iree.dll`, runtime headers)**
   - Used as the compiler and HAL runtime foundation (external dependency, not redistributed here).
   - License: Apache-2.0 / MIT (refer to the upstream `ROCm/hrx-system` repository).

2. **GGUF / ggml quantization formats and lookup tables (`ggml_quant_tables_all.h`)**
   - Standard block layouts and i-quant lookup tables (`Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`) compatible with `ggml` / `llama.cpp`.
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

3. **Benchmark reference engines**
   - `Niko1221/Strata` (MIT) and `RustingStudio/RustingStrata` are referenced only as external comparison baselines and are not bundled here.
