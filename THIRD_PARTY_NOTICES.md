# Third-Party Notices

This project interacts with or references the following third-party software and specifications. Each retains its own license and copyright.

1. **ROCm / hrx-system (`loomc.dll`, `iree.dll`, runtime headers)**
   - Used as the compiler and HAL runtime foundation (external dependency, not redistributed here).
   - License: Apache-2.0 / MIT (refer to the upstream `ROCm/hrx-system` repository).

2. **GGUF / ggml quantization formats and lookup tables (`ggml_quant_tables_all.h`)**
   - Standard block layouts and i-quant lookup tables (`Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`) compatible with `ggml` / `llama.cpp`.
   - License: MIT (upstream `ggml-org/llama.cpp`).

3. **Benchmark reference engines**
   - `Niko1221/Strata` (MIT) and `RustingStudio/RustingStrata` are referenced only as external comparison baselines and are not bundled here.
