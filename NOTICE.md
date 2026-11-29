This repository (`rgb-128/project-maya`, branch `p100-pascal-952-port`) is a Pascal (`sm_60` / `sm_61`) fork of Project Maya, branched from upstream `mw00/project-maya` tag `v1.1.64` (MIT).

All code in this repository is open-source MIT and builds upon:

- **mw00/project-maya** (MIT, Copyright (c) 2026 Peasant Smith (`@mw00`), `@needmorevram`, and the Project Maya contributors): core inference engines (`maya`, `maya-ds4`, `maya-mm3`), multi-tier VRAM/RAM/SSD MoE caching, MTP speculative decoding, server/UI, and Maya quantizations.
- **Strata** (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors): foundational CUDA/C++ runtime and kernel abstractions carried by Project Maya.
- **KaneQuah (`mw00/project-maya` PR `#952`)** (MIT): foundational NVIDIA Tesla P100 (`sm_60`) decode and prefill kernels (`mv_q4k_pascal`, `src/prefill/moe_pascal.cu`, `ALGO6` cuBLAS selection, `tests/pascal_moe_gemm_test.cu`, and the original `docs/PASCAL.md`), plus `#261` (`MAYA_GLM_MV_P100` and `sm_60` `__dp4a` emulation) and `#214` (`sm_61` `-Xptxas -dlcm=ca`).
- **ggml-org/llama.cpp** (MIT): GGUF format specifications, quantization block definitions, and reference dequantization math used in parity tests.
- **rgb-128** (MIT): Pascal `sm_60`/`sm_61` extensions on top of `v1.1.64` + PR `#952`, including K-major SoA expert repacking (`IQ2_S`/`IQ2_XXS`/`Q2_0`/`IQ4_NL`/`Q5_0`/`Q5_1`/`Q8_0`), 32-bit bank-split shared-memory IQ2 codebooks, native GP100 `HFMA2` (`PRMT + HSUB2 + HFMA2`) MoE/dense kernels, TP=2/4 DDIO + BAR1-P2P collectives (`tp_allreduce.cu`), chunkwise WY GDN prefill, tiled QSA scoring, AVX1+F16C+SSSE3 host expert kernels, portable `install-pascal.sh`, and `scripts/run-maya-pascal.sh`.

The MIT permission notice in `LICENSE` applies to all of the above code.
