# Project Maya Pascal (`sm_60` / `sm_61`) Verification Report

This report documents CUDA kernel parity tests, end-to-end deterministic task evaluations, long-context zero-NaN Needle-in-a-Haystack runs, and standardized 4-prompt MTP throughput measurements for `rgb-128/project-maya` (`p100-pascal-952-port`, branched from `mw00/project-maya` `v1.1.64` + KaneQuah PR `#952`).

All tests below ran on Tesla P100-PCIE-16GB (`sm_60`, `250W`, `715 MHz` HBM2, `1328 MHz` core) with **exact top-K routing** (`MAYA_GLM_RESIDENT_TOPK=0`, `MAYA_GLM_MISS_SKIP_W=0`, `MAYA_GLM_DISK_SKIP_W=0`). See [docs/pascal-silicon-whitepaper/README.md](pascal-silicon-whitepaper/README.md#benchmark-methodology--full-disclosure) for exact CLI/environment flags and offline SoA packing / MTP disclosure, and [NOTICE.md](../NOTICE.md) for full MIT upstream attributions.

## 1. CUDA Kernel Parity CTest Suite (`CUDA0`, Tesla P100)

Built and executed via `CUDA_VISIBLE_DEVICES=0 ctest --test-dir build -R "parity" --output-on-failure`:

- **27 / 28 non-fixture-dependent CUDA kernel parity suites PASSED (`20.69s` total):**
  - **GEMV / Dequant / Activation kernels:** `dequant_s2_parity`, `s2_gemv_parity`, `s2_gemv_q8_parity`, `s_gemv_parity`, `s_gemv_q8k_parity`, `bf16_gemv_parity`, `iq1_s_parity`, `quantize_act_parity`, `elementwise_parity`, `cvec_parity`
  - **Attention, GDN, RoPE & KV streaming:** `qsa_parity` (64x64 tiled QSA attention scoring), `gdn_parity` (Gated Delta Net), `rope_parity`, `kv_q8_parity`, `kv_stream_parity`, `kv_hybrid_parity`, `kv_q4_parity`
  - **MoE routing, GLM & sampling:** `shared_expert_parity`, `router_sigmoid_parity`, `router_top10_parity`, `glm_hc_parity`, `glm_kda_parity`, `glm_ffn_parity`, `glm_dsa_parity`, `glm_kv_stream_parity`, `glm_layer_parity`, `sampler_parity`
- **Known partial / fixture-dependent exceptions (disclosed transparently):**
  - `gr_parity`: All single-token, BF16, FP32, real-dim `2560/4/320`, native pinned GR, and scalar-gamma checks pass within `3.59e-8` to `2.82e-7` relative error; 2 subtests (`fused GR multi max-T=8 LDS launch and changing graph replay`) fail on `sm_60`.
  - `ple_parity`: Requires external offline fixture files (`bench/micro/ple_in.bin` / `ple_out.bin`) not distributed in the repository.

## 2. 20-Problem Deterministic Math + Executable Python Coding Eval

Measured against live `Qwen3.8-Flash-Next` UD-Q4_K_XL (`105.2 GiB`, 4x P100 TP=4, Vision ON, 256K ctx, `--kv int8 --kv-resident 32768`, `--spec 8 --spec-min-p 0.55`, `MAYA_MTP_DVOCAB_MAX=16384`) at `temperature=0.0`, `seed=42`, `reasoning_effort=none`, using the same 20-problem deterministic harness published in [`rgb-128/llama.cpp-p100/scripts/eval-pascal.py`](https://github.com/rgb-128/llama.cpp-p100/blob/p100-universal-2026/scripts/eval-pascal.py) (10 multi-step math problems + 10 Python programming tasks verified by executing real `assert` test suites):

| Model & Setup | Math | Coding (Unit Tests Executed) | Total | Idle Decode Range | MTP Draft Acceptance | VRAM Expert Cache Hit |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.8-Flash-Next** UD-Q4_K_XL (4x P100 TP=4, Vision, 256K) | `10/10` | `10/10` | **`20/20`** | **`99.4-133.5 tps`** | `53.6%-70.1%` | `97.0%` |

## 3. Long-Context Zero-NaN Needle-in-a-Haystack (`58K-218K`)

Measured on the same live 4x P100 TP=4 `Qwen3.8-Flash-Next` UD-Q4_K_XL server (`256K` context, `--kv int8 --kv-resident 32768`, Vision ON, `temperature=0.0`, `reasoning_effort=none`) using non-repeating chronological telemetry haystacks and checking exact verbatim passkey recall and zero `NaN`/`Inf` output:

| Context Tested | Depth | Pass | Prefill Speed | Decode Speed | MTP Acceptance | VRAM Cache Hit | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `58,316` tokens (`58,316` new) | `0.15` | **PASS** | **`1357.3 tps`** | `31.3 tps` (cold) | `9/22` (`40.9%`) | `80.6%` | First cold haystack pass |
| `58,315` tokens (`58,315` new) | `0.50` | **PASS** | **`1298.9 tps`** | **`78.4 tps`** | `10/16` (`62.5%`) | `91.8%` | Exact passkey recall, zero NaN |
| `58,317` tokens (`16,384` reused + `41,933` new) | `0.85` | **PASS** | **`1184.6 tps`** | **`82.5 tps`** | `10/16` (`62.5%`) | `94.3%` | Exact passkey recall, zero NaN |
| **`218,336` tokens** (`49,152` reused + `169,184` new) | `0.50` | **PASS** | **`1173.2 tps`** | **`82.0 tps`** | `10/17` (`58.8%`) | `95.1%` | Streamed KV >32K window, zero NaN |

## 4. Standardized 4-Prompt Idle-CPU MTP Throughput

Measured on the same live 4x P100 TP=4 `Qwen3.8-Flash-Next` UD-Q4_K_XL server (idle CPU, Vision ON, 256K ctx, `max_tokens=256`, `temperature=0.0`, `reasoning_effort=none`) using the exact 4 prompts from `llama.cpp-p100`'s `scripts/bench-pascal.sh --mode mtp` (`code`, `math`, `prose`, `edit`):

| Prompt | Generated Tokens | Decode Time | Decode Speed | MTP Draft Acceptance | VRAM Expert Cache Hit |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `code` (LRU cache + tests) | `256` | `2,153 ms` | **`118.9 tps`** | `184 / 315` (`58.4%`) | `96.1%` |
| `math` (odd-integer sum proofs) | `256` | `2,422 ms` | **`105.7 tps`** | `183 / 360` (`50.8%`) | `94.4%` |
| `prose` (virtual memory / TLBs) | `256` | `2,733 ms` | **`93.7 tps`** | `154 / 328` (`47.0%`) | `95.0%` |
| `edit` (RingBuffer refactor) | `256` | `1,955 ms` | **`130.9 tps`** | `198 / 290` (`68.3%`) | `93.9%` |
| **Aggregate (4 prompts)** | **`1,024`** | **`9,263 ms`** | **`110.55 tps`** | **`719 / 1,293` (`55.6%`)** | **`94.9%`** |

## 5. `GLM-5.3-Flash` Q4_K (`169 GB`, Exact Top-8) Verification Summary

Measured on 4x Tesla P100 (`--max-context 16384`, `--kv-streaming on`, `--spec 4`, `MAYA_GLM_RESIDENT_TOPK=0`, `MAYA_GLM_MISS_SKIP_W=0`, `MAYA_GLM_DISK_SKIP_W=0`, `0.00` disk reads/token):

- **Prefill:** `155.0 tps` (6K prompt), `117.0 tps` (2.9K prompt)
- **Decode:** `12.3-14.2 tps` plain / `17.3-20.9 tps` with `--spec 4` MTP (`71%-74%` VRAM expert cache hit rate)
- **MTP depth-1 acceptance:** `6,227 / 7,221` (**`86.2%`**; `82.0%` at `1-4K`, `86.7%` at `4-16K`, longest accepted run `200` tokens)
