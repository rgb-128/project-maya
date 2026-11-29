# Project Maya Pascal (`sm_60` / `sm_61`) Notes, Methodology, and Benchmarks

Pascal (`sm_60` / `sm_61`) fork branched from upstream [`mw00/project-maya`](https://github.com/mw00/project-maya) tag `v1.1.64` and building directly on KaneQuah's foundational Pascal PR `#952` (full MIT credits in [NOTICE.md](../../NOTICE.md)). Runs large `>VRAM` MoE models on 1 to 4 NVIDIA Pascal GPUs on Linux x86_64, single-CPU or multi-socket, with exact top-K routing on all runs.

For broad standard-GGUF model coverage (Gemma-4, LFM2.5, Qwen3.8/3.6, Nemotron, Flint, Inkling-2) with zero offline packing, see [rgb-128/llama.cpp-p100](https://github.com/rgb-128/llama.cpp-p100). For kernel parity tests, 20-problem deterministic math+coding evals, and 58K-218K Needle-in-a-Haystack results, see [docs/VERIFICATION.md](../VERIFICATION.md).

## Install

Requires NVIDIA driver 580.x and CUDA Toolkit 12.x.

```bash
git clone -b p100-pascal-952-port https://github.com/rgb-128/project-maya.git
cd project-maya
./install-pascal.sh --install-deps
./scripts/run-maya-pascal.sh -- --setup
```

`install-pascal.sh` detects `sm_60` or `sm_61`, CUDA 12.x, and CPU core count. `run-maya-pascal.sh` wraps `./maya.sh` with Pascal flags and adjusts NUMA settings for 1-socket or multi-socket systems automatically.

## Hardware support

| GPUs | Recommended mode | CPU / RAM |
| :--- | :--- | :--- |
| 1x Pascal | Single GPU, experts overflow to RAM | Local RAM, AVX1/AVX2/AVX-512 pool |
| 2x Pascal | `--tp 2` or `--layer-split auto` | Local RAM on 1 socket; interleave or mirror on 2+ sockets |
| 3x Pascal | `--layer-split auto` | Same |
| 4x Pascal | `--tp 4` or `--layer-split auto` | Mirror on 2+ sockets with >= 280 GiB RAM, else interleave |

P2P BAR transfers are tested at startup. Boards without P2P fall back to mapped host RAM automatically.

## Benchmark Methodology & Full Disclosure

Unlike a generic single-file GGUF runner (`llama.cpp`), Project Maya achieves its `>VRAM` MoE speed by combining three architectural techniques that should be explicitly noted when comparing numbers across engines:

1. **Offline K-major SoA expert repacking (`--pack` / `--glm-pack`):** Standard GGUF experts are repacked once offline (lossless bit-transpose, no requantization) into GP100 coalesced SoA layouts (`Q5_1`/`Q8_0`/`IQ2_XS`/etc.) alongside an optional warm-cache seed profile (`--expert-profile`).
2. **Exact top-K routing + lossless MTP speculative verification:** All benchmarks below enforce exact top-K routing (`MAYA_GLM_RESIDENT_TOPK=0`, `MAYA_GLM_MISS_SKIP_W=0`, `MAYA_GLM_DISK_SKIP_W=0`). Speculative decoding uses MTP (`--spec 8 --spec-min-p 0.55` on Qwen with `MAYA_MTP_DVOCAB_MAX=16384`; `--spec 4` on GLM) where every drafted token is verified losslessly by the full target model.
3. **256K streamed KV cache (`--kv int8 --kv-resident 32768`):** Keeps the active 32K KV window in VRAM while streaming evicted pages to host RAM transparently with exact attention scoring.

Exact `Qwen3.8-Flash-Next` UD-Q4_K_XL 4x TP=4 flags used for verification:
- CLI args: `--tp 4 --prefill 4096 --expert-cache auto --max-context 262144 --kv int8 --kv-resident 32768 --ple-io mmap --expert-profile <profile> --mtp <mtp_dir> --mtp-window 4096 --vision --pcie-mode dma --pcie-frac 0.0 --adapt-every 3 --adapt-swaps 96 --spec 8 --spec-min-p 0.55 --short-read 128`
- Key env: `MAYA_P100_MMVQ=1 MAYA_P100_HFMA2=1 MAYA_MTP_DVOCAB_MAX=16384 MAYA_VERIFY_DEVICE_PLAN=1 MAYA_ARENA_NUMA=mirror MAYA_TP_NUMA=1 MAYA_TP_P2P=1 MAYA_POOL_FAST=1 MAYA_PLE_MLOCK=1 MAYA_GLM_RESIDENT_TOPK=0 MAYA_GLM_MISS_SKIP_W=0 MAYA_GLM_DISK_SKIP_W=0`

## Benchmarks

Measured on 4x Tesla P100-PCIE-16GB (`250W`, `715 MHz` HBM2, `1328 MHz` core) over PCIe Gen3 x16 with dual-socket AVX1/DDR3 CPU offloading. All runs use exact top-K routing. All speeds are tokens per second (`tps`).

| Model | Size | Mode | Prompt / Max Ctx | Prefill (tps) | Decode (tps) | MTP Acc / Notes |
| :--- | ---: | :--- | :--- | ---: | ---: | :--- |
| Qwen3.8-Flash-Next UD-Q4_K_XL | 105.2 GiB | 4x P100 TP=4, Vision, MTP | 4-prompt std suite (`temp=0`) | 123.2-334.4 | **110.55 agg** (`93.7-130.9`) | `55.6%` acc (`719/1293`), `94.9%` cache hit |
| Qwen3.8-Flash-Next UD-Q4_K_XL | 105.2 GiB | 4x P100 TP=4, Vision, MTP | 218K (169K new) / 256K | **1173.2** | **82.0** | `58.8%` acc, `95.1%` cache hit, needle PASS |
| Qwen3.8-Flash-Next UD-Q4_K_XL | 105.2 GiB | 4x P100 TP=4, Vision, MTP | 58K / 256K | **1184.6-1357.3** | **78.4-82.5** | `62.5%` acc, 3/3 depths PASS |
| Qwen3.8-Flash-Next UD-Q4_K_XL | 105.2 GiB | 4x P100 TP=4, Vision, MTP | 20-problem eval (`temp=0`) | 83.6-141.0 | **99.4-133.5** | `53.6%-70.1%` acc, `97.0%` cache hit, `20/20` PASS |
| Qwen3.8-Flash-Next UD-Q4_K_XL | 105.2 GiB | 4x P100 layer-split, MTP | 32K / 64K | 1140.7 | **105.1** | Warm cache |
| Qwen3.8-Flash-Next UD-IQ2_XS | 52 GiB | 4x P100, Vision, MTP | 15.6K / 64K | 609.8 | **101.3** | Warm cache |
| GLM-5.3-Flash Q4_K | 169 GB | 4x P100, exact top-8 | 6K / 16K | **155.0** | **12.3-14.2** plain / **17.3-20.9** MTP | `86.2%` depth-1 acc (`6227/7221`), `71-74%` VRAM hit |

Baselines before these Pascal optimizations on the same 4x P100 setup: `Qwen3.8-Flash-Next` UD-Q4_K_XL ran at 345-632 tps prefill and 34.7 tps warm decode; `Qwen3.8-Flash-Next` UD-IQ2_XS ran at 187 tps prefill and 29.7 tps decode; `GLM-5.3-Flash` Q4_K ran at 1.7 tps prefill and 2.0 tps decode in stock `llama.cpp` or 5.6 tps decode in stock Maya.

## Measured hardware ceilings

Measured on the same 4x P100 PCIe Gen3 x16 setup with `iommu=pt`, `ACS=0`, `MRRS=4096B`, and `ECC=ON`:

| Link | Measured |
| :--- | ---: |
| HBM2 read per P100, ECC ON | 568-570 GB/s |
| Dual-socket DDR3-1600 | 70.4 GB/s |
| Cross-socket QPI | 22.4 GB/s |
| PCIe Gen3 x16 DMA per card | 12.9 GB/s D2H, 11.9 GB/s H2D |
| 4-GPU concurrent H2D | 46.4 GB/s |
| Intra-socket BAR P2P | 10.3 GB/s DMA, 10.2 GB/s SM read |
| Mapped host RAM, 20 KB | 4.1 us write, 6.0 us read |

## Key changes in this branch

- **GP100 FP16x2 and SoA kernels:** `Q4_K`, `Q5_1`, `Q8_0`, `Q6_K`, `IQ4_NL`, `IQ2_XS`, and `BF16` router kernels written for `HFMA2`, offline bit-transposed `Q5_1`/`Q8_0` SoA layouts, `LDS.U.128` SMEM loads, and `STACK:0`.
- **Collectives:** Single-TX mapped-RAM DDIO AllReduce for small decode buffers and BAR-P2P + NUMA exchange for prefill.
- **Attention and GDN:** Chunkwise WY FP32 GDN prefill (`1.8x` faster), 64x64 tiled QSA scoring (`5.9x` faster at 57K), zero-spill Top-K up to 256K context, and `float4` prefill `moe_combine` (`3.9x` faster).
- **Host CPU:** 4-row tiled AVX1+F16C+SSSE3 kernels (`90-94 GB/s` effective), lock-free worker pool, and optional mirrored NUMA arenas (`MAYA_ARENA_NUMA=mirror`) on multi-socket machines.

## Usage examples

Run interactive setup or a saved config:

```bash
./scripts/run-maya-pascal.sh -- --setup
./scripts/run-maya-pascal.sh -- --config /path/to/maya-config.json --port 8080
./scripts/run-maya-pascal.sh --gpus 2 -- --config /path/to/maya-config.json
```

For `Qwen3.8-Flash-Next` on 2 or 4 GPUs, add `--tp 2` or `--tp 4` and `--kv-resident 32768` inside the config's `args` array alongside `--native`, `--ple-gguf`, and `--expert-profile ./data/expert-profile-qwen.bin`. On 1 GPU omit `--tp`; on 3 GPUs use `--layer-split auto`.
