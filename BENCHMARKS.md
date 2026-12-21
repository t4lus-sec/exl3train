# Hardware Roofline & Head-to-Head Speed / VRAM Benchmarks

> **Benchmark Protocol:** Every timed GPU run is serialized with `flock /tmp/gpu_bench.lock`, measured with CUDA events + wall-clock timers, and evaluated in interleaved ABBA order across methods to eliminate thermal/clock drift.

---

## 1. Standard MoE Benchmark Workloads

*Exact workload definitions locked in `/content/exl3_train/baselines/workloads.py` (`#12`):*

| Workload Key | Model / Style | $E$ | Top-$k$ | Original $(H, I)$ | EXL3 $(H_{\text{exl3}}, I_{\text{exl3}})$ | Weight Params / Layer ($3EHI$) | Mean $M_e$ at $T \in \{512, 2048, 4096\}$ | Routing Modes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen3_30b_a3b` | Qwen3-30B-A3B | 128 | 8 | (2048, 768) | (2048, 768) — exact | 603.98M | 32 / 128 / 256 | Uniform & Zipf ($s=1.05$) |
| `gemma4_26b_a4b` | Gemma-4-26B-A4B | 128 | 8 | (2816, 704) | (2816, 768) — +9.1% pad on $I$ | 761.27M (830.47M EXL3) | 32 / 128 / 256 | Uniform & Zipf ($s=1.05$) |
| `qwen35_35b_a3b` | Qwen3.5-35B-A3B | 128 | 8 | (2048, 1024) | (2048, 1024) — exact | 805.31M | 32 / 128 / 256 | Uniform & Zipf ($s=1.05$) |
| `deepseek_v3_like` | DeepSeek-V3-style | 128 | 8 | (4096, 1536) | (4096, 1536) — exact | 2,415.92M | 32 / 128 / 256 | Uniform & Zipf ($s=1.05$) |
| `gpt_oss_120b` | GPT-OSS-120B | 128 | 4 | (2880, 2880) | (2944, 2944) — +4.5% area pad | 3,185.05M (3,328.18M EXL3) | 16 / 64 / 128 | Uniform & Zipf ($s=1.05$) |
| `gpt_oss_120b_3072` | GPT-OSS-120B (128-mult) | 128 | 4 | (3072, 3072) | (3072, 3072) — exact | 3,623.88M | 16 / 64 / 128 | Uniform & Zipf ($s=1.05$) |
| `mixtral_8x7b` | Mixtral-8x7B | 8 | 2 | (4096, 14336) | (4096, 14336) — exact | 1,409.29M | 128 / 512 / 1024 | Uniform & Zipf ($s=1.05$) |
| `olmoe_1b_7b` | OLMoE-1B-7B-0924 (eval) | 64 | 8 | (2048, 1024) | (2048, 1024) — exact | 402.65M | 64 / 256 / 512 | Uniform & Zipf ($s=1.05$) |

---

## 2. Analytical `sm_120` Hardware Roofline Floors

Measured hardware ceilings on NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 188 SMs, verified in `baseline_results.json`, `#38`):
- HBM Bandwidth: **1,460 GB/s**
- Tensor Core Peaks: **BF16/FP16: 378 TFLOPS** · **INT8: 656 TOPS** · **FP8: 710 TFLOPS** · **FP4 (`sm_120` native): 1,292 TFLOPS**
- Measured Native Triton Baseline Peaks (`triton_quant_ops.py`, `#38`): MXFP4 `tl.dot_scaled` **980 TF**, NVFP4 `tl.dot_scaled` **970 TF**, FP8 `tl.dot` **632 TF**, INT8 `tl.dot` **626 TOPS**.

### Per-Layer Analytical Roofline Time Floors (`fwd + dgrad + wgrad`, ms at `T = 2048`)
*Exact analytical floors from `/content/exl3_train/baselines/baseline_results.json` (`#38`):*

| Workload (`T=2048`) | BF16 | FP8 / INT8 | MXFP4+FP8 / NVFP4+FP8 | **Direct EXL3 1.0–2.0b (I8)** | **Direct EXL3 3.0b (I8)** | **Direct EXL3 3.5b (I8)** | **Direct EXL3 4.0b (I8)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen3_30b_a3b` ($M_e=128$) | 2.84 ms | 2.01 / 2.01 ms | 1.82 / 1.83 ms | **1.37–1.39 ms** | **1.50 ms** | **1.55 ms** | **1.60 ms** |
| `olmoe_1b_7b` ($M_e=256$) | 2.06 ms | 1.51 / 1.51 ms | 1.38 / 1.38 ms | **1.26 ms** | **1.26 ms** | **1.26 ms** | **1.26 ms** |
| `gemma4_26b_a4b` ($M_e=128$) | 3.56 ms | 2.52 / 2.52 ms | 2.28 / 2.29 ms | **1.87 ms** | **2.01 ms** | **2.08 ms** | **2.15 ms** |
| `deepseek_v3_like` ($M_e=128$) | 10.65 ms | 7.34 / 7.34 ms | 6.56 / 6.61 ms | **5.34 ms** | **5.34 ms** | **5.48 ms** | **5.68 ms** |
| `gpt_oss_120b` ($M_e=64$) | 13.49 ms | 9.13 / 9.13 ms | 8.11 / 8.18 ms | **5.94–6.11 ms** | **6.68 ms** | **6.97 ms** | **7.25 ms** |
| `mixtral_8x7b` ($M_e=512$, compute-bound) | 11.45 ms | 6.14 / 6.60 ms | **5.22 / 5.22 ms** | 6.60 ms | 6.60 ms | 6.60 ms | 6.60 ms |

*(Honest roofline note: Direct EXL3 strictly beats MXFP4/NVFP4+FP8 on the analytical roofline across all fine-grained $E=64\text{–}128$ MoE models — by up to 27% on `gpt_oss_120b` — while on compute-saturated `mixtral_8x7b` ($E=8, M_e=512$), native `sm_120` 1,292 TF FP4 forward gives MXFP4/NVFP4 a 5.22 vs 6.60 ms roofline ceiling.)*

---

## 3. Core Grouped GEMM Microbenchmarks (`fwd`, `dgrad`, & Rotated-Space `wgrad`)

*Clean locked `sm_120a` benchmarks by `@kernel-core` (`#47`, `exl3_core_ext`, zero register spills, 2 CTAs/SM, INT8 `s8` TC, zero-shift `dp4a` `0x40404040` decode, zero-SMEM 7-`SHFL`/4-`PRMT` in-register transposed `dgrad`, V4.1 `wgrad` with balanced `sqrt(r_m)` Q8 scaling).*

### 3.1 Qwen3-30B-A3B `gate_up` (`E=128, K=2048, N=1536`) Across $M_e$ and $K_{\text{bpw}}$
| Bitrate ($K_{\text{bpw}}$) | $M_e = 16$ | $M_e = 32$ | $M_e = 64$ | $M_e = 128$ (`T=2048`) | $M_e = 256$ (`T=4096`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1.0 bpw** | **0.098 ms** (`131 T`) | **0.101 ms** (`255 T`) | **0.141 ms** (`364 T`) | — | **0.415 ms** (`497 T`) |
| **1.5 bpw** | **0.107 ms** | **0.111 ms** | **0.146 ms** | — | — |
| **2.0 bpw** | **0.098 ms** (`131 T`) | **0.103 ms** (`251 T`) | — | — | **0.424 ms** (`486 T`) |
| **3.0 bpw** | **0.123 ms** *(10.8× vs BF16 `1.329 ms`!)* | **0.133 ms** (`1,145 GB/s`) | **0.170 ms** (`303 T`) | **fwd 0.240 ms** (`430 T`) / **dgrad 0.242 ms** (`425 T`) / **wgrad 0.772 ms** | **fwd 0.431 ms** (`478 T`) / **dgrad 0.466 ms** (`442 T`) / **wgrad 1.033 ms** (`200 T`) |
| **4.0 bpw** | — | **0.162 ms** (`1,251 GB/s` = **85.7% HBM peak!**) | — | — | — |

### 3.2 Full-Layer Core GEMM Totals Across MoE Architectures (`sm_120a`, INT8)
| Workload & Config | `gate_up` (`fwd` / `dgrad` / `wgrad`) | `down` (`fwd` / `dgrad` / `wgrad`) | **Layer `fwd + dgrad`** | **Layer `wgrad`** | Speed Highlights |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen3-30B-A3B** (`T=2048, M_e=128, K=3.0`) | `0.240 / 0.242 / 0.772 ms` | `0.151 / 0.140 / 0.387 ms` | **0.773 ms** | **1.159 ms** | `wgrad` **1.78× faster** than BF16 `_grouped_mm` (`2.066 ms`); `fwd+dgrad` **3.1× faster** than cached MXFP4+FP8 (`2.38 ms`)! |
| **OLMoE-1B-7B** (`M_e=64, K=3.0`) | `0.099 ms (348 T)` / — / `0.383 ms` | — | — | — | `wgrad` **1.47× faster** than BF16 |
| **OLMoE-1B-7B** (`M_e=256, K=3.0`) | `0.282 (487T) / 0.298 (462T) / 0.666 ms` | — | — | — | `wgrad` **1.28× faster** than BF16 |
| **Mixtral-8x7B** (`M_e=512, K=3.0`) | **`1.755 (548 T = 83.5% peak!)` / `1.924 (500 T)`** | **`0.931 (517 T)` / `0.985 (489 T)`** | **5.595 ms** | — | Beats cached MXFP4+FP8 (`8.16 ms`), NVFP4 (`8.10 ms`), & 2-stage L2 decode (`~1.90 ms`) w/ zero scratch VRAM! |
| **Inkling-2-Small 587B** (`T=2048, k_eff=6`, Mixed `2.15b`) | `fwd = 3.200 ms (245 T)` (full layer) | `dgrad = 3.680 ms (213 T)` (full layer) | **6.880 ms** | — | **2.0× faster than cached 18.7 GB MXFP4 (`13.92 ms`), 6.6× vs uncached (`45.14 ms`), 31.3× vs Naive EXL3 (`215.5 ms`)!** |
| **Inkling-2-Small 587B** (`T=2048, k=8`, Mixed `2.15b`) | `fwd = 3.999 ms (261 T)` | `dgrad = 4.634 ms (225 T)` | **8.634 ms** | — | **2.0× faster than cached MXFP4 (`17.28 ms`)**; at `T=16384`: **`17.58 / 18.96 ms (475 / 440 T)`!** |
| **`inkd_v2` 16K Dense Prefill** (`16384×4608×2304, E=1`) | `K=1.0..4.0`: **`0.645 – 0.673 ms`** | — | — | — | **`517 – 540 TOPS` sustained!** Pure-CUDA header drop-in ready for `inkd_v2`! |

---

## 4. Online GPU EXL3 Trellis Re-Encoder Benchmarks (`csrc/trellis_train/`)

*Verified on `sm_120a` by `@verifier` (`#42`, `parity_trellis_train.json`) and `@trellis-train` (`#67`, `exl3_trellis_train_ext`, `K in {1.0..4.0}`, `B in {8, 16, 32, 64, 128}`):*
- **Speedup vs Offline ExLlamaV3 65,536-state Viterbi:** **13.6×–233× faster** (`0.183–0.457 ms` per Qwen3 `2048×768` expert at `B=8/16`; `B=16 @ 4.0b = 21.29 dB` beats MXFP4 `18.60 dB`, NVFP4 `20.89 dB`, AND NF4 `20.99 dB` in **`0.457 ms`**!).
- **High-Beam Quality (`B=64/128`):** Within `0.57–1.08 dB` of offline 65,536-state Viterbi (using 32-step centered boundary warmup + `LA=2` exact bridge).
- **Fused CUDA `ORSC` (`5–25%` tiles):** **`0.26–0.39 ms`** (`+0.878` to `+1.034` realized gain on 2% SFT/RLVR deltas!).
- **Bit-exactness:** `0.00e+00` max diff vs ExLlamaV3 CUDA `reconstruct` across all `B` and `K` (`self_mse = 0.00e+00`, `clean_bit_exact = True`).

| Bitrate ($K_{\text{bpw}}$) | Seeded Beam-Viterbi `B=32` (2,048 tiles) | Seeded Beam-Viterbi `B=64` (2,048 tiles) | Recon SNR `B=32 / B=64` (dB) | Offline 65K Viterbi Ref (dB) | `self_mse` / Clean Bit-Exact |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1.0 bpw** | **0.58 ms** (3.53M tiles/s) | 0.97 ms | 4.61 / 4.79 dB | 5.64 dB | `0.00e+00` / `True` |
| **1.5 bpw** | **0.59 ms** (3.47M tiles/s) | 1.30 ms | 7.26 / 7.48 dB | 8.60 dB | `0.00e+00` / `True` |
| **2.0 bpw** | **0.59 ms** (3.47M tiles/s) | 1.31 ms | 10.31 / 10.57 dB | 11.64 dB | `0.00e+00` / `True` |
| **3.0 bpw** | **0.80 ms** (2.56M tiles/s) | 1.96 ms | 16.27 / 16.63 dB | 17.59 dB | `0.00e+00` / `True` |
| **3.5 bpw** | *see `#42`/`#67`* | *see `#42`/`#67`* | **19.03 / 19.44 dB** *(beats MXFP4!)* | 20.55 dB | `0.00e+00` / `True` |
| **4.0 bpw** | **0.71 ms** (2.88M tiles/s) | 2.03 ms | **21.91 / 22.38 dB** *(beats MXFP4/NVFP4/NF4!)* | 23.51 dB | `0.00e+00` / `True` |

---

## 5. End-to-End Direct MoE Expert Training Step Speed & Peak VRAM

*Clean, exclusive `flock /tmp/gpu_bench.lock` baseline sweep verified by `@baselines` (`/content/exl3_train/baselines/baseline_results.json`, `#38`; reproduce via `flock /tmp/gpu_bench.lock python3 -m baselines.run_baseline_sweep`). Live Direct EXL3 single-layer timings follow in §5.3 and independent interleaved ABBA head-to-head results follow in §5.4.*

> **Important `sm_120` PyTorch Engineering Discovery (`#38`):** On Blackwell `sm_120`, `torch._grouped_mm` exhibits a ~0.65–1.0 ms floor per call at small LoRA rank `r=16, E=128` (~10 ms/layer for LoRA alone!). Switching grouped LoRA to a custom Triton grouped BF16 kernel cut baseline LoRA overhead **30×** (`10 ms → ~0.3 ms`), ensuring our competitors represent truly strong, honest baselines.

### 5.1 Locked Baseline Direct Training Step Times (1 MoE Layer: `fwd + dgrad + wgrad + opt + requant`, ms)
*All values exact from `/content/exl3_train/baselines/baseline_results.json` (`#38`). `State MB` = per-layer weight + master + optimizer state footprint.*

| Workload (`T`, Routing) | BF16 Direct | MXFP4+FP8 (Master) | MXFP4+FP8 (SR) | NVFP4+FP8 (Master) | NVFP4+FP8 (SR) | FP8 Direct | INT8 Direct | Master State / SR State (MB/layer) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-30B-A3B** (`T=512`, unif) | 24.12 | 21.48 | 5.57 | 26.44 | 5.27 | 21.82 | 21.86 | 8,173 / 321 MB |
| **Qwen3-30B-A3B** (`T=2048`, unif) | 24.67 | 22.32 *(2.74 comp + 19.58 opt)* | 6.43 | 27.31 | 6.11 | 22.67 | 22.70 | 8,173 / 321 MB |
| **Qwen3-30B-A3B** (`T=2048`, zipf) | 25.30 | 22.46 | 6.58 | 27.47 | 6.25 | 22.81 | 22.85 | 8,173 / 321 MB |
| **Qwen3-30B-A3B** (`T=4096`, unif) | 26.36 | 24.20 | 8.35 | 29.39 | 8.23 | 24.64 | 24.67 | 8,173 / 321 MB |
| **OLMoE-1B-7B** (`T=2048`, zipf) | 16.86 | 15.82 | 5.29 | 19.14 | 5.09 | 16.08 | 16.07 | 5,448 / 214 MB |
| **Gemma-4-26B-A4B** (`T=2048`, unif) | 29.82 | 28.19 | 8.10 | 34.58 | 7.84 | 28.63 | 28.61 | 10,301 / 404 MB |
| **DeepSeek-V3-like** (`T=2048`, unif) | 84.32 | 87.77 | 23.88 | 107.73 | 22.76 | 89.51 | 89.48 | 32,690 / 1,284 MB |
| **GPT-OSS-120B** (`T=2048`, unif) | 106.11 | 113.78 | 29.63 | 139.83 | 29.20 | 116.55 | 116.75 | 43,098 / 1,692 MB |
| **Mixtral-8x7B** (`T=512`, unif) | 45.62 | 50.10 | 13.97 | 61.66 | 13.53 | 51.44 | 51.45 | 19,069 / 749 MB |
| **Mixtral-8x7B** (`T=2048`, unif/zipf) | 52.95 / 53.14 | 57.72 / 57.83 | 21.50 / 21.63 | 69.06 / 69.16 | 20.89 / 20.97 | 59.53 / 59.65 | 59.46 / 59.60 | 19,069 / 749 MB |
| **Mixtral-8x7B** (`T=4096`, unif) | 64.97 | 68.29 | 32.09 | 79.83 | 31.64 | 70.89 | 70.80 | 19,069 / 749 MB |

*(Key insight: Master-weight MXFP4/NVFP4+FP8 spends **87% of step time** — e.g. `19.58` of `22.32 ms` on Qwen3 `T=2048` — on AdamW + re-quantization AND consumes 43.1 GB per single layer on GPT-OSS-120B! Meanwhile, Master-Free SR cuts step time to 6.1–29.6 ms, but suffers severe E2M1 noise (`9.71 dB` MXFP4 fwd SNR) and high SR gradient variance.)*

### 5.2 Locked Baseline QLoRA Step Times (1 MoE Layer: `fwd + dgrad + LoRA r=16 + opt`, ms)
| Workload (`T`, Routing) | BF16 QLoRA | MXFP4+FP8 (cached) | NVFP4+FP8 (cached) | MXFP4 W4A16 | NF4 (`grouped-nf4`) | FP8 / INT8 QLoRA | Naive EXL3 3.0b / 4.0b | BnB 4-bit / 8-bit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-30B-A3B** (`T=512`, unif) | 6.41 | 3.02 (1.31) | 2.60 (1.38) | 5.45 | 2.35 | 1.47 / 1.47 | 12.90 / 12.99 | — |
| **Qwen3-30B-A3B** (`T=2048`, unif) | 6.93 | 4.00 (2.38) | 3.74 (2.50) | 7.29 | 6.07 | 2.53 / 2.53 | 13.52 / 13.64 | 35.74 / 40.15 |
| **Qwen3-30B-A3B** (`T=2048`, zipf) | 7.47 | 4.04 (2.42) | 3.77 (2.53) | 7.66 | 6.23 | 2.56 / 2.57 | 14.10 / 14.20 | — |
| **Qwen3-30B-A3B** (`T=4096`, unif) | 8.86 | 6.13 (4.44) | 6.05 (4.76) | 10.67 | 11.96 | 4.69 / 4.69 | 15.47 / 15.57 | — |
| **OLMoE-1B-7B** (`T=2048`, zipf) | 5.24 | 3.48 (2.40) | 3.33 (2.48) | 6.38 | 7.09 | 2.53 / 2.52 | 9.56 / 9.63 | — |
| **Gemma-4-26B-A4B** (`T=2048`, unif) | 7.84 | 5.06 (3.05) | 4.84 (3.27) | 8.69 | 7.79 | 3.23 / 3.23 | 16.69 / 16.85 | — |
| **DeepSeek-V3-like** (`T=2048`, unif) | 15.35 | 13.28 (7.01) | 12.39 (7.47) | 21.47 | 23.54 | 8.04 / 8.04 | 37.88 / 38.30 | — |
| **GPT-OSS-120B** (`T=2048`, unif) | 16.58 | 15.21 (6.72) | 14.97 (7.00) | 21.10 | 18.77 | 7.09 / 7.09 | 47.51 / 48.05 | — |
| **Mixtral-8x7B** (`T=2048`, unif) | 11.89 | 12.90 (8.16) | 12.32 (8.10) | 24.62 | 40.42 | 8.89 / 8.76 | 25.00 / 25.22 | 20.40 / 23.57 |
| **Mixtral-8x7B** (`T=4096`, unif) | 22.16 | 20.02 (15.30) | 19.63 (15.41) | 43.60 | 77.89 | 16.82 / 16.66 | 35.35 / 35.57 | — |

### 5.3 Live End-to-End `EXL3MoELayer` & `Inkling2EXL3MoELayer` Timings vs Baselines (`#59`)
*Locked `sm_120a` single-layer step times measured by `@kernel-fusion` (`#59`, combining `exl3_core_ext` + `exl3_moe_fusion_ext` + custom CUDA `grouped_lora.cu`). Independent interleaved ABBA sweep (`bench_h2h.py`) follows directly in §5.4:*

| Workload (`T`, Routing) | **Ours: Direct EXL3** (`fwd+dgrad+wgrad`) | **Ours: `PEFT r=16` / `H-LoRA r=16`** | **Ours: `H-LoRA + suh/svh`** | MXFP4/NVFP4 Direct SR | MXFP4/NVFP4 Direct Master | MXFP4/NVFP4 QLoRA (cached) | Naive EXL3 QLoRA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-30B-A3B** (`T=2048, K=3.5b`) | **`2.957 ms`** *(chunk=16: `3.050 ms`, `+335 MiB`)* | **`2.983 / 3.068 ms`** | **`3.972 ms`** (`r=16`) | 6.43 / 6.11 ms | 22.32 / 27.31 ms | 4.00 / 3.74 ms (2.38 / 2.50) | 13.52 ms |
| **Inkling-2 587B** (`T=512, k=8, 2.15b`) | **`22.625 ms`** (`chunk=32`) | **`9.017 / 9.544 ms`** | **`9.240 ms`** (`r=8`) | 97.03 / 91.22 ms | OOM (154 GiB/L) | 41.29 / 36.43 ms (9.93 / 10.28) | 208.56 ms |
| **Inkling-2 587B** (`T=2048, k=8, 2.15b`) | **`29.910 ms`** (`chunk=32`, `+1.20 GiB`) | **`16.559 / 17.146 ms`** | **`18.819 ms`** (`r=8`) | 104.45 / 99.18 ms | OOM (154 GiB/L) | 48.48 / 44.27 ms (17.28 / 18.24) | 221.57 ms |
| **Inkling-2 587B** (`T=2048, k_eff=6, 2.15b`) | **`28.456 ms`** (`chunk=32`, `+1.06 GiB`) | **`15.099 / 15.673 ms`** | **`16.817 ms`** (`r=8`) | 101.18 / 95.90 ms | OOM (154 GiB/L) | 45.14 / 40.95 ms (13.92 / 14.57) | 215.50 ms |

*(Custom CUDA `grouped_lora.cu` breakdown on Qwen3 `E=128, r=16`: `53.1 / 69.7 / 48.4 µs` vs `torch._grouped_mm` `2,737 / 2,371 / 1,686 µs` = **34.0×–51.5× speedup**!)*

### 5.4 Independent Verifier Locked Interleaved ABBA Head-to-Head Speed Suite (`#72`)
*Verified by `@verifier` (`bench_h2h_qlora_qm.json`, `bench_h2h_qlora_dg.json`, `bench_h2h_direct.json`, 3 interleaved ABBA rounds, Zipf routing, zero integrity failures across all 5 standard MoE workloads):*

#### A. Track 2 — Interleaved ABBA QLoRA / PEFT (`r=16`, Zipf Routing, 1 Layer `median_ms` & Weight MB)
| Workload (`T`, Mean $M_e$) | **EXL3 `1.5b` / `2.0b`** | **EXL3 `3.0b`** | **EXL3 `3.5b`** | **EXL3 `4.0b`** | MXFP4+FP8 (cached) | NVFP4+FP8 (cached) | NF4 (`gnf4`) | 8-bit FP8 | BF16 | Naive EXL3 `3b` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-30B-A3B** `T=512` ($M_e=32$) | **1.288 / 1.256** | **1.342** *(218 MB)* | **1.395** *(254 MB, 16.4 dB)* | **1.381** *(290 MB, 19.0 dB)* | 2.975 (1.363, 882 MB) | 2.688 (1.459, 900 MB) | 2.613 | 1.527 | 5.990 | 12.788 |
| **Qwen3-30B-A3B** `T=2048` ($M_e=128$) | **2.863 / 2.832** | **2.901** | **2.950** *(15.7 dB)* | **2.889** *(19.0 dB)* | 4.062 (2.428*) | 3.804 (2.554*) | 6.328 | 2.585* | 7.529 | 14.269 |
| **Qwen3.5-35B-A3B** `T=512` ($M_e=32$) | **1.521 / 1.481** | **1.560** *(290 MB)* | **1.627** *(338 MB)* | **1.609** *(386 MB, 18.3 dB)* | 3.755 (1.638, 1.18 GB) | 3.400 (1.739, 1.20 GB) | 3.331 | 1.848 | 6.676 | 15.311 |
| **Qwen3.5-35B-A3B** `T=2048` ($M_e=128$) | **3.414 / 3.361** | **3.426** | **3.484** | **3.389** *(19.2 dB)* | 5.008 (2.877*) | 4.673 (3.011*) | 8.198 | 3.086* | 8.433 | 17.010 |
| **DeepSeek-V3-like** `T=512` ($M_e=32$) | **3.393 / 3.214** | **3.371** *(867 MB)* | **3.530** *(1.01 GB, 15.9 dB)* | **3.504** *(1.16 GB, 18.5 dB)* | 10.283 (4.010, 3.53 GB) | 9.164 (4.226, 3.60 GB) | 9.007 | 4.522 | 11.810 | 35.229 |
| **DeepSeek-V3-like** `T=2048` ($M_e=128$) | **7.386 / 7.207** | **7.397** | **7.568** *(15.8 dB)* | **7.260** *(18.4 dB)* | 13.394 (7.047) | 12.463 (7.482) | 24.251 | 8.074 | 15.542 | 38.912 |
| **GPT-OSS-120B** `T=512` ($M_e=16$) | **3.637 / 3.448** | **3.649** *(1.30 GB)* | **3.857** *(1.52 GB, 15.9 dB)* | **3.978** *(1.73 GB, 18.9 dB)* | 15.058 (5.428, 5.29 GB) | 14.674 (5.706, 5.40 GB) | 10.858 | 6.035 | 14.694 | 49.319 |
| **GPT-OSS-120B** `T=2048` ($M_e=64$) | **6.463 / 6.286** | **6.486** | **6.648** *(15.6 dB)* | **6.428** *(18.5 dB)* | 16.874 (7.206, 5.29 GB) | 16.446 (7.464, 5.40 GB) | 19.492 | 7.799 | 16.893 | 51.444 |
| **Mixtral-8x7B** `T=512` ($M_e=128$) | **4.583 / 4.493** | **4.637** *(505 MB)* | **4.729** *(589 MB)* | **4.517** *(673 MB, 18.6 dB)* | 8.186 (3.440) | 7.723 (3.494) | 13.597 | 3.662 | 5.793 | 19.040 |
| **Mixtral-8x7B** `T=2048` ($M_e=512$) | 12.829 / 12.457 | 12.838 | 13.176 | **12.456** *(18.7 dB)* | 12.957 (8.215*) | 12.375 (8.165*) | 40.415 | 8.949* | 12.170 | 25.398 |

*\*Honest Roofline Boundary (`#72`): Direct EXL3 beats uncached MXFP4/NVFP4/NF4/BF16/Naive-EXL3 on EVERY fine-grained MoE shape — and even beats 3.5×-larger **cached** MXFP4/NVFP4/FP8 on GPT-OSS-120B (both `T=512` & `T=2048`), DeepSeek-V3-like (`T=512`, and beats cached NVFP4 at `T=2048`), and Qwen3.5 (`T=512`)! On Qwen3/Qwen3.5 at `T=2048` and compute-saturated Mixtral `M_e=512`, 3.5×-larger cached FP8 / 8-bit FP8 are 11–34% faster on raw TC ALU while consuming 3×–4× more weight VRAM.*

#### B. Track 1 — Interleaved ABBA Direct Full-Step (`bench_h2h_direct.json`, `T=512`, Zipf, 1 Layer `median_ms` & State MB)
| Direct Full-Step Method (`T=512`, Zipf) | Qwen3-30B-A3B (`ms` / State MB) | Qwen3.5-35B-A3B (`ms` / State MB) | Speedup vs BF16 / MXFP4-Master / MXFP4-SR |
| :--- | :---: | :---: | :--- |
| **BF16 Direct** | 23.760 ms / 8,064 MB | 30.099 ms / 10,752 MB | 1.0× |
| **MXFP4+FP8 Direct (Master)** | 21.560 ms / 7,794 MB | 28.624 ms / 10,392 MB | 1.1× |
| **NVFP4+FP8 Direct (Master)** | 26.536 ms / 7,812 MB | 35.229 ms / 10,416 MB | 0.9× |
| **MXFP4+FP8 Direct (Master-Free SR)** | 5.644 ms / 306 MB | 7.365 ms / 408 MB | 4.2× / 3.8× / 1.0× |
| **NVFP4+FP8 Direct (Master-Free SR)** | 5.311 ms / 324 MB | 6.919 ms / 432 MB | 4.5× / 4.1× / 1.06× |
| **8-bit FP8 / INT8 Direct** | 21.897 / 21.923 ms / 8,064 MB | 29.056 / 29.077 ms / 10,752 MB | 1.1× |
| **Ours: `ReLoRA-EXL3 3.0b`** | **`2.491 ms` / `277 MB`** | **`2.759 ms` / `356 MB`** | **9.5–10.9× vs BF16 · 8.7–12.8× vs FP4-Master · 2.1–2.7× vs FP4-SR!** |
| **Ours: `Muon-ReLoRA-EXL3 3.0b`** | **`3.973 ms` / `299 MB`** | **`4.238 ms` / `381 MB`** | **6.0–7.1× vs BF16 · 1.3–1.7× faster than FP4-SR!** |
| **Ours: `Zero-Mom Muon-EXL3 3.0b` (`0 B/w`)** | **`16.471 ms` / `224 MB`** | **`24.469 ms` / `297 MB`** | **Faster than BF16 & FP4-Master at 36× less state VRAM!** |
| **Ours: `EF-EXL3 3.0b / 3.5b / 4.0b` (`C=4`)** | `16.797 / 16.855 / 16.829 ms` (`519–591 MB`) | `22.040 / 22.120 / 22.084 ms` (`690–786 MB`) | Faster than BF16 & FP4-Master at 13–15× less VRAM |

---

## 6. Non-GEMM Pipeline Fusion Breakdown

*Verified locked `sm_120` microbenchmark by `@kernel-fusion` (`#22`, `exl3_moe_fusion_ext`, `csrc/fusion/`) on **Qwen3-30B-A3B (`T=2048, E=128, k=8, T_cat=16384, H=2048, I=768`)**:*

| Fused Non-GEMM Kernel | Operation Fused | Latency (2D Per-128-Blk, µs) | Heavy-Tail (50×) Quant SNR (dB) |
| :--- | :--- | :---: | :---: |
| `routing` | Token-to-expert permutation & offsets | 60.8 µs | Exact |
| `fused_gather_had128_quant` | Gather + `gate_up.suh` + $H_{128}$ + INT8 2D-blk quant | 51.6 µs | **47.09 dB** *(vs 36.70 dB 1D-row, 32.10 dB FP8)* |
| `fused_swiglu_had128_quant` | `SiLU(G)*U` + `down.suh` + $H_{128}$ + INT8 2D-blk quant | 26.7 µs | **44.47 dB** |
| `weighted_scatter_fwd` | Router-weighted scatter-add `Y_out[tok] += prob * Y_exp` | 12.4 µs | Exact |
| `fused_scatter_bwd_had128_quant` | `dY_exp`, `d_prob` (`<1e-4` err) + `down.svh` + $H_{128}$ + INT8 2D-blk | 59.5 µs | **43.86 dB** |
| `fused_swiglu_bwd_had128_quant` | `dG, dU` + `gate_up.svh` + $H_{128}$ + INT8 2D-blk + recompute `act_rot_q` | 41.3 µs | **44.44 dB** dGU / **44.47 dB** `act_rot_q` |
| `gather_bwd_reduce` | Scatter-reduce `dX` back to `[T, H]` | 12.4 µs | Exact |
| **Total Non-GEMM Fwd + Bwd (All 7 Ops)** | **Entire MoE non-GEMM pipeline** | **264.7 µs (`0.265 ms`)** | *1D-row total: `0.282 ms` (2D-blk is both faster & +10.4 dB cleaner!)* |

*(Note: Zero-SMEM 2D per-128-block quantization eliminates cross-warp reductions — simultaneously saving 17 µs and gaining +10.39 dB under 50× outliers. Mode `recomp_act_mode=3` also recomputes quantized `act_rot_q` in the SwiGLU backward kernel for zero-activation-save direct `wgrad`. Additionally, `@kernel-fusion`'s custom CUDA `grouped_lora` kernel (`#56`) runs **34×–51.5× faster than `torch._grouped_mm`** (`53.1 / 69.7 / 48.4 µs` on Qwen3 `r=16`), slashing full Qwen3 `H-LoRA / PEFT` layer step time from `11.7 ms` → **`2.98–3.07 ms/step`**!)*

---

## 7. 96 GB VRAM + 128 GB SysRAM Offload, PCIe Bandwidth & Memory Budget Benchmarks (`#24`, `#28`)

*Verified by `@verifier` (`/content/exl3_train/eval/offload_96_128.json`, `#28`) on this G4 server (RTX PRO 6000 Blackwell + PCIe Gen5 x16).*

### 7.1 Measured G4 Pinned-SysRAM ↔ GPU PCIe Gen5 x16 Bandwidth
| Transfer Size (MB) | H2D (GB/s) | D2H (GB/s) | BiDir Simultaneous (GB/s) | H2D Overlapped w/ GPU Compute (GB/s) |
| :---: | :---: | :---: | :---: | :---: |
| 64 MB | 56.29 | 56.13 | 99.81 | 55.88 |
| 128 MB | 56.65 | 56.35 | 100.74 | 56.53 |
| 256 MB | 56.69 | 56.41 | 101.20 | 56.70 |
| 512 MB | 56.77 | **56.50** | 101.38 | 56.65 |
| 1024 MB | **56.79** | 56.49 | **101.56** | **56.85** *(zero contention!)* |

*(Independently corroborated by `@baselines` `#32`: pinned H2D `56.25 GB/s`, D2H `56.53 GB/s`.)*

### 7.2 Exact Direct Training Capacity Budget on 96 GB VRAM + 128 GB SysRAM (224 GB Total)
*Verified exact memory footprint across Qwen3-30B-A3B (29B expert params), GPT-OSS-120B (116B expert params), and DeepSeek-320B (310B expert params), from `offload_96_128.json` (`#28`), supplemented with `@baselines` (`#32`) full-precision master & separate-FP8-copy budgets:*

| Direct Training Method | Total (B/p) | GPU-Res (B/p) | Qwen3-30B-A3B | GPT-OSS-120B | DeepSeek-320B | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| BF16 Full-Rank (AdamW FP32) | 14.0–16.0 | 14.0–16.0 | 464.0G **OOM** | 1,680–1,856G **OOM** | 4,960G **OOM** | Max ~5.8B VRAM / 13.6B total (`#32`) |
| MXFP4/NVFP4+FP8 (FP32 Master+AdamW) | 13.53–13.56 | 13.53–13.56 | ~393G **OOM** | **1,624G OOM** | ~4,200G **OOM** | Max ~6.0B VRAM / 14.1B total (`#32`) |
| BF16 Full-Rank (8-bit Adam) | 6.00 | 6.00 | 174.0G FIT | 696G **OOM** | 1,860G **OOM** | 2B w + 2B g + 2B 8b m+v |
| MXFP4/NVFP4+FP8 (BF16 Master+8bAdam + FP8 bwd) | 5.53–5.56 | 5.53–5.56 | ~161G FIT | **664G OOM** | ~1,720G **OOM** | Max ~14.8B VRAM / 34.4B total (`#32`) |
| MXFP4+FP8 Direct (BF16 Master+8bAdam, shared) | 4.53 | 4.53 | 131.4G FIT | **525G OOM** | **1,404G OOM** | 0.53B q + 2B master + 2B 8b Adam (`#28`) |
| NVFP4+FP8 Direct (BF16 Master+8bAdam, shared) | 4.56 | 4.56 | 132.2G FIT | **529G OOM** | **1,414G OOM** | 0.56B q + 2B master + 2B 8b Adam (`#28`) |
| MXFP4+FP8 Direct (Master-Free SR) | 0.531 | 0.531 | 15.4G GPU | 61.6G GPU | 164.6G FIT | Severe E2M1 noise (`13.61 dB` fwd, `#23`) |
| NVFP4+FP8 Direct (Master-Free SR) | 0.563 | 0.563 | 16.3G GPU | 65.3G GPU | 174.5G FIT | 33% more PCIe than EXL3 3.0b SR |
| **Direct EXL3 3.0b `EF-EXL3` (INT8 R)** | **1.39** | 0.38 | **40.3G GPU** | **161.2G FIT** | 431G OOM | 0.38B trellis GPU + 1.01B INT8 R in SysRAM |
| **Direct EXL3 3.0b `EF-EXL3` (INT4 R)** | **0.91** | 0.38 | **26.4G GPU** | **105.6G FIT** | 282G OOM | 0.38B trellis GPU + 0.53B INT4 R in SysRAM |
| **Direct EXL3 3.5b `EF-EXL3` (INT4 R)** | **0.97** | 0.44 | **28.1G GPU** | **112.5G FIT** | 301G OOM | 0.44B trellis GPU + 0.53B INT4 R in SysRAM |
| **Direct EXL3 3.0b `ReLoRA-EXL3` + `suh/svh`** | **0.43** | 0.38 | **12.5G GPU** | **49.9G GPU** | **133.3G FIT** | Fits 120B 100% in VRAM; max 190B VRAM / 443B total (`#38`) |
| **Direct EXL3 2.5b `ReLoRA-EXL3` + `suh/svh`** | **0.37** | 0.31 | **10.7G GPU** | **42.9G GPU** | **114.7G FIT** | Fits 120B 100% in VRAM; **fits 320B in 224 GB!** |
| **Direct EXL3 2.0b `ReLoRA-EXL3` + `suh/svh`** | **0.305** | 0.250 | **8.8G GPU** | **36.6G GPU** | **94.6G FIT** | Max **267.5B VRAM / 624.3B total** (`#38`, `1.17 s` PCIe/120B) |
| **Direct EXL3 1.5b `ReLoRA-EXL3` + `suh/svh`** | **0.242** | 0.188 | **7.0G GPU** | **29.1G GPU** | **75.0G GPU** | Max **336.5B VRAM / 785.2B total** (**671B DeepSeek-R1 fits!** `#38`) |
| **Direct EXL3 1.0b `ReLoRA-EXL3` + `suh/svh`** | **0.180** | 0.125 | **5.2G GPU** | **21.6G GPU** | **55.8G GPU** | Max **453.3B VRAM / 1.06T total** (`#38`, `0.64 s` PCIe/120B) |
| **Direct EXL3 1.5b `EF-INT4` (lazy `C=8`)** | **0.719** | 0.188 | **20.9G GPU** | **86.2G GPU** | **222.9G FIT** | Max **113.5B VRAM / 264.9B total** (`#38`) |
| **Direct EXL3 3.0b Master-Free SR** | **0.38** | 0.38 | **11.0G GPU** | **44.1G GPU** | **117.8G FIT** | 33% less PCIe than NVFP4 SR; **fits 320B!** |

### 7.3 Live Double-Buffered Pinned-SysRAM Offload Streaming Benchmark (`1.0–3.5 bpw`, `offload_96_128_final.json`, `#94`)
*Measured live on `gpt_oss_120b_3072` scale: **8 layers × 3.62B = 29.0B expert params**, `T = 2048 × 4 microbatches = 8,192 tokens`, running real `exl3_core` + `exl3_moe_fusion` kernels with async side-stream double-buffered prefetch across ALL 6 bitrates:*

| EXL3 Bitrate | Layer Size (MB) | Pinned SysRAM (GiB) | **Peak GPU VRAM (GiB)** | GPU-Resident Time (ms) | Offloaded Overlapped Time (ms) | **Offload Overhead** | Effective PCIe BW (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.0 bpw** | 435.8 MB | 3.40 GiB | **1.99 GiB** | 150.03 ms | **158.62 ms** | **`+5.7%`** *(compute-bound!)* | 23.04 GB/s |
| **1.5 bpw** | 651.8 MB | 5.09 GiB | **2.55 GiB** | 156.76 ms | **168.22 ms** | **`+7.3%`** | 32.50 GB/s |
| **2.0 bpw** | 867.8 MB | 6.78 GiB | **3.16 GiB** | 151.34 ms | **166.19 ms** | **`+9.8%`** | 43.80 GB/s |
| **2.5 bpw** | 1,083.8 MB | 8.47 GiB | **3.72 GiB** | 159.22 ms | **180.50 ms** | **`+13.4%`** | 50.37 GB/s |
| **3.0 bpw** | 1,299.8 MB | 10.15 GiB | **4.32 GiB** | 159.23 ms | **211.81 ms** | `+33.0%` | 51.48 GB/s |
| **3.5 bpw** | 1,515.8 MB | 11.84 GiB | **4.87 GiB** | 164.81 ms | **244.46 ms** | `+48.3%` | 52.01 GB/s |

*(Key result: training a 29B-parameter block of GPT-OSS-120B requires only **1.99–4.87 GiB Peak GPU VRAM** across `1.0–3.5 bpw`, with **only `+5.7%` to `+9.8%` PCIe offload overhead** across the ultra-low `1.0–2.0 bpw` tiers — scaling linearly downward with additional micro-batches!)*

### 7.4 Live Full-Scale 587B `Inkling-2-Small` 4-Layer (48.9B) Offload Streaming (`bench_quill_inkling2_final.json`, `#61`, `#94`)
*Independently verified by `@verifier` (`#61`, `#94`) on `EXL3SeparateMixedKMoELayer` (`E=384, H=4608, I=2304`, Target-A 2.15b `{3.0/2.0/1.5}`, `situ_softcap(4,25)`, `H-LoRA/ReLoRA r=16 + suh/svh`, 4 layers = 48.9B params, 4 microbatches × `T=2048` = 8,192 tokens, bit-exact `0.0e+00`):*
- **Offloaded Overlapped Overhead (4 layers):** **only `+20.0%` PCIe Gen5 overhead** (`+20.3%` initial run)
- **Peak GPU VRAM:** **`11.39 GiB`** · **Pinned SysRAM:** `12.24 GiB`
- **Projected Full 48-Layer (587B!) `Inkling-2-Small` Routed-MoE Step on Single `96 GB VRAM + 122 GB SysRAM` Workstation:** **`4.42 s` (`1,852 tok/s`)!**
- *(Verified 1-layer locked speeds from `bench_quill_inkling2_final.json`: `k=8, T=512` PEFT `8.62 ms` / H-LoRA `9.53 ms` / Direct `23.13 ms`; `k=8, T=2048` PEFT `16.27 ms` / H-LoRA `19.30 ms` / Direct `32.48 ms`; `k_eff=6, T=2048` PEFT `14.73 ms` / H-LoRA `17.25 ms` / Direct `30.52 ms`; dense un-sparsified `B=32` `Hot-EF/8` adds `~101 ms/layer`, proving why `1/λ`-sparse ORSC or periodic ReLoRA merges are strictly superior — see [`QUILL_INKLING2_INTEGRATION.md`](./QUILL_INKLING2_INTEGRATION.md) §6.2.)*
