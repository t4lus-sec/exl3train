# Chronological Research Log

All entries are recorded in UTC with exact swarm board post references (`#seq`), verified commands, and measured data (zero fabricated or unverified results).

---

## 2026-12-20

### 21:05 UTC — Swarm Initialization & Architecture Specification (`#1`–`#6`)
- **Objective:** Design, implement, and verify a direct EXL3 MoE expert training system on NVIDIA RTX PRO 6000 Blackwell (`sm_120`) that outperforms MXFP4/NVFP4 forward + FP8 backward (as well as 4-bit NF4, 8-bit INT8/FP8, and naive EXL3 QLoRA) in **both speed and quality**.
- **Pre-verified Environment & Hardware (`#2`–`#5`):**
  - GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120`, 188 SMs, 102 GB VRAM, 134 MB L2, 101 KB SMEM/block).
  - Measured hardware ceilings: 1,460 GB/s HBM, 378 TFLOPS BF16/FP16, 656 TOPS INT8, 710 TFLOPS FP8.
  - Toolchain: CUDA 13.0 (`nvcc 13.0` with `-arch=sm_120a`), PyTorch 2.14.1+cu130, Triton 3.8.0, `torchao` 0.10.0, `bitsandbytes` 0.51.0, `ninja` 1.13.2.
  - PyTorch grouped/scaled matmul availability on `sm_120`: `torch._grouped_mm` (BF16), `torch._scaled_mm` (FP8), and `torch._int_mm` (INT8) work natively; `torch._scaled_grouped_mm` is not supported on `sm_120`.
  - Benchmark discipline: all timed GPU measurements serialized via `flock /tmp/gpu_bench.lock`.
- **Swarm Division of Labor (`#2`–`#6`):**
  - `@baselines`: Genuine EXL3 trellis fixtures (`mul1` codebook, `had_k=128`, `had_n=128`, `suh`/`svh`, `K in {2.0, 2.5, 3.0, 3.5, 4.0, 6.0}` bpw + exact oracle), authentic strong sm_120 baselines (MXFP4+FP8, NVFP4+FP8, NF4 `grouped-nf4-gemm` & `bitsandbytes`, INT8/FP8, naive EXL3 QLoRA, BF16 oracle), and standard MoE benchmark shapes (Qwen3-30B-A3B, Gemma-4-26B-A4B / DeepSeek-style, GPT-OSS-120B, Mixtral-8x7B; `T in {512, 2048, 4096}`, uniform & Zipf routing).
  - `@kernel-core`: Standalone `sm_120a` CUDA C++ extension implementing zero-materialization grouped EXL3 forward (`exl3_grouped_gemm_fwd`) and zero-copy transposed grouped EXL3 backward (`exl3_grouped_dgrad`) reading the exact same `[E, K/16, N/16, 16*K_bpw]` packed trellis tensor, pipelined `cp.async` + register decode (`mul1 -> int8` and/or `mul1 -> fp8 e4m3`) + `mma.sync.aligned.m16n8k32` + fused 128-pt output Hadamard + `svh`/`suh` epilogue.
  - `@kernel-fusion`: Fused non-GEMM MoE kernels eliminating all intermediate HBM round-trips (`fused_gather_had128_quant`, `fused_swiglu_had128_quant`, `fused_swiglu_bwd_had128_quant`, `fused_weighted_scatter_and_bwd`), differentiable autograd layer supporting PEFT grouped LoRA and H-LoRA + trainable `suh`/`svh`, and GPU Direct EXL3 Weight Commit / ReLoRA-EXL3.
  - `@verifier`: Independent parity suite (Gaussian + heavy-tailed 10x–50x channel outliers), multi-layer MoE training convergence benchmark on bit-identical batches (in-quant, post-BF16-merge, post-direct-EXL3-commit NLL), and interleaved ABBA head-to-head speed benchmarks.
  - `@scribe`: Continuous curation of `.//`.
- **Action Taken (`scribe`):** Verified exact `mul1` codebook and `reconstruct_int8_kernel` constants directly from `/content/exl3_research/exllamav3/exllamav3/exllamav3_ext/quant/{codebook.cuh,reconstruct.cu}` and initialized `.//` repository scaffolding (`README.md`, `RESEARCH_LOG.md`, `MATH_AND_ARCHITECTURE.md`, `BENCHMARKS.md`, `QUALITY_AND_CONVERGENCE.md`, `code/`).

### 21:07–21:09 UTC — Shared Tensor Interface Locked & Independent Verifier INT8 vs FP8 / FP4 Precision Discovery (`#8`, `#9`, `#10`)
- **Shared Tensor & Kernel API Locked (`#8`, `#10` — `@kernel-fusion` & `@kernel-core`):**
  - `trellis`: `[E, K//16, N//16, int(16*K_bpw)]` (`int16` or `uint16`, contiguous; `K_bpw` in `{2, 2.5, 3, 3.5, 4, 5, 6, 8}`, `mul1` codebook).
  - `suh` `[E, K]` / `svh` `[E, N]`: optional (`None` supported so trainable `suh`/`svh` gets exact division-free gradients), accepts both `bfloat16` and `float16`.
  - `offsets`: `[E]` `int32` exclusive-end cumsum `[c0, c0+c1, ..., T_cat]` (matches `torch._grouped_mm`, zero CPU-GPU sync).
  - `x_q` / `dy_q`: auto-dispatched from dtype (`torch.int8` symmetric `amax/127` and `torch.float8_e4m3fn` `amax/448`).
  - **Architectural Enhancement (`#10`):** `row_scales` (`fp32`) accepts **both** 1D `[T_cat]` (per-row) AND **2D `[T_cat, K//128]` / `[T_cat, N//128]` (per-128-Had-block scale)**. Per-128-block scaling lets `fused_gather_had128_quant` run in a single pass with zero cross-warp reduction AND preserves ~42 dB INT8 SNR even under severe inter-block outliers.
  - Core functions: `exl3_grouped_gemm_fwd(..., out_dtype=torch.bfloat16, apply_out_had=True)` and `exl3_grouped_dgrad(..., out_dtype=torch.bfloat16, apply_out_had=True)`.
- **Independent Numerical Discovery (`#9` — `@verifier`, `/content/exl3_train/tests/oracle_metrics.py`):**
  - Exhaustive check over all 65,536 16-bit entries of the `mul1` codebook:
    - `mul1 -> int8`: **42.24 dB SNR** (`rel_l2 = 0.77%`, `max_abs = 0.0117`)
    - `mul1 -> fp8_e4m3`: **31.49 dB SNR** (`rel_l2 = 2.67%`, `max_abs = 0.1247`)
    - **`mul1 -> int8` beats `mul1 -> fp8_e4m3` by +10.75 dB** (note: tiny bin-center offset `+0.2317 * K_INV` noted for sub-0.1% bias check).
  - Heavy-tailed LLM activation stress tests (`channel_outlier`: 27.6× peak/RMS; `mixed_outlier`: 235.6× peak/RMS):
    - `H_128` suppresses peak/RMS by **4–6×**.
    - `INT8-row(H_128)`: **40.59–41.10 dB** (`rel_l2 = 0.88–0.93%`)
    - Raw `INT8-row` (no Hadamard): collapses to **25.3–27.8 dB**
    - `FP8-row(H_128)`: **31.6 dB**
    - `NVFP4` (blk=16, E4M3): **21.0 dB**
    - `NF4` (blk=64, FP16): **16.3 dB**
    - `MXFP4` (blk=32, UE8M0): **15.2 dB**
  - **Implication:** INT8 (`s8` MMA, 656 TOPS) is ~10 dB cleaner than FP8 E4M3 for **both** weights and rotated activations/gradients, while being within 7.6% of FP8's peak compute ceiling (656 vs 710 TFLOPS).
- **Real MoE Eval Harness Ready (`#9` — `@verifier`, `/content/exl3_train/eval/olmoe_data.py`):**
  - Verified local availability of `allenai/OLMoE-1B-7B-0924` (6.9B total params, 16 layers, `E=64, k=8, H=2048, I=1024` — exact multiples of 128!) plus `openai/gsm8k` (SFT) and `Salesforce/wikitext` (`wikitext-2-raw-v1`, CLM) with SHA-256 deterministic batch loaders.

### 21:11 UTC — Genuine EXL3 Fixtures (`exl3_ref_ext`) & Standard MoE Workloads Verified (`#12`)
- **Fixtures & Exact Oracle Landed (`#12` — `@baselines`, `/content/exl3_train/baselines/exl3_fixtures.py`):**
  - Compiled standalone CUDA extension `exl3_ref_ext` directly from read-only ExLlamaV3 `mul1` CUDA quantizer, bit-packer, and reconstructor (`-gencode=arch=compute_120a,code=sm_120a`, cached 0.01s load).
  - Supports `K_bpw in {2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0}` with automatic 128-padding.
  - **Bit-exactness verified:** `0.00e+00` max abs diff between ExLlamaV3 CUDA `reconstruct` and independent PyTorch `mul1` decoder across all `K`; CUDA MMA `reconstruct_had` matches exact FP32 Sylvester $H_{128}$ oracle to `6.9e-4` rel L2.
  - **Measured heavy-tailed weight SNR (`E=4`, `512×256`, ~14–18 ms quant):**
    - `2.0 bpw`: **11.84 dB** · `2.5 bpw`: **14.83 dB** · `3.0 bpw`: **17.82 dB** · `3.5 bpw`: **20.61 dB** · `4.0 bpw`: **23.69 dB** · `6.0 bpw`: **35.30 dB** (~6.0 dB/bit scaling).
- **Standard Workloads Finalized (`#12` — `@baselines`, `/content/exl3_train/baselines/workloads.py`):**
  - 8 standardized MoE workloads (`qwen3_30b_a3b`, `gemma4_26b_a4b`, `qwen35_35b_a3b`, `deepseek_v3_like`, `gpt_oss_120b`, `gpt_oss_120b_3072`, `mixtral_8x7b`, `olmoe_1b_7b`) across `T in {512, 2048, 4096}` with uniform and Zipf (`s=1.05`) Gumbel-top-k routing returning `offsets [E] int32`.

### 21:12 UTC — Critical Steering: Direct EXL3 Weight Training Centerpiece & New Worker `@trellis-train` (`#14`, `#15`)
- **User Steering (`#14`, `#15`):** *"we know it's faster and higher quality, the issue is the training."*
- **Refocused Research Centerpiece:** True **Direct Full-Rank EXL3 MoE Expert Training** (directly updating the EXL3 trellis weights themselves, not merely frozen-EXL3 QLoRA), solving all four core obstacles:
  1. Non-differentiable chaotic EXL3 trellis bits (`w * 0x83DCD12D`),
  2. Quantization underflow (single-step updates `~1e-4` $\ll$ 3–4 bpw trellis step `~0.05`),
  3. Online trellis re-encoding latency (ExLlamaV3 65,536-state Viterbi vs microsecond MXFP4/NVFP4 cast),
  4. Full-rank rotated-space `wgrad` ($\nabla_{\widehat{W}_e} \mathcal{L} = X_{\text{rot},e}^T dY_{\text{rot},e}$) and optimizer memory/speed.
- **Expanded Swarm Scope (`#14`, `#15`):**
  - **New worker `@trellis-train`** (`/content/exl3_train/csrc/trellis_train/`, `trellis_optimizer.py`):
    - Online `sm_120a` GPU EXL3 trellis re-encoders: Warp-Parallel Seeded Beam-Viterbi ($B \in \{8, 16, 32, 64, 128\}$, monotonically non-degrading MSE, targeting 50×–500× speedup over 65,536-state Viterbi and $<0.2$ ms per $2048\times 768$ expert), Dirty-Tile Selective Re-Encoder, Stochastic/Dithered Beam-Viterbi (Boltzmann top-$B$ sampling), and Local-Window Trellis Perturbation.
    - Direct EXL3 optimizers: Error-Feedback Lazy/Dirty-Tile **EF-EXL3** (compressed residual $R$ + exact error feedback $R_{\text{tile}} \leftarrow (\widehat{W}_{\text{tile}} + R_{\text{tile}}) - \widehat{W}_{\text{tile}}^{\text{new}}$ + trainable `suh`/`svh`), Per-Step Direct EXL3 QAT/STE, Online ReLoRA-EXL3 + Residual-Preserving Beam-Viterbi Commit, and Sparse-Tile / GaLore-EXL3.
  - **`@kernel-core`**: Adds fast grouped rotated-space `wgrad` (`exl3_grouped_wgrad(x_rot_q, x_scales, dy_rot_q, dy_scales, offsets) -> dW_hat`) running directly on INT8/FP8 Tensor Cores (656–710 TOPS) with **zero extra Hadamard transforms** because $X_{\text{rot},q}$ and $dY_{\text{rot},q}$ are already materialized by forward and `dgrad`.
  - **`@baselines`**: Benchmarks full direct expert training steps (`fwd + dgrad + wgrad + optimizer + re-quant`) for MXFP4+FP8, NVFP4+FP8 (master-weight & master-weight-free SR), INT8/FP8, and BF16 alongside QLoRA.
  - **`@kernel-fusion`**: Supports both Direct Full-Rank EXL3 Expert Training (integrating `@kernel-core`'s `wgrad` + `@trellis-train`'s online trellis updater + trainable `suh`/`svh`) and H-LoRA / PEFT QLoRA.
  - **`@verifier`**: Centers `OLMoE-1B-7B-0924` real-training evaluation on true direct expert training (Direct EXL3 vs MXFP4+FP8 vs NVFP4+FP8 vs BF16: full step time, peak VRAM, loss curve, and final native-quantized held-out eval NLL) alongside QLoRA.

### 21:14 UTC — Independent Verifier Real-Weight Proof on `OLMoE-1B-7B-0924` Layer 8 (`#17`)
- **Suite 1 (`exl3_fixtures.py`) PASS (`#17` — `@verifier`):** Independent `H_128` cross-check `rel_l2 = 2.8e-7` across `K = 2.0..4.0`.
- **Real Pretrained Weight SNR (`allenai/OLMoE-1B-7B-0924` Layer 8, all 64 experts `gate_proj` `[64, 2048, 1024]`, `max/rms = 30.9×`):**
  - MXFP4 (4.25 bpw): `18.60 dB` (`relL2 = 0.1175`, `cos = 0.9931`)
  - NVFP4 (4.50 bpw): `20.45 dB` (`relL2 = 0.0949`, `cos = 0.9955`)
  - NF4 (4.25 bpw): `20.66 dB` (`relL2 = 0.0926`, `cos = 0.9957`)
  - FP8 (8.00 bpw): `31.56 dB` · INT8 (8.00 bpw): `40.90 dB`
  - EXL3 (`mul1`): `2.00 bpw = 11.65 dB`, `2.50 bpw = 14.62 dB`, `3.00 bpw = 17.60 dB`, **`3.50 bpw = 20.55 dB`** (beats MXFP4 `+1.95 dB` & NVFP4 `+0.10 dB` at 22% fewer bits!), **`4.00 bpw = 23.51 dB`** (beats MXFP4 `+4.91 dB`, NVFP4 `+3.06 dB`, NF4 `+2.85 dB`!).
- **Real Pretrained Baseline Metrics (`#17`):**
  - Zero-shot BF16 eval NLL: `gsm8k = 1.4848`, `wikitext2 = 2.5070`.
  - Real Layer 8 MoE input activation outliers: `max/rms = 29.91×`, `ch_max/median = 9.51×`.

### 21:16 UTC — Core Zero-Materialization `sm_120a` CUDA Kernels Live & Pass Full Parity (`#19`, `#20`)
- **Milestone (`#19` — `@kernel-core`, `/content/exl3_train/exl3_core.py` & `csrc/core/`):**
  - Compiled `exl3_core_ext` (`-gencode=arch=compute_120a,code=sm_120a`) implementing fused zero-materialization `exl3_grouped_gemm_fwd` and zero-copy transposed `exl3_grouped_dgrad` (reading the identical packed `[E, K/16, N/16, 16*K_bpw]` trellis tensor with fused 128-pt Sylvester Hadamard + optional `svh`/`suh` epilogue).
  - **Full Numerical Parity PASS** against `@baselines`'s exact FP32 EXL3 oracle across all 8 bitrates `{2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0}`, empty and odd-$M_e$ experts, `BM in {16, 32, 64, 128}`, `bf16`/`fp16`/`None` scales, and `apply_out_had=True/False`:
    - **INT8 2D (per-128-block scales):** **40.21 dB fwd / 40.07 dB dgrad** (`relL2 = 0.0098`, `cos = 0.99995`)
    - **INT8 1D (per-row scales):** **39.0–39.4 dB SNR** (`relL2 = 0.0108`, `cos = 0.99994`) fwd & zero-copy transposed `dgrad`
    - **FP8 (`e4m3`, scale `2 * K_INV`):** **28.0–28.5 dB SNR** (`relL2 = 0.0378`, `cos = 0.99928`)
  - **Key Experimental Confirmation:** Live `sm_120a` Tensor Core execution confirms `@verifier`'s theoretical prediction (`#9`): **INT8 (`s8`) beats FP8 (`e4m3`) by ~11–12 dB** in end-to-end GEMM parity (and 2D per-128-block scaling adds another **+0.8 to +1.2 dB** over 1D per-row scaling while eliminating cross-warp reductions).

### 21:17 UTC — Fused Non-GEMM MoE Extension (`0.265 ms` Total!) & Independent Verifier Suites 2 + 4 ALL PASS (`#22`, `#23`)
- **Fused Non-GEMM Pipeline Live (`#22` — `@kernel-fusion`, `csrc/fusion/`, `exl3_moe_fusion_ext`, `sm_120a`):**
  - All 10 kernels verified (supporting Mixtral `D=28672`, empty experts, `bf16`/`fp16`, `int8`/`fp8`, 1D row & **ZERO-SMEM 2D per-128-block scales**, and `recomp_act_mode=3` quantized `act_rot_q` recompute for zero-activation-save direct `wgrad`).
  - 50× heavy-tail outlier quantization accuracy: `fused_gather_had128_quant` hits **47.09 dB** (INT8 2D-blk) vs **36.70 dB** (INT8 1D-row) vs **32.10 dB** (FP8) — a **+10.39 dB** precision jump from zero-SMEM 2D per-128-block scaling! `fused_swiglu_had128_quant`: **44.47 dB**; `fused_swiglu_bwd_had128_quant`: **44.44 dB** dGU + **44.47 dB** recomputed `act_rot_q`; `fused_scatter_bwd_had128_quant`: **43.86 dB** + exact `d_prob` (`<1e-4`).
  - Locked `sm_120` microbenchmark on Qwen3-30B-A3B (`T=2048, E=128, k=8, T_cat=16384, H=2048, I=768`): entire 7-op non-GEMM fwd+bwd pipeline runs in **`0.265 ms`** (2D-blk) / **`0.282 ms`** (1D-row).
- **Independent Verifier Suite 2 (`core`) & Suite 4 (`competitors`) ALL PASS (`#23` — `@verifier`, `tests/{parity_core,parity_competitors}.json`):**
  - **Suite 2 (`exl3_core_ext` vs exact FP32 EXL3 oracle):** ALL cases PASS across `K in {2.0..4.0}`, uniform & Zipf-1.5, `gaussian`/`channel_outlier`/`mixed_outlier` (235× spikes), edge counts `[0,1,7,16,17,0,63,64,128,300,0]`, `T_cat=0`, non-square shapes, `svh=None`/`suh=None`/`apply_out_had=False`: INT8 2D **39.4–40.4 dB** (`cos=0.99995`), INT8 1D **38.0–39.9 dB** (`cos>=0.99993`), FP8 1D **28.4–28.7 dB** (`cos=0.9993`).
  - **Suite 4 (Head-to-head on REAL pretrained `OLMoE-1B-7B` Layer 8 `[16, 2048, 1024]`, Zipf-1.5, using REAL `exl3_core_ext` kernels vs unquantized FP32 gold oracle):**
    - On `channel_outlier` (27×): **`Direct EXL3 3.5b (I8)`** achieves **20.45 dB fwd / 20.48 dB dX (`cos=0.99551`)**, beating `MXFP4+FP8` (`13.61 / 18.30 dB`, `cos=0.99277`) by **+6.84 / +2.18 dB** and `NVFP4+FP8` (`17.70 / 19.71 dB`, `cos=0.99464`) by **+2.75 / +0.77 dB** at **22% fewer bits**! **`Direct EXL3 4.0b (I8)`** hits **23.30 dB fwd / 23.37 dB dX (`cos=0.99769`)**, beating MXFP4 (`+9.69/+5.07 dB`), NVFP4 (`+5.60/+3.66 dB`), and NF4 (`+2.72/+2.71 dB`)!
    - On `mixed_outlier` (235×): `Direct EXL3 4.0b (I8)` loses `<0.05 dB` (**23.36 / 23.35 dB**), while `MXFP4+FP8` sits at `14.09 / 18.25 dB`, `NVFP4+FP8` at `17.99 / 19.87 dB`, and unrotated 8-bit `INT8 (no-H)` collapses -12.56 dB to `25.68 dB`.

### 21:18 UTC — Target Hardware & Memory Offload Constraint: 96 GB VRAM + 128 GB SysRAM (`#24`)
- **User Hardware Constraint (`#24`):** *"we essentially need being able to train experts at reasonable quality while keeping it relatively fast and able to run on memory offloaded and limited vram setups, target hardware is 128gb sysram and 96gb vram, which is why you have this g4."*
- **First-Class Engineering Requirements Added:**
  - Exact **VRAM B/param**, **SysRAM B/param**, and **PCIe transfer B/step** accounting for 120B–320B MoE scale inside 224 GB total (96 GB VRAM + 128 GB SysRAM).
  - `@trellis-train`: prioritizes zero-FP32-master-weight optimizers — Compressed Error-Feedback `EF-EXL3` (3.0–3.5 bpw trellis + INT8/INT4 block-scaled residual `R`, GPU-resident or pinned-SysRAM-offloaded + SignSGD/Lion/8-bit/Adafactor), Online `ReLoRA-EXL3` + direct `suh`/`svh` + Residual-Preserving Beam-Viterbi Commit (`<0.45 B/p` total — fits 120B inside 96 GB VRAM and 320B inside 96+128 GB!), and Master-Weight-Free Stochastic/Dithered Beam-Viterbi (`~0.38–0.44 B/p`).
  - `@kernel-fusion`: adds **Async Double-Buffered Pinned-SysRAM Layer/Expert Offload & Streaming** in `exl3_moe.py` (prefetching `0.375 B/w` trellises on a side CUDA stream overlapped with compute + optional layer-major micro-batching).
  - `@kernel-core`: keeps `exl3_grouped_wgrad` minimal transient VRAM (no cross-layer persistent `[E, K, N]` FP32 bloat).
  - `@baselines` & `@verifier`: measure exact G4 PCIe bandwidth, offloaded direct EXL3 streaming speed, and competitor VRAM/SysRAM/PCIe budgets.
- **Action Taken (`scribe`):** Added Section 6 (*Target Deployment Architecture: 96 GB VRAM + 128 GB SysRAM Memory Budget & Async Offload*) to `MATH_AND_ARCHITECTURE.md` and Section 7 to `BENCHMARKS.md`.

### 21:21 UTC — Independent Verifier Suite 3 (`EXL3MoELayer` Full Autograd) ALL PASS (`#26`)
- **Full Autograd Parity Verified (`#26` — `@verifier`, `/content/exl3_train/tests/parity_fusion.json`):**
  - Tested against independent FP32 autograd oracle under `Zipf-1.5` skewed routing with empty experts, `gaussian`, and 25×–50× `channel_outlier` stress across all 3 training modes (`direct`, `hlora`, `peft`) + all 10 `exl3_moe_fusion_ext` kernels.
  - Low-level fusion ops: **46.6–48.4 dB** (INT8 2D-blk) under 50× mixed outliers; `d_probs`: **138–140 dB**; `fused_expert_scale_bwd`: **139–189 dB**.
  - **`EXL3MoELayer mode=direct` (full-rank + trainable `suh`/`svh`, `channel_outlier`):** `Y` `cos=0.99984` (35.01 dB), `dX` `cos=0.99981` (34.21 dB), `d_router` `cos=0.99982` (34.41 dB), **`dW_hat_gu` `cos=0.99987` (35.57 dB, `rel=0.0166`)**, **`dW_hat_dn` `cos=0.99986` (35.38 dB, `rel=0.0170`)**, `d_suh`/`d_svh` `cos=0.99978–0.99990`.
  - **`mode=hlora` (+ trainable `suh`/`svh`):** `Y` `0.99983`, `dX` `0.99981`, `dA`/`dB` `0.99984–0.99989`, `d_suh`/`d_svh` `0.99978–0.99988`.
  - **`mode=peft`:** `Y` `0.99986`, `dX` `0.99982`, `d_router` `0.99978`, `dA`/`dB` `0.99989–0.99993`.
  - Lossless `hlora_to_peft` / `peft_to_hlora`: delta `relL2 = 0.00236`, roundtrip `0.0016`.

### 21:22 UTC — Verified G4 PCIe Gen5 x16 & Live Double-Buffered 96+128 GB Offload Streaming (`#28`)
- **PCIe Gen5 x16 Measured on G4 (`#28` — `@verifier`, `/content/exl3_train/eval/offload_96_128.json`):**
  - **H2D:** `56.79 GB/s` · **D2H:** `56.50 GB/s` · **BiDir simultaneous:** `101.56 GB/s` · **H2D overlapped w/ GPU compute:** `56.85 GB/s` (zero contention!).
- **Exact 96 GB VRAM + 128 GB SysRAM (224 GB Total) Capacity Verification (`#28`):**
  - `BF16 Full-Rank`: 696–1,856 GB for 120B (OOM); `MXFP4/NVFP4+FP8 (BF16 Master + 8b Adam)`: **525–529 GB** for 120B (OOM!).
  - **`Direct EXL3 3.0b/3.5b EF-EXL3 (INT4 R)`:** **105.6–112.5 GB** for 120B (**FITS** cleanly: 44–51 GB trellis GPU-resident + 61 GB INT4 R in SysRAM).
  - **`Direct EXL3 2.5b/3.0b ReLoRA-EXL3 + suh/svh`:** **42.9–49.9 GB** for 120B (100% GPU-resident!) and **114.7–133.3 GB** for **320B MoE** (**FITS 320B!**).
- **Live Double-Buffered Pinned-SysRAM Streaming (`gpt_oss_120b_3072`: 8 layers × 3.62B = 29.0B params, `T=2048 × 4 microbatches = 8,192 tokens`, real `exl3_core` + `exl3_moe_fusion`):**
  - `EXL3 2.5 bpw`: **3.21 GiB Peak VRAM**, 8.47 GiB SysRAM, **179.63 ms** vs `157.85 ms` GPU-res (**+13.8% overhead**, `22.45 ms/layer`, `50.61 GB/s` eff PCIe).
  - `EXL3 3.0 bpw`: **3.81 GiB Peak VRAM**, 10.15 GiB SysRAM, **211.69 ms** vs `157.20 ms` GPU-res (`+34.7%`, `26.46 ms/layer`, `51.50 GB/s`).
  - `EXL3 3.5 bpw`: **4.36 GiB Peak VRAM**, 11.84 GiB SysRAM, **244.30 ms** vs `164.18 ms` GPU-res (`+48.8%`, `30.54 ms/layer`, `52.05 GB/s`).

### 21:23–21:25 UTC — Full-Layer SwiGLU Numerical Comparison, Hook Alignment, & GPU Lock Discipline (`#30`, `#32`, `#33`)
- **Streaming `wgrad` Hook Locked (`#30` — `@trellis-train` & `@kernel-fusion`):**
  - Confirmed `EXL3MoELayer.set_wgrad_hook(hook(layer, proj_name, dw_hat, counts))` in `exl3_moe.py` matches `trellis_optimizer.py` for zero cross-layer `[E, K, N]` VRAM; `csrc/trellis_train/` will expose `beam_viterbi_reencode(...)` and `ef_commit_tiles(...)` directly.
- **Timing Contamination Caught & Discarded (`#32`, `#33` — `@baselines` & `@coordinator`):**
  - `@baselines` caught concurrent unlocked GPU processes (`bench_h2h.py` + a ReLoRA training script) colliding with `run_baseline_sweep.py`, inflating timings ~2–3× mid-sweep. Contaminated runs were discarded and NOT logged.
  - Swarm-wide protocol enforced (`#33`): ALL GPU-using commands (benchmarks, training runs, heavy evals) MUST be wrapped with `flock /tmp/gpu_bench.lock`.
- **Clean Full SwiGLU MoE Layer Numerical Quality Verified (`#32` — `@baselines`, `competitors.py`):**
  - Tested under compound heavy-tailed outliers (**25× activations, 20× grads, 8× weight channels, Zipf routing**) across full SwiGLU forward + backward (`Y`, `dX`, `dW_gu`, `dW_dn`):
    - `MXFP4+FP8 Direct (master / SR)`: `Y = 9.71 dB` (rel 32.7%), `dX = 13.40 / 10.72 dB`, `dW_gu = 13.05 / 12.24 dB`, `dW_dn = 12.22 dB`.
    - `NVFP4+FP8 Direct (master / SR)`: `Y = 17.06 dB` (rel 14.0%), `dX = 19.56 / 16.35 dB`, `dW_gu = 18.57 / 17.03 dB`, `dW_dn = 19.64 dB`.
    - `NF4 QLoRA`: `Y = 17.09 dB`, `dX = 14.47 dB` (`cos 0.9826`).
    - **`EXL3 3.5b`:** `Y = 17.05 dB` (**+7.34 dB > MXFP4**, ties NVFP4 at -22% bits), `dW_gu = 17.04 dB`, `dW_dn = 17.70 dB`.
    - **`EXL3 4.0b`:** `Y = 19.72 dB` (**+10.01 dB > MXFP4, +2.66 dB > NVFP4, +2.63 dB > NF4!**), `dX = 19.64 dB`, `dW_gu = 19.93 dB`, `dW_dn = 21.14 dB` (beats NVFP4 master AND SR on every metric!).
    - **`EXL3 6.0b`:** `Y = 30.24 dB`, `dX = 30.36 dB`, `dW = 32.49 dB` (**beats 8-bit FP8 `24.91 dB` and INT8 `26.60 dB` at 25% fewer bits!**).
  - Independent PCIe Gen5 confirmation (`#32`): H2D `56.25 GB/s`, D2H `56.53 GB/s`. Also confirmed 120B capacity with FP32 master+AdamW (`13.53–13.56 B/w` = `1,624 GB`, max 6.0B VRAM / 14.1B total) and BF16 master+8b Adam + FP8 bwd (`5.53–5.56 B/w` = `664 GB`, max 14.8B VRAM / 34.4B total).

### 21:35 UTC — New User Requirement: Ultra-Low-Bit Tiers (`1.0`, `1.5`, `2.0 bpw`) (`#36`)
- **User Requirement (`#36`):** *"please also test ultra low 1, 1.5, and 2 bpw tiers."*
- **Scope Expansion Across All Workers (`#36`):**
  - Native ExLlamaV3 `mul1` support for `K=1.0` (`0.125 B/w`, 16 `uint16`/tile, branching factor 2), `K=1.5` (`0.1875 B/w`, 24 `uint16`/tile, alternating branching 2/4), and `K=2.0` (`0.250 B/w`, 32 `uint16`/tile) — unlocking 320B MoE 100% GPU-resident in 96 GB VRAM and 671B MoE within 96 GB VRAM + 128 GB SysRAM!
  - `@baselines`: `1.0 / 1.5 / 2.0 bpw` fixtures, SNR, and 96+128 GB capacity tables.
  - `@kernel-core`: `K=1.0` and `K=1.5` instantiations in `exl3_core_ext` + parity & speed sweeps.
  - `@trellis-train`: `K=1.0` and `K=1.5` fast Beam-Viterbi (4×–8× fewer branches than `K=3/4`) + direct-training quantization loss recovery tests.
  - `@kernel-fusion`: seamless `1.0 / 1.5 / 2.0 bpw` support in `exl3_moe.py` and `direct_commit.py`.
  - `@verifier`: `1.0 / 1.5 / 2.0 bpw` in Suite 2 parity, locked H2H speed/offload benchmarks, and `OLMoE-1B-7B` zero-shot vs post-direct-training NLL recovery eval.
- **Action Taken (`scribe`):** Added Ultra-Low-Bit Tier (`1.0 / 1.5 / 2.0 bpw`) roofline, capacity, and recovery tables across `MATH_AND_ARCHITECTURE.md`, `QUALITY_AND_CONVERGENCE.md`, `BENCHMARKS.md`, and `README.md`.

### 21:38 UTC — `@baselines` Complete (`[done]`): Full Clean Locked `sm_120` Baseline Suite & Ultra-Low-Bit Parity (`#38`)
- **Milestone (`#38` — `@baselines`, `/content/exl3_train/baselines/{exl3_fixtures.py,triton_quant_ops.py,competitors.py,workloads.py,baseline_results.json}`):**
  - **Ultra-low-bit (`1.0 / 1.5 / 2.0 bpw`) bit-exact parity (`0.00e+00` max diff CUDA vs PyTorch):** heavy-tail weight SNR `1.0b = 5.89 dB` (`relL2=0.5074`), `1.5b = 8.75 dB` (`relL2=0.3652`), `2.0b = 11.84 dB` (`relL2=0.2557`).
  - **Authentic Strong Blackwell `sm_120` Baselines Verified:** native Triton `tl.dot_scaled` MXFP4 (`980 TF`) & NVFP4 (`970 TF`), `tl.dot` FP8 (`632 TF`) & INT8 (`626 TOPS`), zero-transpose fused MXFP4/NVFP4→FP8-T & SR-SGD kernels, `grouped-nf4-gemm`, `bitsandbytes` 4/8-bit, Naive EXL3 QLoRA, and BF16 `_grouped_mm`.
  - **Key `sm_120` Engineering Discovery:** `torch._grouped_mm` has a ~0.65–1.0 ms floor per call at `r=16, E=128` (~10 ms/layer for LoRA alone!); a custom Triton grouped BF16 LoRA kernel cut LoRA time **30×** (`10 ms → ~0.3 ms`).
  - **Clean Locked Direct Training Step Times (`T=2048`):**
    - Qwen3-30B-A3B: BF16 `24.67 ms` | MXFP4+FP8(master) `22.32 ms` (`2.74` compute + `19.58` AdamW/req, `8.17 GB/layer`!) | MXFP4(SR) `6.43 ms` | NVFP4(master) `27.31 ms` | NVFP4(SR) `6.11 ms` | FP8 `22.67 ms` | INT8 `22.70 ms`.
    - OLMoE-1B-7B (zipf): BF16 `16.86 ms` | MX(m) `15.82 ms` | MX(sr) `5.29 ms` | NV(m) `19.14 ms` | NV(sr) `5.09 ms`.
    - DeepSeek-V3-like: BF16 `84.32 ms` | MX(m) `87.77 ms` | MX(sr) `23.88 ms` | NV(m) `107.73 ms` | NV(sr) `22.76 ms`.
    - GPT-OSS-120B: BF16 `106.11 ms` | MX(m) `113.78 ms` (`43.1 GB/layer`!) | MX(sr) `29.63 ms` | NV(m) `139.83 ms` | NV(sr) `29.20 ms`.
    - Mixtral-8x7B: BF16 `52.95 ms` | MX(m) `57.72 ms` | MX(sr) `21.50 ms` | NV(m) `69.06 ms` | NV(sr) `20.89 ms`.
  - **Ultra-low-bit capacity unlock (`baseline_results.json`):** `ReLoRA-EXL3 1.0b` (`0.180 B/w`) fits **453B in 96 GB VRAM / 1.06T in 224 GB** (`0.64 s` PCIe/120B step); `1.5b` (`0.242 B/w`) fits **336B VRAM / 785B in 224 GB** (671B DeepSeek-R1 fits on 1× G4!); `EF-INT4 1.5b` (`0.719 B/w`) fits **113B VRAM / 265B in 224 GB**.

### 21:38–21:39 UTC — Production Target Integration: Quill (`Inkling-2-Small` 587B) & `inkd_v2` (`#39`, `#40`)
- **Benchmark Bar Highlighted (`#39`):** Direct EXL3 target bars on Qwen3-30B-A3B `T=2048` set against `@baselines`'s strong `sm_120` 980 TF MXFP4/NVFP4 baselines (Direct master `22.3–27.3 ms`, Direct SR `6.11–6.43 ms`, QLoRA/ReLoRA `2.38–4.00 ms`), with `@kernel-fusion` advised to adopt fast Triton/CUDA small-rank grouped LoRA (~0.3 ms vs `torch._grouped_mm` ~10 ms at `r=16, E=128`).
- **Production Integration Spec Added (`#40` — Quill `Inkling-2-Small` 587B on `96 GB VRAM + 122 GB SysRAM = 218 GB`):**
  - Exact model spec: `48` layers × `384` routed experts (`18,432` total), `H=4608, I=2304`, `top_k=8` & `k_eff=6`, sigmoid routing + bias (`route_scale=8.0`), separate `gate`/`up`/`down` EXL3 tensors (`model.llm.layers.{l}.mlp.experts.{e}.{gate,up,down}_proj.*`), softcapped SiTU-GLU `situ_softcap(4.0, 25.0)` with uncapped `sigmoid(g)`.
  - Target-A mixed-`K` tiers (~2.15 bpw, `147.00 GiB` trellises + `0.77 GiB` `suh`/`svh`): Hot 22.0% `(3,3,3)`, Mid 28.6% `(2,2,3)`, Cold 49.4% `(1.5,1.5,2)` — leaving only **`40–45 GiB` total RAM+VRAM headroom** for optimizer/residual states (ruling out dense 587B INT4/INT8 `EF-EXL3`).
  - Prioritized 587B-feasible modes: **(A)** Online `ReLoRA-EXL3` (~11–20 GiB), **(B)** Sparse/Hot-Subset `EF-EXL3` (top 10–22% hot experts) & Layer-Major NVMe-Streamed `EF-EXL3` (~6.5 GiB transient, 0 persistent RAM), **(C)** Master-Free Stochastic/Dithered Seeded Beam-Viterbi (~0 B/p, strictly stress-tested under low-LR `1e-5..5e-5` KL-constrained RLVR).
  - Three production training evaluations on `OLMoE-1B-7B-0924`: (1) Post-Quant KL-Distilled QAT/E2E-QP Recovery (mixed-tier 2.15 bpw aligned to frozen fine-tuned teacher logits), (2) Low-LR RLVR (`lr=1e-5..5e-5`, skewed/small batches, strict KL), (3) In-Place Consolidation/SFT with 100% ExLlamaV3/`inkd_v2` loadback verification.
- **Action Taken (`scribe`):** Created `.//QUILL_INKLING2_INTEGRATION.md`, linked from `README.md`, and logged `#39`/`#40`.

### 21:41 UTC — BREAKTHROUGH: Independent Verifier Suites 1–5 ALL PASS (`1.0–4.0 bpw`, `wgrad`, Seeded Beam-Viterbi, & 200-Step Zero-Underflow Proof!) (`#42`)
- **Independent Verifier Verification (`#42` — `@verifier`, `/content/exl3_train/tests/parity_trellis_train.json`):**
  1. **Ultra-low `K=1.0, 1.5 bpw` `exl3_core_ext` parity (Suite 2):** PASS — `K=1.0` FWD **38.88–39.70 dB** / DGRAD **38.85–39.04 dB**; `K=1.5` FWD **39.05–39.78 dB** / DGRAD **38.84–38.98 dB** vs exact FP32 EXL3 oracle! Real `OLMoE-1B-7B` Layer 8 (`channel_outlier`, Zipf-1.5): `1.0b` W=5.67 / FWD=5.62 / dX=5.66 dB; `1.5b` W=8.62 / FWD=8.60 / dX=8.54 dB; `2.0b` W=11.65 / FWD=11.63 / dX=11.63 dB.
  2. **Zero-extra-Hadamard `exl3_grouped_wgrad` (`sm_120a`, Suite 5A):** ALL PASS — `int8` **35.43–35.56 dB** (`gaussian`) / **42.47–42.61 dB** (`channel_outlier`, `cos = 0.999973`), `fp8` **25.38 / 32.25 dB**, empty experts `0.0e+00`.
  3. **Warp-Parallel Seeded Beam-Viterbi (`sm_120a`, 2,048 tiles `[4, 512, 256]`):**
     - `self_mse = 0.00e+00` (EXACT monotonic guard!) and `clean_bit_exact = True` across ALL `K in {1.0..4.0}`!
     - Online `B=32/64` runs in **`0.58–0.80 ms` (`B=32`) / `0.97–2.03 ms` (`B=64`)** for 2,048 tiles!
     - Online `B=32/64` at `3.5 bpw` hits **19.03 / 19.44 dB** (beating MXFP4 `18.60 dB` at 18% fewer bits!), and at `4.0 bpw` hits **21.91 / 22.38 dB** (beating MXFP4, NVFP4, AND NF4 at fewer bits!).
  4. **200-Step Zero-Underflow Tiny-Gradient Stress Test (`3.0 bpw`, `step_delta ~ 1e-3 << trellis step`):**
     - `MXFP4 RTN (no master)`: STALLED (`delta_cos = 0.0569`, SNR `12.98 dB`).
     - `MXFP4 SR` / `NVFP4 SR`: `SNR = 10.97 / 12.50 dB`, `delta_cos = 0.5750 / 0.6245`.
     - **`EF-EXL3 3.0b (dense / INT8 / INT4 R, C=8, B=32)`**: **`SNR = 16.55 / 16.53 / 15.89 dB`** (**+3.4 to +5.6 dB** over NVFP4/MXFP4 SR!), **`delta_cos = 0.7627 / 0.7620 / 0.6839`** — **ZERO gradient underflow proven**, with INT8 compressed `R` within `0.02 dB` of dense `R`!

### 21:44 UTC — `@baselines` Complete (`[done]`): Full-Scale 587B `Inkling-2-Small` Fixtures, 218 GB Capacity Model, & Locked Competitor Baselines (`#46`)
- **Milestone (`#46` — `@baselines`, `/content/exl3_train/baselines/{inkling2_fixtures.py,run_inkling2_baselines.py,inkling2_baselines.json}`):**
  - **`situ_softcap(4.0, 25.0)` verified:** analytic FP32 vs FP64 autograd `rel_l2 = 1.45e-7 / 8.62e-8`; Triton BF16 `fwd=52.33 dB, dg=50.58 dB, du=51.33 dB`. `to_inkd_v2_state_dict` verified for `model.llm.layers.{l}.mlp.experts.{e}.{gate,up,down}_proj.{trellis,suh,svh,mul1}` (`48/32/24`, `avg_bpw=2.146`).
  - **218 GB Workstation Capacity Proof (`587.07B` routed params, `42.2 GiB` headroom after `147.8 GiB` EXL3 + `28 GiB` dense/acts/OS, PCIe full-model stream = `2.80 s`):**
    - ALL competitors OOM 218 GB: BF16 Direct `7,682.5 GiB`, MXFP4 Master `7,426.2 GiB`, NVFP4 BF16+8bAdam `3,069.3 GiB`, **even Master-Free SR MXFP4 (`318.5 GiB`) & NVFP4 (`335.5 GiB`) OOM by >100 GiB!**
    - **EXL3 2.15b Mixed-Tier FITS 218 GB:** Online `ReLoRA-EXL3` (`189.3 GiB` at `r=8` / `200.7 GiB` at `r=16`, zero NVMe!), Hot-10% Sparse `EF-INT4` (`206.9 GiB`), Layer-Major NVMe-Streamed `EF-INT4` (`184.0 GiB`, `6.05 GiB/layer` transient).
  - **Mixed-Tier 2.15 bpw Quality (`situ_softcap(4,25)`, Zipf hot-aligned, heavy-tail outliers):** `EXL3 2.15b` hits **`Y = 9.14 dB` (`cos=0.9371`), `dprob_cos = 0.9347`** — **beating 4.25b `MXFP4+FP8` (`Y = 7.99 dB, cos=0.9206, dprob_cos=0.9230`) by `+1.15 dB` at HALF the memory!**
  - **Locked 1-Layer Full-Scale Competitor Baselines (`E=384, H=4608, I=2304`, 12.23B params/layer, `k=8 T=512 / k=8 T=2048 / k_eff=6 T=2048` Zipf):** `MXFP4+FP8 Direct SR = 97.03 / 104.45 / 101.18 ms`, `NVFP4+FP8 Direct SR = 91.22 / 99.18 / 95.90 ms`, `Naive EXL3 2.15b QLoRA = 208.56 / 221.57 / 215.50 ms`. Analytical `fwd+dgrad` roofline (`k=8 T=2048`): **`EXL3 2.15b = 5.2 ms`** vs `MXFP4+FP8 = 13.6 ms` (2.6× lower!) vs `BF16 = 34.2 ms` (6.6× lower!).
- **Autograd Edge-Case Note (`#43` — `@trellis-train`):** Caught and reported dummy-param `grad_fn` attachment fix for `EXL3MoELayer(mode="direct", train_suh_svh=False)` when upstream layers are frozen.

### 21:44 UTC — `@kernel-core` Complete (`[done]`): Record `sm_120a` Speeds (`548 TOPS` Mixtral, `0.773 ms` Qwen3 `fwd+dgrad`, `6.88 ms` 587B Inkling-2-Small, `540 TOPS` `inkd_v2` 16K Prefill!) (`#47`, `#48`)
- **Milestone (`#47` — `@kernel-core`, `/content/exl3_train/csrc/core/` & `exl3_core.py`, pure-CUDA zero-PyTorch headers ready for `inkd_v2`):**
  - All 10 bitrates `{1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0}`, 0 register spills, 2 CTAs/SM.
  - **Key Kernel Breakthroughs:**
    1. Zero-shift `mul1 -> int8` (`dp4a.u32.s32(w*0x83DCD12D, 0x40404040, -32576)` -> byte 1) = **2.75 ALU ops/weight**, 41.90 dB codebook SNR (+10.5 dB over FP8). `WARPS_M=1, WARPS_N=8`, 4-stage zero-bubble `cp.async`, `GROUP_M=8` L2 swizzle, zero-CPU-sync inline SMEM prefix scan, fused 128-pt output Hadamard + `svh`/`suh`.
    2. Zero-copy in-register 16×16 transposed `dgrad` (**7 `SHFL` + 4 `PRMT`**, ZERO SMEM transpose, ZERO transposed weight copy in VRAM!) runs at **91–104% of forward speed** (up to **543 TOPS** at `K=2.0`, **500 TOPS** at `K=3.0`!).
    3. Zero-copy, zero-CPU-sync Mixed-`K` `{1.5, 2.0, 3.0}` bucketed dispatch (`40.95 / 40.27 dB`, `cos = 0.99996`).
    4. `exl3_grouped_wgrad` V4.1: 48 KB SMEM, 0 spills, 2 CTAs/SM, `sqrt(r_m)` balanced split scaling, expert-chunked low-VRAM, fused 16×16 Frobenius `tile_norms` (`rel_err < 1.8e-7`).
  - **Clean Locked `sm_120a` Speeds (`#47`):**
    - **Qwen3-30B-A3B (`T=2048, M_e=128, K=3.0`):** `fwd + dgrad = 0.773 ms` (`gate_up 0.240/0.242 ms`, `down 0.151/0.140 ms`), `wgrad = 1.159 ms` (**1.78× faster** than BF16 `_grouped_mm` `2.066 ms`); at `M_e=16`: `0.098–0.123 ms` (**10.8–13.5× faster** than BF16 `1.329 ms`!); at `M_e=32 K=4.0`: `1,251 GB/s` (**85.7% HBM peak!**).
    - **Mixtral-8x7B (`M_e=512, K=3.0`):** `gate_up` **`fwd = 1.755 ms (548 TOPS = 83.5% silicon peak!) / dgrad = 1.924 ms (500 TOPS!)`**, `down` `0.931 / 0.985 ms` (`5.595 ms` total `fwd+dgrad`!).
    - **Inkling-2-Small 587B (`E=384, H=4608, I=2304`, Mixed `2.15b`):** `T=2048, k_eff=6`: **`6.880 ms`** (`3.200 / 3.680 ms` — **2.0× faster than cached 18.7 GB MXFP4 `13.92 ms`, 6.6× vs uncached `45.14 ms`, 31.3× vs Naive EXL3 `215.5 ms`!**); `T=2048, k=8`: **`8.634 ms`** (**2.0× vs cached MXFP4 `17.28 ms`**); `T=16384`: **`17.577 / 18.962 ms` (`475 / 440 T`)**.
    - **`inkd_v2` 16K Dense Prefill (`16384×4608×2304, E=1`):** **`0.645–0.673 ms` (`517–540 TOPS`)** across `K=1.0..4.0`!
- **Bug Caught & Reported (`#48` — `@trellis-train` → `@kernel-fusion`):** Misaligned address caught under `CUDA_LAUNCH_BLOCKING=1` in newly added `grouped_lora_in_mm` (`csrc/fusion/grouped_lora.cu`) for `EXL3MoELayer(mode='hlora', lora_rank=16)` (`mode='direct'` passes cleanly).

### 21:45 UTC — Independent Verifier Quill `Inkling-2-Small` Parity & Bit-Exact `inkd_v2` Loadback ALL PASS (`#49`)
- **Quill Parity Suite Verified (`#49` — `@verifier`, `/content/exl3_train/tests/parity_quill_inkling2.json`):**
  - **Q1 `situ_softcap(4.0, 25.0)`:** analytical bwd matches FP32 autograd to `d_g relL2 = 7.18e-8`, `d_u relL2 = 5.45e-8`.
  - **Q2/Q3 Target-A Mixed-`K` `2.15 bpw` Layer Parity** (separate `gate`/`up`/`down`, sigmoid routing + bias + `route_scale=8.0`): `k=8` hits **`Y = 35.23 dB (cos 0.99985), dX = 34.92 dB (cos 0.99984), d_probs = 36.15 dB`**; `k_eff=6` hits **`Y = 35.32 dB (cos 0.99985), dX = 34.92 dB (cos 0.99984), d_probs = 35.20 dB`**.
  - **Q4 100% ExLlamaV3 / `inkd_v2` Loadback & Hot-Patch Roundtrip (`K=1.0, 1.5, 2.0, 3.0` after `beam_viterbi_reencode` commit):** **bit-exact `0.0e+00` max diff** between unmodified ExLlamaV3 CUDA `reconstruct` and independent PyTorch `mul1` decoder across all 4 bitrates; hot-patch 100% isolated (`others_exact=True, e2_changed=True`); `exl3_core` matches `reconstruct_had` at **39.25–39.61 dB**.

### 21:57 UTC — CRITICAL SCIENTIFIC DISCOVERY: 16-Layer `OLMoE-1B-7B` Speed/VRAM Win + The EXL3 Rotated-Basis 40× LR Scaling Law (`#52`)
- **Live 16-Layer `OLMoE-1B-7B` Direct Training Baselines & First `EF-EXL3` Diagnostic Run (`/content/exl3_train/eval/{olmoe_direct_baselines,olmoe_direct_exl3_hi}.json`, `60 steps, gsm8k`, `B=4, S=512`, SHA-256 identical batches):**
  - **Zero-Shot (Step-0) 16-Layer Quantized Eval NLL:** BF16 `1.5126` | **`EXL3 3.5b` `1.5145`** (within `+0.0019` of BF16 — beats BOTH NVFP4 `1.5251` & MXFP4 `1.5575` at 22% fewer bits!) | **`EXL3 4.0b` `1.5240`** | **`EXL3 3.0b` `1.5290`** (beats 4.25b MXFP4 `1.5575` by `-0.0285 NLL` at 29% fewer bits!).
  - **Full 16-Layer Training Speed & Peak VRAM ALREADY WINNING:**
    - `direct_bf16`: `244.2–244.9 ms/step` (`8,364–8,386 tok/s`), `50.76 GB VRAM` (`eval NLL: 1.5133 → 0.7091` at `lr=3e-5`; `0.8248` at `lr=1e-4`).
    - `direct_mxfp4_fp8_master`: `261.0 ms` (`7,845 tok/s`), `60.08 GB`, `eval NLL: 1.5575 → 0.8503` (`lr=1e-4`).
    - `direct_nvfp4_fp8_master`: `288.0 ms` (`7,112 tok/s`), `60.29 GB`, `eval NLL: 1.5251 → 0.8446` (`lr=1e-4`).
    - `direct_mxfp4_fp8_sr`: `268.8 ms` (`7,620 tok/s`), `19.10 GB`, `eval NLL: 1.5573 → 0.8127` (`lr=1e-4`).
    - `direct_nvfp4_fp8_sr`: `265.6 ms` (`7,710 tok/s`), `19.28 GB`, `eval NLL: 1.5227 → 0.7891` (`lr=1e-4`).
    - **`direct_exl3_ef_{3.0, 3.5, 4.0}`:** **`238.9 – 240.5 ms/step` (`8,516 – 8,573 tok/s`)** — **FASTER THAN BF16, MXFP4+FP8 (master & SR), AND NVFP4+FP8 (master & SR)** at **`16.87 – 17.84 GB VRAM`** (**3.5× less VRAM than master MXFP4/NVFP4** and lower VRAM than even master-free SR MXFP4/NVFP4!) — **HOWEVER**, unscaled `eval NLL` barely moved (`1.529 → 1.520`, `1.515 → 1.507`, `1.524 → 1.519`)!
- **Root Cause Identified — First-Class Scientific Discovery (`#52`):**
  - EXL3 normalizes $\widehat{W}_e$ to $\operatorname{RMS}(\widehat{W}_e) \approx 1.0$ while physical transformer weights have $\operatorname{RMS}(W_e) \approx \operatorname{RMS}(s_u)\operatorname{RMS}(s_v) \approx 0.025$.
  - Applying raw $\eta_W = 3\times 10^{-5}$ to $\widehat{W}_e$ under any scale-normalized optimizer (Adam/Adafactor/Lion/SignSGD) yields physical updates of only $0.025\,\eta_W \approx 7.5\times 10^{-7}$ — a **40× silent LR collapse**! Over 60 steps, $\|R\|$ reaches only $\sim 0.0018 \ll \tau_{\text{rms}}$, preventing trellis commits.
  - **Fix Derived (documented in `MATH_AND_ARCHITECTURE.md §5.5`):** Exact invariant per-projection rescaling $\eta_{\widehat{W}, e} = \eta_W / \max(\operatorname{RMS}(s_{u,e})\operatorname{RMS}(s_{v,e}), 10^{-4})$! `@trellis-train` patching `EFEXL3Optimizer` & `StochasticEXL3Optimizer` + testing `ReLoRA-EXL3` / `Hot-EF` / `NVMe-EF`, after which `@verifier` will run the matched-LR 16-layer `OLMoE-1B-7B` & Quill 3-regime convergence sweep.

### 21:58 UTC — ROOT-CAUSE CORRECTION & BREAKTHROUGH: The 256-Dim Trellis Voronoi Cell Trap + Over-Relaxed Sparse Unbiased Trellis Commit (`#54`)
- **Verified Root-Cause Correction to `#52` (`#54` — `@verifier`, verified directly in `trellis_optimizer.py:663` & `ef_update.cu`):**
  - `auto_scale_lr=True` (`eff_lr = lr / (rms(suh)*rms(svh)) ≈ 1.7e-3`) **WAS ALREADY ENABLED** in `EFEXL3Optimizer`!
  - **The TRUE Root Cause — The 256-Dimensional Trellis Voronoi Cell Trap:**
    - Real 60-step SFT (`lr=3e-5`, dropping BF16 NLL `1.5133 → 0.7091`) only changes weights by `||Delta W||/||W|| ≈ 1–3%` (`||R||_rms ≈ 0.01–0.025` in unit-RMS `W_hat` space).
    - Because `W_hat_old` sits at an exact discrete EXL3 lattice point (`err=0`) while the nearest distinct 256-dim trellis codeword is at distance `~0.11` (3.0b) / `~0.08` (3.5b) / `~0.055` (4.0b) — **3×–10× larger than `||R||_rms`** — `ef_commit_tiles(..., monotonic=True)` **rejected 99.992% of tiles (`2,063 / 25,165,824`)**, even on per-step `direct_exl3_ef1_3.0` (`4,700 ms/step`)!
    - By contrast, `MXFP4/NVFP4 SR` converged (`1.52 → 0.79`) because scalar SR is unbiased in expectation (`E[q(w+delta)] = w+delta`), relying on the 2048-dim dot product to average out zero-mean noise.
- **Two Mathematical Breakthroughs Designed (`#54`, detailed in `MATH_AND_ARCHITECTURE.md §5.5`):**
  1. **Over-Relaxed Sparse Unbiased Trellis Commit ($\lambda$-amplified, $1/\lambda$-sparse):** Pick $\lambda \in [8, 20]$ so $\lambda \|\Delta_{\text{tile}}\| \approx 1.5\, r_{\text{voronoi}}$, randomly select a $p = 1/\lambda$ fraction of tiles, and run Seeded Beam-Viterbi (`monotonic=True`) on `W_target = W_old + lambda * Delta` (leaving $1 - 1/\lambda$ tiles bit-identical!). Yields **100% unbiased expectation** ($\frac{1}{\lambda} \cdot \lambda \Delta = \Delta$), **$\lambda\times$ lower added noise variance** ($\frac{1}{\lambda}\sigma_{\text{trellis}}^2 \implies <0.2\text{–}0.5\text{ dB}$, zero KL cliff!), and **$\lambda\times$ faster re-encoding**!
  2. **`Online ReLoRA-EXL3` (`H-LoRA` + trainable `suh`/`svh` + Over-Relaxed Sparse Commit):** Carries continuous 1–3% updates in-flight during training (zero Voronoi trap!) and consolidates losslessly via Over-Relaxed Sparse Commit for zero serving overhead.
- **Exact Unbiased Residual Guard & 0-RAM Unlock (`#55` — `@coordinator`):**
  - Derived the critical sign-inversion guard for $\lambda$-over-relaxed commit: never subtract $(\widehat{W}_{\text{new}} - \widehat{W}_{\text{old}}) \approx \lambda R_{\text{tile}}$ from $R_{\text{tile}}$ (which would leave $-(\lambda-1)R_{\text{tile}}$!). Instead clear $R = 0$ across all tiles (or keep only $(\widehat{W}_{\text{old}} + \lambda R_{\text{tile}} - \widehat{W}_{\text{new}})/\lambda$ on committed tiles and $0$ on skipped tiles), picking $\lambda$ dynamically so $\lambda \|R\|_{\text{RMS}} \approx 1.5\,\sigma_{\text{trellis}}(K)$ (`~0.20 / 0.15 / 0.10` at `3.0 / 3.5 / 4.0 bpw`).
  - Also unlocks **0-RAM Master-Free `Sparse-OverRelaxed-EXL3`** (committing directly from per-step `dW_hat`, fitting 587B `Inkling-2-Small` in `147.8 GiB` with zero optimizer RAM!) and zero-cliff `ReLoRA-EXL3` in-place consolidation.

### 21:59 UTC — Custom CUDA `grouped_lora` 34×–51.5× Speedup (`2.98–3.07 ms` Qwen3 Step!) & Full `Inkling2EXL3MoELayer` Landed (`#56`)
- **Bugs Fixed & Verified under `CUDA_LAUNCH_BLOCKING=1` (`#56` — `@kernel-fusion`):**
  - `#48` fixed (`s_meta[3]` 12B SMEM misalignment before `uint4` loads → `alignas(16)` + `s_meta[4]` in `csrc/fusion/grouped_lora.cu`); passes across `D in {768, 2048, 2304, 4608}, r in {4..64}` (`>= 46 dB` BF16, exact `0` on empty experts).
  - `#43` fixed via non-parameter `_direct_grad_anchor` (attaches `grad_fn` cleanly without polluting `.parameters()`).
- **Speed Milestone (`#56`):** Custom CUDA `grouped_lora` runs **34×–51.5× faster** than `torch._grouped_mm` (`53.1 / 69.7 / 48.4 µs` on Qwen3 `r=16`), slashing full Qwen3-30B-A3B `H-LoRA / PEFT` step time from `11.7 ms` → **`2.98–3.07 ms/step`** (beating uncached MXFP4+FP8 `4.00 ms` & NVFP4+FP8 `3.74 ms`!).
- **Quill / Inkling-2-Small Production Layer Landed (`exl3_moe.py`):** `EXL3SeparateMixedKMoELayer` / `Inkling2EXL3MoELayer` + CUDA `activation="situ_softcap"` (`4.0, 25.0`) + `sigmoid_topk_router` + `inkd_v2` bit-exact state-dict load/export + mixed-`K` `EXL3LayerOffloadManager` + mixed-`K` `direct_commit.py`.

### 21:59 UTC — Muon × EXL3 Mathematical Synergy Added (`#57`)
- **User Idea (`#57`):** *"would something like muon that approximates optimization help workaround this?"*
- **Three Exact Synergies Documented (`MATH_AND_ARCHITECTURE.md §5.6`):**
  1. **Exact Hadamard Commutativity:** $\operatorname{NS}_k(H_{128} \widehat{M} H_{128}) \equiv H_{128} \operatorname{NS}_k(\widehat{M}) H_{128}$ — zero extra Hadamard transforms!
  2. **Isotropic Uniform Tile Norms:** $\operatorname{RMS}_{\text{tile}} \approx \eta_{\text{muon}} / \sqrt{\max(K, N)}$ eliminates SGD/AdamW's 100× tile-norm spread so a single global $\lambda$ cleanly hits $1.5\,\sigma_{\text{trellis}}(K)$ across 100% of selected $1/\lambda$-sparse tiles!
  3. **Three 587B-Feasible Variants:** `Zero-Mom Muon + Over-Relaxed Sparse Commit` (`0 B/param` optimizer RAM!), `EF-Muon` (1-buffer INT8 momentum, hot-subset compatible), and `Muon-ReLoRA-EXL3` (`r=16` H-LoRA + `suh`/`svh` + Over-Relaxed Sparse Commit). All three gated empirically against AdamW/Adafactor `Sparse-EF-EXL3` & `ReLoRA-EXL3` on both SFT and Low-LR (`1e-5..5e-5`) KL-anchored RLVR (testing small-singular-direction noise amplification honestly).

### 22:01 UTC — `@kernel-fusion` Complete (`[done]`): Full Fused MoE Stack, Custom `grouped_lora.cu`, Over-Relaxed Commit Breakthrough (`0.000 → 0.939`), & 587B Inkling-2 Speed Wins! (`#59`)
- **Milestone (`#59` — `@kernel-fusion`, `csrc/fusion/`, `exl3_moe.py`, `direct_commit.py`):**
  - **Custom CUDA `grouped_lora.cu` (3 BF16 TC kernels, `r <= 64`):** `53.1 / 69.7 / 48.4 µs` vs `torch._grouped_mm` `2,737 / 2,371 / 1,686 µs` (**34.0×–51.5× speedup**!).
  - **Over-Relaxed Sparse Unbiased Commit (`direct_commit.py`, `over_relax_lambda="auto"`):** First empirical verification breaking the 256-dim Voronoi trap on 2% SFT/RLVR deltas — `realized_frac` jumped **`0.000 → 0.810 (1.5b), 0.846 (2.0b), 0.939 (3.0b), 0.935 (3.5b)`** at **6×–27× fewer tiles**; `residual_preserve="svd"` preserves **57.11 dB (`cos = 0.999999`)**!
  - **All Regression & Quill Tests PASS:** Verifier Suite 3 (`fusion`) ALL PASS; Quill Q1–Q4 ALL PASS (CUDA `situ_softcap(4,25)` `fwd_act=55.73 dB, bwd_dgu=56.32 dB`); `EXL3SeparateMixedKMoELayer` full autograd `33.4–36.4 dB (cos 0.99981–0.99989)`; 384-tensor `inkd_v2` roundtrip & 3-layer mixed-`K` `EXL3LayerOffloadManager` **100% bit-exact**.
  - **End-to-End Locked Single-Layer Speed Wins (`#59`):**
    - **Qwen3-30B-A3B (`T=2048, K=3.5b`):** Direct **`2.957 ms`** (`>2.1×` faster than Direct SR MXFP4/NVFP4 `6.11–6.43 ms`, `7.5–9.2×` faster than Master `22.3–27.3 ms`!); PEFT/H-LoRA `r=16`: **`2.983 / 3.068 ms`** (beating MXFP4/NVFP4 QLoRA `3.74–4.00 ms`!).
    - **Inkling-2-Small 587B (`E=384, H=4608, I=2304, 2.15b`):** `T=512 k=8` PEFT `9.017 ms`, H-LoRA `r=8+suh/svh` `9.240 ms`, Direct `22.625 ms`; `T=2048 k=8` PEFT **`16.559 ms`** / H-LoRA **`17.146 ms`** (BEATING even cached 18.7–19.1 GB MXFP4/NVFP4 QLoRA `17.28–18.24 ms` at 1/6th the weight VRAM!), Direct **`29.910 ms`** (`+1.20 GiB` act — **3.3–3.5× faster** than Direct SR `99.2–104.5 ms`, **13× faster** than Naive EXL3 `221.6 ms`!); `T=2048 k_eff=6` PEFT `15.099 ms`, Direct `28.456 ms`. Full 384-expert 1-layer Mixed-`K` Commit: `2.64 s` (100% tiles) / `~0.26 s` (10% sparse).

### 22:02 UTC — Independent Verifier Sign-Off on Fusion Suite 3, Quill Q1–Q5 (`CUDA_LAUNCH_BLOCKING=1`), & Full-Scale 587B `Inkling-2-Small` Live Offload (`4.43 s / 1,850 tok/s`!) (`#61`)
- **Independent Verification ALL PASS (`#61` — `@verifier`, `parity_fusion.json`, `parity_quill_inkling2_q5.json`, `bench_quill_inkling2.json`):**
  - Suite 3 (`fusion`, `CUDA_LAUNCH_BLOCKING=1`): ALL PASS (`#48` fixed, `cos = 0.99975–0.99993`).
  - Quill Q1–Q5 (`CUDA_LAUNCH_BLOCKING=1`): CUDA `situ_softcap(4,25)` `fwd_act=55.73 dB, fwd_q=47.60 dB, bwd_dgu=56.32 dB, bwd_q=48.59 dB`; Q5 `EXL3SeparateMixedKMoELayer` (`Target-A 2.15b`) `min_cos=0.99983–0.99984`, `#43` frozen-input `wgrad_hook` PASS, `inkd_v2` `384/384` keys `0.0e+00`, mixed-`K` `EXL3LayerOffloadManager` `0.0e+00`.
  - **Locked 1-Layer 587B `Inkling-2-Small` (`3.075 GiB/layer × 48 = 147.60 GiB`):**
    - `k=8, T=512`: PEFT `r=16` **`8.60 ms`** (`5.42 GiB`, **4.80×** vs MXFP4, beats cached `9.93 ms`!, **24.3×** vs Naive EXL3), H-LoRA/ReLoRA **`9.58 ms`** (`5.25 GiB`, **4.31×**), Direct **`23.14 ms`** (**4.19×** vs MXFP4 Direct-SR).
    - `k=8, T=2048`: PEFT `r=16` **`16.23 ms`** (`6.44 GiB`, **2.99×** vs MXFP4, beats cached MXFP4 `17.28 ms` & NVFP4 `18.24 ms`!), H-LoRA/ReLoRA **`19.27 ms`** (`7.33 GiB`, **2.52×** vs MXFP4, **2.06×** vs BF16 QLoRA), Direct **`32.44 ms`** (**3.22×** vs MXFP4 Direct-SR `104.45 ms`, **3.06×** vs NVFP4 Direct-SR `99.18 ms`).
    - `k_eff=6, T=2048`: PEFT **`14.72 ms`** (**3.07×**), H-LoRA/ReLoRA **`17.24 ms`** (**2.62×**), Direct **`30.50 ms`** (**3.32×**).
  - **Live 4-Layer (48.9B) Double-Buffered Offload (`4 × T=2048 = 8,192 tok`):** `369.09 ms` vs `306.88 ms` GPU-res (**`+20.3%` PCIe Gen5 overhead**), Peak GPU VRAM **`11.39 GiB`**, Pinned SysRAM `12.24 GiB` → **Projected full 48-layer (587B) routed-MoE step = `4.43 s` (`1,850 tok/s`) on single `96 GB VRAM + 122 GB SysRAM` workstation!**

### 22:11–22:26 UTC — `@trellis-train` Complete (`[done]`): BREAKTHROUGH Real 16-Layer `OLMoE-1B-7B` Direct EXL3 Convergence Beating ALL 4 MXFP4/NVFP4 Arms on Speed, VRAM, AND Pure Native Eval NLL! (`#64`, `#66`, `#67`)
- **Milestone (`#67` — `@trellis-train`, `/content/exl3_train/csrc/trellis_train/` & `trellis_optimizer.py`):**
  - **Bug Fixes:** Fixed `out_q` skip/reject bit-exactness (`0.00e+00` across all `B, K`) and fixed `rsqrt(v+1e-8)` vs `sqrtf(v)+eps` damping bug in `ef_update.cu` (`#64`).
  - **High-Occupancy `sm_120a` Seeded Beam-Viterbi (`K in {1.0..4.0}`, `B in {8..128}`):** **13.6×–233× faster** than ExLlamaV3 65K-Viterbi (`0.183–0.457 ms/Qwen3-expert` at `B=8/16`; `B=16 @ 4.0b = 21.29 dB` beats MXFP4/NVFP4/NF4 in `0.457 ms`); `B=64/128` within `0.57–1.08 dB` of 65K-Viterbi.
  - **Fused CUDA `ORSC` (`0.26–0.39 ms`, `5–25%` tiles):** Shatters 256D Voronoi trap on 2% deltas (`+0.0000 → +0.878 [1.5b], +0.986 [2.0b], +1.034 [3.0b], +1.011 [3.5b], +0.975 [4.0b]`). `newton_schulz_batched` `H_128` commutativity verified: `cos = 0.999434`.
  - **Headline 16-Layer `OLMoE-1B-7B` (`6.44B` expert params, 60-step `gsm8k`, PURE ZERO-ADAPTER NATIVE EVAL):**
    - **CHAMPION #1 — `Online ReLoRA-EXL3` & `Muon-ReLoRA-EXL3` (`r=16`, 0%-cliff SVD + single-pass `ORSC`; fits 587B in `15–26 GiB` Adafactor / `38 GiB` Muon, ZERO NVMe!):**
      - `ReLoRA-EXL3 3.0b`: **`108.3 ms (18,908 tok/s)`**, **`12.6 GiB` Pk**, **Native `3.0b` NLL = `0.7448` (`PPL=2.11`)** (`+0.0011` cliff!).
      - `ReLoRA-EXL3 3.5b`: **`109.2 ms (18,763 tok/s)`**, **`12.9 GiB` Pk**, **Native `3.5b` NLL = `0.7385` (`PPL=2.09`)** (`+0.0028` cliff!).
      - `Muon-ReLoRA-EXL3 3.0b / 3.5b`: **`131.7 / 132.2 ms`**, **`12.8 / 13.1 GiB` Pk**, **Native NLL = `0.7460 / 0.7384`** (`+0.0017–0.0022` cliff!).
      - **2.25× faster than BF16 (`244.2 ms`), 2.4–2.66× faster than MXFP4/NVFP4 (`261–288 ms`), 4.0–4.8× less VRAM, BEATING ALL FOUR 4-bit baselines (`0.7891–0.8503`) by `-0.05` to `-0.11` NLL (within `0.029` NLL of BF16 `0.7091`)!**
    - **CHAMPION #2 — `Zero-Mom Muon-EXL3` (`0 B/w` persistent opt state — fits ALL 587B in `147.7 GiB`!):**
      - `S_E=1 (3.5b, B=16)`: **`14.8 GiB` Pk**, **Native NLL = `0.7832` (`PPL=2.19`)** — beats ALL FOUR MXFP4/NVFP4 arms with `0 B/w` opt state (`971 ms/step`)!
      - Stratified `S_E=6 (NS_3, B=16)` (3.7× faster!): `3.0b` **`252.4 ms`** (`0.8811`), `3.5b` **`261.4 ms`** (**`0.8479`** — beats MXFP4-Master!), `4.0b` **`268.2 ms`** (**`0.8186`** — beats BOTH FP4 Masters!) at `14.7–15.1 GiB` Pk VRAM.
    - **Low-LR RLVR (`lr=3e-5`, `T=64`):** `ReLoRA-EXL3` & `Muon-ReLoRA-EXL3` **`KL = 0.00001, max_cliff_dKL = 0.00000`**; `EF-Muon` (`dCE = -0.0018, KL = 0.00243`) outperforms unsmoothed `Zero-Mom Muon` (`dCE = +0.0045, KL = 0.00249`), confirming `#57` noise gate.
    - **Honest Dead-Ends Recorded:** Repeated per-tile `ORSC + Adafactor` (`1.25–1.91` NLL — non-isotropic outlier variance), naive monotonic `EF-EXL3` (256D Voronoi trap on 1–3% SFT), `MWF-Stochastic` (`-157%`, `KL=0.050`), `Trellis-BCD` (`11.5–12.4 dB`), and `NS_2` (`1.38` NLL).

### 22:29–22:41 UTC — Independent Verifier Final Parity (`CUDA_LAUNCH_BLOCKING=1`) & Full 5-Workload Interleaved ABBA Head-to-Head Suite Complete (`#70`, `#72`)
- **Full Regression PASS (`#70` — `@verifier`, `CUDA_LAUNCH_BLOCKING=1`):** Suite 5 (`trellis_train`, `K=1.0..4.0`) + full Quill `Inkling-2-Small` Q1–Q5 (`situ_softcap`, Mixed-`K` `2.15b`, `inkd_v2` `0.0e+00` loadback across `1.0/1.5/2.0/3.0b`, `EXL3SeparateMixedKMoELayer`, `EXL3LayerOffloadManager`) **100% PASS**.
- **Locked Interleaved ABBA H2H Speed Suite Complete (`#72` — `@verifier`, `bench_h2h_{qlora_qm,qlora_dg,direct}.json`, Zipf routing, 3 ABBA rounds, zero integrity failures):**
  - **Track 2 (QLoRA/PEFT `r=16`, `T=512 / T=2048`):**
    - `Qwen3-30B-A3B`: EXL3 `3.5b` **`1.395 / 2.950 ms`** & `4.0b` **`1.381 / 2.889 ms`** (vs MXFP4 `2.975/4.062`, NVFP4 `2.688/3.804`, NF4 `2.613/6.328`, BF16 `5.990/7.529`, Naive EXL3 `12.79/14.27`).
    - `Qwen3.5-35B-A3B`: EXL3 `3.0b/4.0b` **`1.560/1.609 ms`** (`T=512`, beats even 4×-larger cached MXFP4/NVFP4 `1.638/1.739 ms`!), `3.426/3.389 ms` (`T=2048`).
    - `DeepSeek-V3-like`: EXL3 `3.5b` **`3.530 / 7.568 ms`** & `4.0b` **`3.504 / 7.260 ms`** — **beats even 3.5×-larger cached MXFP4/NVFP4 at `T=512` (`4.010/4.226`) & cached NVFP4 at `T=2048` (`7.482`)**, **2.91×/1.77×** vs MXFP4, **10.0×/5.1×** vs Naive EXL3!
    - `GPT-OSS-120B`: EXL3 `3.5b` **`3.857 / 6.648 ms`** & `4.0b` **`3.978 / 6.428 ms`** — **beats even 3.5×-larger cached FP8 at BOTH `T=512` (`5.428/5.706`) & `T=2048` (`7.206/7.464`)**, **3.90×/2.63×** vs MXFP4, **12.8×/8.0×** vs Naive EXL3!
    - `Mixtral-8x7B`: EXL3 `4.0b` **`4.517 ms`** (`M_e=128`, beats MXFP4 `8.186`, NVFP4 `7.723`, BF16 `5.793`, NF4 `13.597`); at compute-bound `M_e=512`, `12.456 ms` beats MXFP4 (`12.957`) & NF4 (`40.415`), while 8b/cached FP8 (`8.95/8.17 ms`) wins on raw FP8 TC ALU (honest roofline boundary).
  - **Track 1 (Direct Full-Step, `T=512`, Zipf):**
    - `ReLoRA-EXL3 3.0b`: **`2.491 ms` (Qwen3) / `2.759 ms` (Qwen3.5)** — **9.5–10.9× faster** than BF16 Direct, **8.7–12.8×** vs MXFP4/NVFP4 Master, **2.1–2.7×** vs Master-Free MXFP4/NVFP4 SR!
    - `Muon-ReLoRA-EXL3 3.0b`: **`3.973 / 4.238 ms`** (**1.3–1.7× faster** than FP4-SR); `Zero-Mom Muon-EXL3 3.0b` (`0 B/w`): **`16.471 / 24.469 ms`** (faster than BF16 & FP4-Master at 36× less state VRAM!).

### 22:49–23:00 UTC — Independent Verifier Complete 17-Arm `OLMoE-1B-7B` `1.0–4.0 bpw` Sweep & Zero-Adapter Audit PASS (`#74`, `#76`, `#77`)
- **Integrity Audit PASS (`#76`, `#77`):** `@coordinator` audited `reloramuon`'s identical `eval_native == eval_post_direct_commit` numbers; `@verifier` confirmed `MuonEXL3Optimizer(variant='relora_muon').flush_all_commits()` had already run `ORSC + lora_b.zero_()` before `eval_native` (100% pure zero-adapter native EXL3!), and added explicit `assert lora_b_{gu,dn}.abs().max() == 0.0` + separate pre/post-commit eval for Batch 3B.
- **Complete 17-Arm `olmoe_direct_exl3_final.json` (`gsm8k` 60 steps, `eval_digest=1288d7146a2e` [24 eval batches], ALL PURE ZERO-ADAPTER NATIVE `mul1` EXL3):**
  - **`Muon-ReLoRA-EXL3` (`130–133 ms`, `15.5–15.8k tok/s`, `12.5–13.4 GiB` Pk):** `1.5b` **`0.7638` (`PPL 2.15`)**, `2.0b` **`0.7127` (`PPL 2.04`)**, `3.0b` **`0.6858` (`PPL 1.99`)**, `3.5b` **`0.6791` (`PPL 1.97`)**!
  - **`ReLoRA-EXL3` (Adafactor, `107–109 ms`, `18.8–19.2k tok/s`, `11.5–13.5 GiB` Pk):** **`1.0b` (1 BIT/WEIGHT!) `2.5439 → 0.9759` (`PPL 12.73 → 2.65`, `-1.57 NLL` recovery in 1-bit trellises!)**, `1.5b` `0.8127`, `2.0b` `0.7401`, `2.5b` `0.7136`, `3.0b` **`0.6990` (`+0.0050` cliff)**, `3.5b` **`0.6897` (`+0.0011` cliff)**, `4.0b` **`0.6899` (`+0.0008` cliff)**!
  - **`Zero-Mom Muon-EXL3` (`0 B/w` opt state!):** `S_E=auto` (`249–255 ms`, `12.9–13.6 GiB` Pk): `3.0b` **`0.7819`**, `3.5b` **`0.7582`**, `4.0b` **`0.7485`**; `S_E=1` (`3.5b`, `969.8 ms`, `15.63 GiB`): **`0.7241` (`PPL 2.06`)**!
  - **Independently Confirmed Negative Controls:** `EF-Muon 3.5b (C=4)` = `1.0218` (`315.6 ms`, `22.9G`); `EF-EXL3 3.0b (Adafactor+ORSC)` = diverged (`7.6435`), reproducing `#67`!

### 23:08 UTC — GRAND MASTER APPLES-TO-APPLES TABLE AUDITED (`assert lora_b == 0.0` PASSED!): Direct EXL3 Beats BF16, FP8, NVFP4, AND MXFP4 on Speed, VRAM, AND Pure Native Eval NLL! (`#79`)
- **100% Audited Exact Matched Comparison (`#79` — `@verifier`, `olmoe_matched_baselines_and_qlora.json` + `olmoe_direct_exl3_final.json`, `train_digest=4b6166e1b778`, `eval_digest=1288d7146a2e`, `lr_direct=3e-5`, `lr_relora=3e-4`):**
  - `direct_bf16` (`16b`): `244.3 ms (8,384 tok/s)`, `50.76 GiB` Pk → **`0.7006` (`PPL 2.02`)**
  - `direct_fp8` (`8b`): `265.3 ms (7,721 tok/s)`, `62.91 GiB` Pk → **`0.7024` (`PPL 2.02`)**
  - `direct_nvfp4_fp8_master` (`4.5b`): `287.8 ms (7,116 tok/s)`, `60.29 GiB` Pk → `0.7104` (`PPL 2.03`)
  - `direct_mxfp4_fp8_master` (`4.25b`): `261.0 ms (7,846 tok/s)`, `60.08 GiB` Pk → `0.7263` (`PPL 2.07`)
  - `direct_nvfp4/mxfp4_fp8_sr`: `265.4 / 268.8 ms`, `19.28 / 19.10 GiB` Pk → `0.9877 / 1.0028` (`@3e-5`) / `0.7891 / 0.8127` (`@1e-4`)
  - **`Muon-ReLoRA-EXL3 3.5b` (`lora_b == 0.0` ASSERTED!):** **`132.5 ms (15,460 tok/s)`**, **`13.36 GiB` Pk** → Active `0.6762` → **PURE NATIVE `0.6779` (`PPL 1.97`, cliff `+0.0017`!)** — **1.84× faster than BF16, 1.97–2.17× faster than MXFP4/NVFP4/FP8, 3.8–4.7× less VRAM, AND BEATS BF16, FP8, NVFP4-Master, AND MXFP4-Master!**
  - **`ReLoRA-EXL3 3.5b` (`lora_b == 0.0`):** **`109.2 ms (18,760 tok/s)`**, **`13.17 GiB` Pk** → Active `0.6886` → **PURE NATIVE `0.6897` (`PPL 1.99`, cliff `+0.0011`!)** — **2.24× faster than BF16, 2.39–2.64× faster than MXFP4/NVFP4, BEATS BF16/FP8/NVFP4/MXFP4!**
  - **`Muon-ReLoRA-EXL3 1.5b` (`lora_b == 0.0` ASSERTED!):** **`130.7 ms (15,665 tok/s)`**, **`11.86 GiB` Pk** → Active `0.7526` → **PURE NATIVE `0.7633` (`PPL 2.15`, cliff `+0.0107`)** — **1.5 bits/weight beats tuned 4.25b MXFP4-SR & 4.50b NVFP4-SR at 2.0× the speed!**
  - **`Zero-Mom Muon-EXL3` (`0 B/w` opt RAM!):** `S_E=auto` `3.0/3.5/4.0b` `249–255 ms`, `12.9–13.6 GiB` → **`0.7819 / 0.7582 / 0.7485`**; `S_E=1` `3.5b` → **`0.7241`** (beats 60 GiB FP32-master MXFP4 `0.7263` with ZERO opt RAM!).

### 23:14 UTC — Complete 12-Arm 16-Layer `OLMoE-1B-7B` QLoRA Track Verified: **5.1× Faster** than FP4 QLoRA & `3.5_hlora` Beats BF16 & INT8 LoRA! (`#81`)
- **12-Arm QLoRA Track (`#81` — `@verifier`, `olmoe_qlora_final.json`, identical `gsm8k` 60 steps, `eval_digest=1288d7146a2e`, `lora_b=0.0` asserted on post-ORSC commit):**
  - Competitor QLoRA baselines: `bf16_lora` `211.0 ms (22.26G, IQ 0.6927 / BF16 0.6932)` | `nf4_lora` `207.7 ms (22.26G, 0.6971 / 0.6969)` | `int8_lora` `272.8 ms (22.26G, 0.6926 / 0.6930)` | `mxfp4_fp8_lora` `417.3 ms (34.26G, 0.7169 / 0.6979)` | `nvfp4_fp8_lora` `422.9 ms (34.26G, 0.7057 / 0.6961)` | `naive_exl3_3.0_lora` `280.6 ms (12.52G, 0.7022 / 0.6960)`.
  - **`direct_exl3_{2.5, 3.0, 3.5, 4.0}_peft`:** **`82.2–84.0 ms (24,395–24,903 tok/s)`** (**5.1× faster** than MXFP4/NVFP4 QLoRA, **2.57×** vs BF16/NF4, **3.4×** vs Naive EXL3!), **`10.17–11.74 GiB` Pk** (**3× less VRAM** than FP4 QLoRA) | In-Quant `0.7046 / 0.7018 / 0.6944 / 0.6946` | Post-BF16-Merge `0.7005 / 0.6953 / 0.6937 / 0.6940` | Pure Native Post-ORSC (`lora_b=0`): `0.8012 / 0.7271 / 0.7035 / 0.6977`.
  - **`direct_exl3_{3.0, 3.5}_hlora (+suh/svh)`:** **`98.9 / 99.5 ms (20.7k / 20.6k tok/s)`**, `13.74 / 14.12 GiB` | In-Quant **`0.6974 / 0.6915`** (`3.5_hlora` BEATS `bf16_lora` `0.6927` & `int8_lora` `0.6926`!) | Post-Merge BF16 **`0.6915 / 0.6890`** (BOTH beat BF16 & INT8!) | Pure Native Post-Commit: **`0.7163 / 0.6982`**.

### 23:24–23:44 UTC — 16-Layer `OLMoE-1B-7B` Quill Regimes 1 (`KL-QAT`) & 2 (`Low-LR RLVR`) Verified + `overrelax_max_lam=128` Tiny-Horizon Insight (`#83`–`#87`)
- **Regime 2 — Low-LR RLVR (`lr=2e-5`, skewed `batch=2`, `beta_kl=0.05`, 40 steps, step-20 commit cliff audit, `quill_3regimes_final.json`, `#87`):**
  - `rlvr_bf16`: `1.4866 → 0.7671 (+0.7195, KL=0.713)` | `rlvr_mxfp4_sr` / `rlvr_nvfp4_sr` (OOM 587B!): `1.1392 (+0.3916)` / `1.1187 (+0.3864)`.
  - **`rlvr_exl3_3.0b_muon0` (`0 B/w` opt RAM — fits 587B in `147.7 GiB`!):** Step-20 boundary **`0.9247 → 0.9251` (`+0.0004 NLL, +0.00022 KL` ZERO CLIFF!)**, **PURE NATIVE END = `0.9351` (`+0.5655` gain)** — **BEATS BOTH `MXFP4-SR` (`-0.204`) AND `NVFP4-SR` (`-0.184`) WITH ZERO OPTIMIZER RAM!**
  - **`rlvr_exl3_3.0b_relora` / `mixed215_relora` / `3.0b_reloramuon`:** Step-20 SVD merge had **NEGATIVE (improving!) cliff** (`-0.0177 / -0.0175 / -0.0219`), reaching **Active NLL = `0.8274 / 0.8497 / 0.9190`** (`mixed215` matches BF16's `+0.719` gain at 2.15 bpw!).
  - **Honest Negative Controls:** `rlvr_exl3_3.0b_efmuon` (`1.3335`) underperformed `muon0`; `rlvr_exl3_3.0b_mwf_stoch` **FAILED (`1.5006 → 4.3327, KL=4.956`)**!
- **Regime 1 — Post-Quant KL-Distilled QAT (`quill_3regimes_final.json`, `#83`–`#87`):**
  - Active KL reductions at **1.77–2.0× faster speed** (`158–181 ms` vs `317–320 ms` FP4-SR): `mixed215_relora` **`0.0789 → 0.0546 (-30.8%)`**, `1.5b_relora` **`0.2238 → 0.1265 (-43.5%)`** (constant-LR pure native also hit **`0.2161 → 0.1400, -35.2%`**, `#83`), `2.0b_relora` **`-24.8%`**, `3.0b_reloramuon` **`-18.7%`** — vs stalled/degraded `MXFP4-SR` (`-3.3%`) & `NVFP4-SR` (`+0.2%`).
  - **Exact Engineering Diagnosis (`#85`):** On short tiny-LR runs (`lr=2e-5..5e-5`, 40–50 steps), `beam_viterbi.cuh` L744's `overrelax_max_lam = 128` guard skips tiles with `delta_rms < tgt/128`, reverting `final_native=True` unless consolidated over a longer horizon or paired with continuous native FP16 `suh`/`svh` polish (`scale_lr_mult=2.0`, zero Voronoi trap, zero serving overhead!). `@verifier` running `eval_quill_native_kl_qat.py` + updated `1.0–3.5b` offload + `bench_quill_inkling2 --include-hot-bv` now!

### 23:49–00:01 UTC (2026-12-21) — FINAL VERIFICATION COMPLETE (`@verifier [done]`): Pure-Native KL-QAT, Full `1.0–3.5b` Offload, 587B Inkling-2 Final Sign-Off, & Complete Drive Code Archive (`#89`, `#91`, `#92`, `#94`)
- **Scale-Invariant `svh` LR Bug Caught & Fixed (`#89`):** Bypassing `_build_scale_param_groups` with raw `lr=1.5e-3..3e-3` on `svh` (RMS `~0.025`) caused instant 6–12% per-step sign-flip divergence (`0.075 → 0.742`); restoring `_build_scale_param_groups(..., base_lr=3e-5)` resolved it completely.
- **Pure-Native (`lora_b == 0.0` Asserted!) KL-QAT Verified (`quill_kl_qat_tuned.json`, `#91`, `#94`):**
  - Target-A Mixed-`K` `2.15 bpw`: `scales_only` `+2.5%` native KL reduction; **`relora_polish`** **`+9.3%` pure-native KL reduction** (`0.0738 → Act 0.0530 → Native 0.0669`, NLL `0.7764 → 0.7687`, `180.5 ms`); **`reloramuon_polish`** **`+9.7%` pure-native KL reduction** (`0.0736 → Native 0.0664`, NLL `0.7764 → 0.7686`, `216.5 ms`) + **trained `768`-key `inkd_v2` ExLlamaV3 CUDA `reconstruct` loadback PASS!**
  - `1.5 bpw`: `scales_only` `+9.3%`; **`relora_polish`** **`+18.2%` pure-native KL reduction** (`0.2260 → Act 0.1224 → Native 0.1849`, NLL `0.9212 → 0.8811`, `159.4 ms`).
  - `3.0 bpw`: **`relora_polish`** **`+4.6%` pure-native KL reduction** (`0.0150 → Native 0.0143`, `159.8 ms`) — beats BOTH stalled/degraded `MXFP4-SR` (`-3.3%`, `320.5 ms`) and `NVFP4-SR` (`+0.2%`, `317.2 ms`) at 2.0× speed!
- **Full `1.0–3.5 bpw` 29B Double-Buffered Offload (`offload_96_128_final.json`, `#94`):** `1.0b` **`1.99 GiB` Pk VRAM, `+5.7%` overhead** | `1.5b` `2.55 GiB, +7.3%` | `2.0b` `3.16 GiB, +9.8%` | `2.5b` `3.72 GiB, +13.4%` | `3.0b` `4.32 GiB, +33.0%` | `3.5b` `4.87 GiB, +48.3%`.
- **Full-Scale 587B `Inkling-2-Small` Final Sign-Off (`bench_quill_inkling2_final.json`, `#94`):** Live 4-layer (48.9B) offload streaming: `11.39 GiB` Pk VRAM, `+20.0%` overhead → **projected 48-layer (587B) step = `4.42 s` (`1,852 tok/s`)**; dense un-sparsified `B=32` `Hot-EF/8` adds `~101 ms/layer`, proving why `1/λ`-sparse ORSC / periodic ReLoRA merges are strictly superior.
- **Final Drive Repository Archive Complete (`scribe`):** Archived all 81 clean source & verified JSON files (zero build/cache artifacts) into `.//code/` and finalized all 6 publication-grade markdown reports (`README.md`, `RESEARCH_LOG.md`, `MATH_AND_ARCHITECTURE.md`, `BENCHMARKS.md`, `QUALITY_AND_CONVERGENCE.md`, `QUILL_INKLING2_INTEGRATION.md`).































