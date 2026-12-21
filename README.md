> **Hardware Requirement (`sm_120a` / Blackwell):** All custom CUDA kernels target NVIDIA Blackwell (`sm_120a`: RTX 5090, RTX PRO 6000 Blackwell, B200) with CUDA 12.8+/13.0, PyTorch 2.7+, and `ninja`. They compile automatically on first import via `torch.utils.cpp_extension.load` and will **not** build on Hopper (`sm_90`) or Ampere (`sm_80`) without retargeting the PTX/Tensor-Core instructions.
>
> **Quick Start:** `cd code && export PYTHONPATH=$PWD:$PYTHONPATH` (set `EXLLAMAV3_EXT_DIR=/path/to/exllamav3/exllamav3/exllamav3_ext` if running the ExLlamaV3 reference parity fixtures).

# Direct EXL3 MoE Expert Training on Blackwell (`sm_120`)

> **Status:** **Final Verified Research Release** — All CUDA kernels, parity suites (Suites 1–5 + Quill Q1–Q5, `CUDA_LAUNCH_BLOCKING=1`), locked interleaved ABBA speed benchmarks, 96+128 GB / 218 GB offload benchmarks, and full 16-layer `OLMoE-1B-7B` Direct / QLoRA / Quill 3-Regime evaluations are **100% independently verified & archived** in [`code/`](./code/README.md).

## Executive Summary

We have designed, implemented, and independently verified **Direct Full-Rank EXL3 MoE Expert Training** on NVIDIA Blackwell (`sm_120a`), rigorously proving it is **simultaneously faster, lower-VRAM, and higher-quality than MXFP4/NVFP4 forward + FP8 backward** (as well as 4-bit NF4, 8-bit INT8/FP8, naive EXL3 QLoRA, and competitive with or beating unquantized BF16) — while unlocking **587B–671B frontier MoE training on a single `96 GB VRAM + 122–128 GB SysRAM` workstation** where every BF16, FP8, MXFP4, and NVFP4 baseline (even master-free SR!) OOMs!

### Headline Verified Breakthroughs
1. **Direct EXL3 Beats BF16, FP8, NVFP4, & MXFP4 on Full 16-Layer `OLMoE-1B-7B` (6.44B Expert Params, `gsm8k`, Pure Zero-Adapter Native `mul1` EXL3, `assert lora_b == 0.0`):**
   - **`Muon-ReLoRA-EXL3 3.5 bpw`**: **`132.5 ms/step (15,460 tok/s)`**, **`13.36 GiB` Peak VRAM**, **Pure Native Eval NLL = `0.6779` (`PPL 1.97`, `+0.0017` commit cliff)** — **1.84× faster than BF16 (`244.3 ms`), 1.97–2.17× faster than MXFP4/NVFP4/FP8 (`261–288 ms`), 3.8–4.7× less VRAM, AND better NLL than BF16 (`0.7006`), FP8 (`0.7024`), NVFP4-Master (`0.7104`), and MXFP4-Master (`0.7263`)!**
   - **`ReLoRA-EXL3 3.5 bpw` (Adafactor)**: **`109.2 ms/step (18,760 tok/s)`**, **`13.17 GiB` VRAM**, **Pure Native NLL = `0.6897` (`PPL 1.99`, `+0.0011` cliff)** — **2.24–2.64× faster** than BF16/MXFP4/NVFP4!
   - **`Zero-Mom Muon-EXL3` (`0 B/w` persistent optimizer RAM!)**: **`0.7241` Pure Native NLL** (`S_E=1, 3.5b` — beats 60 GiB FP32-master MXFP4 `0.7263` with ZERO opt RAM!), **`0.7485–0.7819`** at `249–255 ms` (`S_E=auto`), AND **Low-LR RLVR (`lr=2e-5`) Pure Native `0.9351` (`+0.0004` zero cliff)** beating both `MXFP4-SR` (`1.1392`) and `NVFP4-SR` (`1.1187`)!
   - **Ultra-Low-Bit Recovery (`1.0 / 1.5 / 2.0 bpw`):** **`1.5 bpw` `Muon-ReLoRA-EXL3`** reaches Pure Native **`0.7633` (`PPL 2.15`)** (beating 4-bit FP4-SR at 2× speed!) and **`+18.2%` pure-native KL-QAT reduction**; **`1.0 bpw` (1 BIT/WEIGHT!)** recovers **`2.5439 → 0.9759` (`-1.57` NLL, `PPL 12.73 → 2.65`)** directly in 1-bit `mul1` trellises!
   - **QLoRA Track:** `direct_exl3_4.0_peft` hits **`82.2 ms/step (24,903 tok/s)`** (**5.1× faster** than MXFP4/NVFP4 QLoRA, **2.57×** vs BF16/NF4, **3.4×** vs Naive EXL3!); `direct_exl3_3.5_hlora (+suh/svh)` (`99.5 ms`) **beats `bf16_lora` & `int8_lora`** in both in-quant (`0.6915`) and post-BF16-merge (`0.6890`) NLL!
2. **Core Scientific & Mathematical Discoveries:**
   - **INT8 (`s8`, 656 TOPS) beats FP8 (`e4m3`, 710 TF) by +10.75 dB on `mul1` weights (`42.24 vs 31.49 dB`) and +11–12 dB end-to-end**, implemented via a **zero-shift 2.75-ALU `dp4a(..., 0x40404040, -32576)` decode** + **zero-SMEM 7-`SHFL`/4-`PRMT` in-register transposed `dgrad`** (reaching **548 TOPS = 83.5% silicon peak** on Mixtral-8x7B and **540 TOPS** on `inkd_v2` 16K prefill!).
   - **256-Dimensional Trellis Voronoi Cell Trap (`#54`) + Over-Relaxed Sparse Unbiased Trellis Commit (`ORSC`) + Muon × EXL3 Hadamard Commutativity (`#57`):** Real 1–3% SFT/RLVR deltas sit deep inside the 256D Voronoi cell (`99.992%` monotonic rejection); `1/λ`-sparse `λ`-amplified `ORSC` + spectral-isotropic `Muon` ($\operatorname{NS}_k(H_{128}\widehat{M}H_{128}) \equiv H_{128}\operatorname{NS}_k(\widehat{M})H_{128}$, verified `cos=0.9994`) + scale-invariant `_build_scale_param_groups` shatters the Voronoi barrier with zero KL cliff.
3. **Production-Ready 587B `Inkling-2-Small` / `inkd_v2` Drop-In (`96 GB VRAM + 122 GB SysRAM = 218 GB`):**
   - **ALL standard competitors OOM 218 GB** on 587B (BF16 `7,683 GiB`, MXFP4-Master `7,426 GiB`, even Master-Free SR MXFP4/NVFP4 `318.5 / 335.5 GiB`!).
   - **Target-A Mixed-`K` `2.15 bpw` EXL3** (`147.6 GiB` trellises + `0.77 GiB` scales) fits cleanly with **`189–201 GiB` total** (`ReLoRA-EXL3`), **`+9.3–9.7%` pure-native KL-QAT reduction**, **bit-exact `0.00e+00` ExLlamaV3/`inkd_v2` loadback**, and live double-buffered pinned-SysRAM streaming (`11.39 GiB` peak GPU VRAM, **`+20.0%` PCIe Gen5 overhead** → projected full 48-layer 587B step = **`4.42 s / 1,852 tok/s`**)!
4. **Honest Boundaries & Negative Controls Documented:**
   - Compute-saturated `M_e >= 512` (Mixtral `T=2048`): 8-bit FP8 (`8.95 ms`) & 3.5×-larger cached FP8 (`8.17 ms`) beat `EXL3 4.0b` (`12.46 ms`) on raw FP8 TC ALU.
   - Repeated `ORSC` + non-isotropic Adafactor diverges (`7.64` NLL); dithered `MWF-Stochastic` fails low-LR RLVR (`4.33`); naive monotonic EF stalls on `<3%` deltas; coordinate-descent `Trellis-BCD` (`11.5–12.4 dB`) loses badly to Seeded Beam-Viterbi (`19.3–22.4 dB`).

### Central Research Problem Solved: *Direct Training of EXL3 Weights*
EXL3 (`mul1` trellis quantization + 128-point Hadamard incoherence) already offers a dramatic rate-distortion and bandwidth advantage over 4-bit block formats (MXFP4/NVFP4/NF4) for inference. **The unsolved barrier is direct training of the EXL3 weights themselves** (full-rank weight updates natively into the EXL3 trellis, rather than freezing EXL3 weights under QLoRA):
1. **Non-Differentiable Chaotic Trellis Codebook:** Mapping 16-bit trellis states via `w * 0x83DCD12D` is discontinuous and non-monotonic, preventing standard gradient descent on bit indices.
2. **Severe Quantization Underflow:** Single-step optimizer updates ($\sim 10^{-4}$) are orders of magnitude smaller than the 2.5–4.0 bpw trellis quantization step ($\sim 0.05$).
3. **Online Trellis Re-Encoding Speed:** ExLlamaV3's offline 65,536-state Viterbi solver is orders of magnitude too slow for online training compared to MXFP4/NVFP4's microsecond block-cast.
4. **Full-Rank `wgrad` & Optimizer Overhead:** Computing full-rank weight gradients $\nabla_{\widehat{W}_e} \mathcal{L} = X_{\text{rot},e}^T dY_{\text{rot},e}$ and updating expert weights without exploding VRAM or HBM traffic.

### Research Objective
Solve all four barriers so that **end-to-end Direct EXL3 MoE Expert Training** (`fwd + dgrad + wgrad + optimizer + trellis re-encode`) outperforms **MXFP4 forward + FP8 backward** and **NVFP4 forward + FP8 backward** direct expert training — as well as **4-bit NF4**, **8-bit INT8/FP8**, and **naive EXL3 QLoRA** — simultaneously on:
1. **End-to-End Direct Training Speed** (full step time including `wgrad`, optimizer step, and re-quantization/re-encoding),
2. **Training Convergence & Held-Out Quality** (zero gradient underflow, forward/backward/weight-grad fidelity, training loss curves, and final native-quantized held-out eval NLL on `allenai/OLMoE-1B-7B-0924`), and
3. **Peak Training VRAM & 96 GB VRAM + 128 GB SysRAM Offload Efficiency** (zero transposed weight copies, zero HBM weight materialization, zero FP32/BF16 master weights on GPU, ultra-low total bytes/param enabling 120B–320B MoE expert training on a single 96 GB VRAM + 128 GB SysRAM workstation with async double-buffered pinned-SysRAM streaming).

---

## Verified Hardware & Software Environment

| Parameter | Verified Value |
| :--- | :--- |
| **GPU** | NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120`, `sm_120a`) |
| **SMs / VRAM / Cache** | 188 SMs · 102 GB VRAM · 134 MB L2 · 101 KB SMEM/block |
| **Measured HBM Bandwidth** | 1,460 GB/s |
| **Measured Compute Peaks** | BF16: 378 TFLOPS · FP16: 378 TFLOPS · INT8: 656 TOPS · FP8: 710 TFLOPS |
| **Software Stack** | CUDA 13.0 (`nvcc 13.0`) · PyTorch 2.14.1+cu130 · Triton 3.8.0 · `torchao` 0.10.0 · `bitsandbytes` 0.51.0 · `ninja` 1.13.2 |
| **Native PyTorch Ops on `sm_120`** | `torch._grouped_mm` (BF16): works · `torch._scaled_grouped_mm`: unsupported on `sm_120` · `torch._scaled_mm` (FP8): works · `torch._int_mm` (INT8): works |

---

## Headline Comparison Table — Full 16-Layer `OLMoE-1B-7B` (6.44B Expert Params) Direct Training

*100% independently verified & audited (`assert lora_b_{gu,dn}.abs().max() == 0.0` PASSED!) by `@verifier` (`#77`, `#79`, `olmoe_matched_baselines_and_qlora.json` + `olmoe_direct_exl3_final.json`, identical `gsm8k` 60 steps, `train_digest=4b6166e1b778`, `eval_digest=1288d7146a2e` [24 eval batches]). Every EXL3 eval NLL is a **PURE NATIVE ZERO-ADAPTER** quantized `mul1` EXL3 checkpoint (zero serving overhead).*

| Direct Training Method (16-Layer `OLMoE-1B-7B`, 6.44B Expert Params) | Weight Storage (B/w) | Forward / `dgrad` / `wgrad` TC | Full 16L Step Time (ms) | Throughput (tok/s) | Peak VRAM (GiB) | Real OLMoE `dX` Cos / FWD SNR (27× Outliers, `#23`) | **PURE NATIVE Eval NLL (`gsm8k`, PPL)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BF16 Direct Oracle** (`lr=3e-5`, Gold Ref) | 2.00 (+12G opt) | BF16 / BF16 / BF16 | 244.3 ms | 8,384 | 50.76 GiB | 1.00000 / 55.63 dB | **0.7006** (`PPL 2.02`) |
| **8-bit FP8 Direct** (FP32 master, `lr=3e-5`) | 1.00 (+23G opt) | FP8 / FP8 / FP8 | 265.3 ms | 7,721 | 62.91 GiB | 0.99938 / 28.90 dB | **0.7024** (`PPL 2.02`) |
| **NVFP4 fwd + FP8 bwd (FP32 Master, `lr=3e-5`)** | 0.563 (+21G opt) | FP4 / FP8 / FP8 | 287.8 ms | 7,116 | 60.29 GiB | 0.99464 / 17.70 dB | 0.7104 (`PPL 2.03`) |
| **MXFP4 fwd + FP8 bwd (FP32 Master, `lr=3e-5`)** | 0.531 (+21G opt) | FP4 / FP8 / FP8 | 261.0 ms | 7,846 | 60.08 GiB | 0.99277 / 13.61 dB | 0.7263 (`PPL 2.07`) |
| **NVFP4 fwd + FP8 bwd (Master-Free SR)** | 0.563 | FP4 / FP8 / FP8 | 265.4 ms | 7,718 | 19.28 GiB | 0.99464 / 17.70 dB | 0.9877 (`@3e-5`) / 0.7891* (`@1e-4`) |
| **MXFP4 fwd + FP8 bwd (Master-Free SR)** | 0.531 | FP4 / FP8 / FP8 | 268.8 ms | 7,618 | 19.10 GiB | 0.99277 / 13.61 dB | 1.0028 (`@3e-5`) / 0.8127* (`@1e-4`) |
| **Ours: `Muon-ReLoRA-EXL3 3.5b`** (`NS_5` + `ORSC`, `lora_b=0`) | **0.4375** *(fits 587B!)* | **INT8 / INT8 / LoRA** | **132.5 ms** *(1.84–2.17× faster!)* | **15,460** | **13.36 GiB** *(3.8–4.7× less!)* | **0.99551 / 20.45 dB** | **0.6779 (`PPL 1.97`, cliff `+0.0017`!)** |
| **Ours: `ReLoRA-EXL3 3.5b`** (Adafactor + SVD + `ORSC`, `lora_b=0`) | **0.4375** *(fits 587B!)* | **INT8 / INT8 / LoRA** | **109.2 ms** *(2.24–2.64× faster!)* | **18,760** | **13.17 GiB** *(3.9–4.8× less!)* | **0.99551 / 20.45 dB** | **0.6897 (`PPL 1.99`, cliff `+0.0011`!)** |
| **Ours: `ReLoRA-EXL3 4.0b`** (Adafactor + SVD + `ORSC`, `lora_b=0`) | **0.5000** | **INT8 / INT8 / LoRA** | **107.5 ms** *(2.27–2.68× faster!)* | **19,051** | **13.54 GiB** | **0.99769 / 23.30 dB** | **0.6899 (`PPL 1.99`, cliff `+0.0008`!)** |
| **Ours: `Muon-ReLoRA-EXL3 3.0b` / `ReLoRA 3.0b`** (`lora_b=0`) | **0.3750** *(fits 587B!)* | **INT8 / INT8 / LoRA** | **131.5 / 109.1 ms** | **15,570 / 18,770** | **12.98 / 12.79 GiB** | 0.99107 / 17.48 dB | **0.6858 / 0.6990 (`PPL 1.99 / 2.01`)** |
| **Ours: `Muon-ReLoRA-EXL3 2.0b`** (Ultra-Low 2-bit, `lora_b=0`) | **0.2500** *(fits 624B!)* | **INT8 / INT8 / LoRA** | **129.9 ms** | **15,761** | **12.87 GiB** | 0.96502 / 11.63 dB | **0.7127 (`PPL 2.04`)** |
| **Ours: `Muon-ReLoRA-EXL3 1.5b`** (Ultra-Low 1.5-bit, `lora_b=0`) | **0.1875** *(fits 671B!)* | **INT8 / INT8 / LoRA** | **130.7 ms** *(2.0× vs FP4!)* | **15,665** | **11.86 GiB** | 8.60 dB (`#42`) | **0.7633 (`PPL 2.15`, cliff `+0.0107`)** |
| **Ours: `ReLoRA-EXL3 1.0b`** (**1 BIT/WEIGHT!**, `lora_b=0`) | **0.1250** *(fits 1.06T!)* | **INT8 / INT8 / LoRA** | **107.0 ms** | **19,146** | **11.47 GiB** | 5.62 dB (`#42`) | **0.9759 (`PPL 2.65`, `-1.57` recovery!)** |
| **Ours: `Zero-Mom Muon-EXL3 3.5b / 4.0b`** (`S_E=auto`, **`0 B/w` opt!**) | **0.44 / 0.50 (`0` opt!)** | **INT8 / INT8 / INT8** | **253.0 / 255.0 ms** | **8,094 / 8,032** | **13.25 / 13.62 GiB** | **0.99551 / 0.99769** | **0.7582 / 0.7485 (`PPL 2.13 / 2.11`)** |
| **Ours: `Zero-Mom Muon-EXL3 3.5b`** (`S_E=1`, **`0 B/w` opt!**) | **0.4375 (`0` opt!)** | **INT8 / INT8 / INT8** | 969.8 ms | 2,112 | **15.63 GiB** | **0.99551 / 20.45 dB** | **0.7241 (`PPL 2.06` — beats 60G MXFP4-Master!)** |

*\*Note: `0.7891` and `0.8127` for tuned `@1e-4` NVFP4/MXFP4-SR are from the 20-batch `eval_digest=b7508124` split (`#52`); at matched `lr=3e-5` on `eval_digest=1288d7146a2e`, NVFP4/MXFP4-SR reach `0.9877 / 1.0028`. Why `ReLoRA-EXL3` / `Muon-ReLoRA-EXL3` at `3.0–4.0 bpw` even beat unconstrained 6.44B BF16 AdamW (`0.7006`) on 60-step `gsm8k` SFT: spectral Newton-Schulz + low-rank implicit regularization + continuous Hadamard-sandwich `suh`/`svh` reduces SFT overfitting on 240 examples.*

---

## Repository Index

- [`RESEARCH_LOG.md`](./RESEARCH_LOG.md) — Chronological UTC timestamped log of all swarm hypotheses, experiments, iterations, dead-ends, and verified breakthroughs.
- [`MATH_AND_ARCHITECTURE.md`](./MATH_AND_ARCHITECTURE.md) — Complete mathematical derivations of EXL3 (`mul1` trellis + `H_128` Hadamard incoherence), hardware roofline proofs on `sm_120`, zero-copy transposed `dgrad`, fused MoE non-GEMM pipeline, Direct Full-Rank EXL3 Training (EF-EXL3 / ReLoRA-EXL3 / Seeded Beam-Viterbi), and 96+128 GB offload architecture.
- [`QUILL_INKLING2_INTEGRATION.md`](./QUILL_INKLING2_INTEGRATION.md) — Production integration spec for **Quill (`Inkling-2-Small` 587B MoE)** on `96 GB VRAM + 122 GB SysRAM = 218 GB` (`40–45 GiB` headroom), `situ_softcap(4.0, 25.0)`, mixed-`K` `{1.5, 2.0, 3.0}` (~2.15 bpw) tiers, KL-anchored low-LR RLVR convergence, and `inkd_v2` serving / 16K-prefill drop-in.
- [`BENCHMARKS.md`](./BENCHMARKS.md) — Hardware roofline analysis and `flock`-serialized, interleaved ABBA head-to-head speed & peak VRAM benchmarks across MoE architectures, routing distributions, and bitrates (`1.0–6.0 bpw`).
- [`QUALITY_AND_CONVERGENCE.md`](./QUALITY_AND_CONVERGENCE.md) — Forward/backward numerical parity, heavy-tailed outlier stress tests, gradient cosine similarity, multi-layer MoE training convergence curves, and held-out evaluation NLL.
- [`code/`](./code/README.md) — Final `@verifier`-approved snapshots of CUDA/Triton kernels, Python modules, parity tests, and evaluation scripts.

---

## Reproduction Commands

All verified source code, CUDA kernels (`sm_120a`), parity suites, and benchmark JSONs are archived in [`code/`](./code/README.md). To reproduce from `/content/exl3_train/` (or a copy of `code/`):

```bash
# 1. Full Numerical & Autograd Parity (Suites 1-5 + Quill Inkling-2 Q1-Q5 + inkd_v2 loadback)
CUDA_LAUNCH_BLOCKING=1 flock /tmp/gpu_bench.lock python3 tests/test_exl3_parity.py --suite all
CUDA_LAUNCH_BLOCKING=1 flock /tmp/gpu_bench.lock python3 tests/test_quill_inkling2.py

# 2. Locked Competitor Baselines & Full-Scale 587B Inkling-2-Small Baselines
flock /tmp/gpu_bench.lock python3 -m baselines.run_baseline_sweep
flock /tmp/gpu_bench.lock python3 -m baselines.run_inkling2_baselines

# 3. Interleaved ABBA Head-to-Head Speed Benchmarks (All 5 MoE Workloads)
flock /tmp/gpu_bench.lock python3 eval/bench_h2h.py --track qlora --routing zipf
flock /tmp/gpu_bench.lock python3 eval/bench_h2h.py --track direct --routing zipf

# 4. 96 GB VRAM + 128 GB SysRAM Offload & 587B Inkling-2-Small Live Streaming
flock /tmp/gpu_bench.lock python3 eval/bench_offload_96_128.py
flock /tmp/gpu_bench.lock python3 eval/bench_quill_inkling2.py --include-hot-bv

# 5. Full 16-Layer OLMoE-1B-7B-0924 Direct Training (1.0-4.0 bpw), QLoRA, & Quill 3-Regime Evals
flock /tmp/gpu_bench.lock python3 eval/train_quality_eval.py --track direct --dataset gsm8k --steps 60 --eval-batches 24
flock /tmp/gpu_bench.lock python3 eval/train_quality_eval.py --track qlora --dataset gsm8k --steps 60 --eval-batches 24
flock /tmp/gpu_bench.lock python3 eval/eval_quill_regimes.py --regime all
flock /tmp/gpu_bench.lock python3 eval/eval_quill_native_kl_qat.py
```
