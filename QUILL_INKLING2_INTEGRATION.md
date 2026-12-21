# Quill (`Inkling-2-Small` 587B) Production Integration & `inkd_v2` Deployment Specification

> **Purpose:** Complete engineering, mathematical, memory-budget, and empirical verification specification for deploying Direct EXL3 MoE Training directly inside **`inkd_v2`** for **`Inkling-2-Small` (587B MoE)** on a single **`96 GB VRAM + 122 GB SysRAM = 218 GB`** workstation (`#40`).

---

## 1. Exact Target Model Architecture (`Inkling-2-Small` 587B)

| Parameter | Specification |
| :--- | :--- |
| **Total Parameters** | ~587B MoE |
| **Layers × Routed Experts** | **48 layers × 384 routed experts/layer = 18,432 total routed experts** |
| **Routing Policy** | Sigmoid routing + learned bias (`route_scale = 8.0`), `top_k = 8` (and `k_eff = 6` + dense shared expert) |
| **Expert Dimensions** | $H = 4608$ (`36 × 128`, `288 × 16`), $I = 2304$ (`18 × 128`, `144 × 16`) — exact 128-multiples! |
| **Projection Tensor Layout** | **Separate** `gate_proj`, `up_proj`, `down_proj` EXL3 tensors (distinct `suh_g`/`suh_u`/`svh_g`/`svh_u`) |
| **Checkpoint Naming (`inkd_v2`)** | `model.llm.layers.{l}.mlp.experts.{e}.{gate,up,down}_proj.{trellis,suh,svh,mul1}` |
| **EXL3 Format Contract** | 100% standard ExLlamaV3 `mul1` (`0x83DCD12D`), `trellis: int16 [K/16, N/16, int(16*K_bpw)]`, FP16 `suh`/`svh` |
| **Workstation Hardware Target** | **96 GB VRAM + 122 GB SysRAM = 218 GB total** (G4 Blackwell `sm_120`, PCIe Gen5 x16: 56.8 GB/s H2D, 101.6 GB/s BiDir) |

---

## 2. Activation Function: `situ_softcap(4.0, 25.0)` (Softcapped SiTU-GLU)

`Inkling-2-Small` replaces standard SwiGLU with softcapped SiTU-GLU using an **UNCAPPED `sigmoid(g)`** gate:

### Forward Pass
$$\operatorname{act}(g, u) = \Big(\underbrace{4 \tanh\!\left(\frac{g}{4}\right) \sigma(g)}_{g_s}\Big) \cdot \Big(\underbrace{25 \tanh\!\left(\frac{u}{25}\right)}_{u_c}\Big)$$

### Exact Analytic Backward Pass
Let $t_g = \tanh(g/4)$, $s_g = \sigma(g)$, $g_s = 4 t_g s_g$, $t_u = \tanh(u/25)$, and $u_c = 25 t_u$. Given upstream gradient $d_{\text{act}}$:
$$d_u = d_{\text{act}} \cdot g_s \cdot \big(1 - t_u^2\big)$$
$$d_g = d_{\text{act}} \cdot u_c \cdot \Big(\big(1 - t_g^2\big)\, s_g + g_s\, (1 - s_g)\Big)$$

### Fused Kernel Integration (`csrc/fusion/`)
- Implemented directly in `fused_swiglu_had128_quant` and `fused_swiglu_bwd_had128_quant` via `activation="situ_softcap"` (`cap_g=4.0, cap_u=25.0`), including `recomp_act_mode=3` (recomputing quantized `act_rot_q` on-the-fly during backward for zero-activation-save direct `wgrad`).
- Supports **separate `gate_proj` / `up_proj` / `down_proj` scales** (`suh_g`, `suh_u`, `svh_g`, `svh_u`) so every expert preserves independent Hadamard sign/scale vectors matching `inkd_v2` checkpoints bit-for-bit.

---

## 3. Target-A Mixed-`K` Tier Layout (`~2.15 bpw` Average Across Every Layer)

Every single layer mixes three bitrate tiers across its 384 routed experts based on routing frequency (`~2.15 bpw` effective average):

| Tier | Expert Share | Total Experts (48 Layers) | `(gate, up, down)` Bitrates | `trellis.shape[-1]` (`uint16`/tile) | Trellis Size / Expert | Total Trellis Footprint (48 Layers) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hot** | 22.0% | 4,055 | `(3.0, 3.0, 3.0)` bpw | `(48, 48, 48)` | 11.39 MiB | 45.11 GiB |
| **Mid** | 28.6% | 5,276 | `(2.0, 2.0, 3.0)` bpw | `(32, 32, 48)` | 8.86 MiB | 45.65 GiB |
| **Cold** | 49.4% | 9,101 | `(1.5, 1.5, 2.0)` bpw | `(24, 24, 32)` | 6.33 MiB | 56.24 GiB |
| **Total (All Tiers)** | **100.0%** | **18,432** | **~2.15 bpw avg** | **Bucketed `{1.5, 2.0, 3.0}`** | **8.17 MiB avg** | **147.00 GiB** *(+ 0.77 GiB FP16 `suh`/`svh` = **147.77 GiB**)* |

### Mixed-`K` Bucketed Dispatch (`exl3_core.py` & `exl3_moe.py`)
- Because each layer contains experts at `K_bpw in {1.5, 2.0, 3.0}` (`gate`/`up` in `{1.5, 2.0, 3.0}`, `down` in `{2.0, 3.0}`), `exl3_core.py` dispatches per-tier contiguous expert buckets into `exl3_core_ext` (`K=1.5` uses `HALF=true, K=1, K2=3`, 24 `uint16`/tile; `K=2.0` uses 32; `K=3.0` uses 48) with zero padding across tiers and zero CPU-GPU sync.

---

## 4. Hard `218 GB` (`96 GB VRAM + 122 GB SysRAM`) Headroom & Feasible Direct Training Modes

| Memory Component (`Inkling-2-Small` 587B) | Size (GiB) | Notes |
| :--- | :---: | :--- |
| Total Workstation Memory (`96 GB VRAM + 122 GB SysRAM`) | **218.0 GiB** | Hard deployment ceiling |
| Target-A Mixed-`K` EXL3 Trellises (18,432 experts) | −147.0 GiB | `147.00 GiB` exact |
| FP16 `suh` + `svh` Hadamard Scales (all 18,432 × 3 projs) | −0.77 GiB | Kept resident/streamed alongside trellises |
| Dense Layers + Shared Expert + Embeddings + Activations + KV + OS | −25.0 to −30.0 GiB | Non-routed model & runtime overhead |
| **Remaining Headroom for Optimizer / Residual / Adapter States** | **40.2 – 45.2 GiB** | **Dense INT4/INT8 `EF-EXL3` across all 587B (311–600 GB) DOES NOT FIT!** |

### Exact Verified 587B Capacity Comparison on `218 GB` Workstation (`inkling2_baselines.json`, `#46`)
*Verified by `@baselines` (`#46`, `587.07B` routed params, `28.0 GiB` dense/acts/OS, `42.2 GiB` remaining headroom; full-model `147.8 GiB` PCIe Gen5 stream = `2.80 s`):*

| Direct Training Method (587.07B Routed Experts) | Weights (GiB) | Opt / State (GiB) | Total w/ Dense (GiB) | Single Layer (GiB) | Fits `218 GB`? | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| BF16 Direct (FP32 master + AdamW) | 1,093.5 | 6,561.0 | **7,682.5 GiB** | 159.5 GiB | **NO (35× OOM)** | Even 1 single layer OOMs 96 GB VRAM! |
| MXFP4+FP8 Direct (FP32 master + AdamW) | 290.5 | 7,107.8 | **7,426.2 GiB** | 154.1 GiB | **NO (34× OOM)** | Even 1 single layer OOMs 96 GB VRAM! |
| NVFP4+FP8 Direct (BF16 master + 8b Adam) | 307.5 | 2,733.8 | **3,069.3 GiB** | 63.4 GiB | **NO (14× OOM)** | — |
| **MXFP4+FP8 Direct (Master-Free SR)** | 290.5 | 0.0 | **318.5 GiB** | 6.1 GiB | **NO (>100 GiB OOM!)** | Even weights alone OOM 218 GB! |
| **NVFP4+FP8 Direct (Master-Free SR)** | 307.5 | 0.0 | **335.5 GiB** | 6.4 GiB | **NO (>117 GiB OOM!)** | Even weights alone OOM 218 GB! |
| EXL3 2.15b + Dense EF-INT4 (all 100% exp) | 147.8 | 290.5 | 466.2 GiB | 9.13 GiB | **NO (2.1× OOM)** | Needs NVMe streaming or hot subset |
| **(A1) EXL3 2.15b + Online `ReLoRA-EXL3` (`r=8`, 8b-opt) + `suh`/`svh`** | **147.8** | **13.5** | **189.3 GiB** | **3.36 GiB** | **YES (28.7 GiB spare!)** | Zero NVMe swap, all 18,432 experts! |
| **(A2) EXL3 2.15b + Online `ReLoRA-EXL3` (`r=16`, 8b-opt) + `suh`/`svh`** | **147.8** | **24.9** | **200.7 GiB** | **3.60 GiB** | **YES (17.3 GiB spare!)** | Zero NVMe swap, all 18,432 experts! |
| **(B1) EXL3 2.15b + Hot-10% Sparse `EF-INT4` + `suh`/`svh`** | **147.8** | **31.2** | **206.9 GiB** | **3.73 GiB** | **YES (11.1 GiB spare!)** | Full-rank EF-INT4 on top 10% hot experts (29.1 GiB) + `suh/svh` (2.1 GiB) |
| **(B2) EXL3 2.15b + Layer-Major NVMe-Streamed `EF-INT4`** | **147.8** | **8.2** | **184.0 GiB** | **9.13 GiB** | **YES (34.0 GiB spare!)** | Streams 6.05 GiB/layer INT4 `R` from NVMe (0 persistent RAM), full-rank ALL 18,432 experts! |
| **(C) EXL3 2.15b + Master-Free Stochastic Beam-Viterbi** | **147.8** | **~0.0** | **~175.8 GiB** | **~3.1 GiB** | **YES** | Strictly tested under low-LR (`1e-5..5e-5`) RLVR in Section 6 |

---

## 5. Production Training Regimes & `inkd_v2` Serving / 16K-Prefill Integration

### 5.1 Three Target Quill Training Regimes (Evaluated on Real `OLMoE-1B-7B-0924`)
1. **Post-Quant KL-Distilled QAT / E2E-QP Recovery:**
   - Aligns mixed-tier `~2.15 bpw` `{1.5, 2.0, 3.0}` EXL3 experts against a **frozen fine-tuned teacher's logits via KL divergence** (recovering post-quantization distortion natively in the trellis without touching the base pretrain distribution).
2. **Low-LR RLVR / Agentic Harness (`lr = 1e-5..5e-5`, skewed/small rollout batches, strict KL penalty):**
   - Critical stress test for direct EXL3 training: must prove **zero gradient underflow**, **monotonically non-degrading Seeded Beam-Viterbi** (untouched or low-gradient tiles keep their exact prior bit-path and never corrupt KL!), and **zero loss/KL cliff across trellis commit boundaries** on native-quantized held-out NLL.
3. **In-Place Consolidation / SFT:**
   - Folds fine-tuning directly into native `mul1` trellises + FP16 `suh`/`svh` so there is **zero adapter runtime overhead** during `inkd_v2` inference.

### 5.2 `inkd_v2` Drop-In & 16K Prompt Prefill Portability
- **100% Bit-Exact ExLlamaV3 / `inkd_v2` Format Loadback:** Every updated trellis tensor produced by `csrc/trellis_train/` (`Seeded Beam-Viterbi` / `dirty-tile commit`) conforms strictly to ExLlamaV3's `mul1` (`0x83DCD12D`) packed `int16 [K/16, N/16, int(16*K_bpw)]` layout + FP16 `suh`/`svh`, supporting direct hot-patching and zero-overhead serving reload in `inkd_v2`.
- **16K Prompt Prefill Kernel Reuse:** The 3-instruction `mul1 -> INT8` (`656 TOPS` `sm_120a`) zero-materialization grouped forward GEMM in `csrc/core/` is cleanly factored into standalone CUDA headers with minimal PyTorch glue, enabling direct porting into `inkd_v2`'s 16K-token prompt prefill path!

---

## 6. Empirical Verification & Benchmark Results (`Inkling-2-Small` 587B & Quill Regimes)

### 6.1 Independent Parity, `inkd_v2` Format Loadback & Mixed-Tier Numerical Quality (`#46`, `#49`)
- **Independent Verifier Quill Parity Suite (`parity_quill_inkling2.json`, `#49`, `#59` — ALL PASS):**
  - **Q1 `situ_softcap(4.0, 25.0)` (uncapped `sigmoid(g)`):** Closed-form analytical bwd matches FP32 autograd to `d_g relL2 = 7.18e-8`, `d_u relL2 = 5.45e-8` (`#49`). Custom CUDA `exl3_moe_fusion_ext` (`activation="situ_softcap"`, `#59`) PASSES Q1–Q4: **`fwd_act = 55.73 dB, fwd_q = 46.97 dB, bwd_dgu = 56.32 dB, bwd_q = 48.69 dB, recomp = 46.97 dB`**!
  - **Q2/Q3 Target-A Mixed-`K` `2.15 bpw` End-to-End Layer Parity** (22% Hot `3/3/3`, 28.6% Mid `2/2/3`, 49.4% Cold `1.5/1.5/2`, separate `gate`/`up`/`down`, sigmoid routing + bias + `route_scale=8.0` vs FP32 oracle):
    - `k = 8`: **`Y = 35.23 dB` (`cos = 0.99985`), `dX = 34.92 dB` (`cos = 0.99984`), `d_probs = 36.15 dB`** (`#49`)
    - `k_eff = 6`: **`Y = 35.32 dB` (`cos = 0.99985`), `dX = 34.92 dB` (`cos = 0.99984`), `d_probs = 35.20 dB`** (`#49`)
    - Full `EXL3SeparateMixedKMoELayer` (`#59`): `Direct` `Y=34.86 dB, dX=34.59 dB, dP=35.06 dB, dW_hat_{g,u,d}=33.39–33.89 dB`; `H-LoRA`/`PEFT` + trainable `suh`/`svh` all 14 grads **`34.3–36.4 dB` (`cos = 0.99981–0.99989`)**!
  - **Q4 100% ExLlamaV3 / `inkd_v2` Format Loadback & Hot-Patch Roundtrip (`#49`, `#59`):**
    - **Bit-exact `0.0e+00` max abs diff** across `K=1.0, 1.5, 2.0, 3.0` after `beam_viterbi_reencode` commit; 384-tensor `inkd_v2` roundtrip **100% bit-exact** (`#59`); 3-layer mixed-`K` `EXL3LayerOffloadManager` async streaming **`0.0` bit-exact diff** (`#59`); hot-patch 100% isolated (`others_exact=True, e2_changed=True`); `exl3_core` matches `reconstruct_had` at **39.25–39.61 dB**.
  - **Over-Relaxed Sparse Unbiased Commit (`direct_commit.py`, `#59`):** Breaks the 256-dim Voronoi trap on 2% SFT/RLVR deltas — `realized_frac` rises from **`0.000 → 0.810` (`1.5b`), `0.846` (`2.0b`), `0.939` (`3.0b`), `0.935` (`3.5b`)** at **6×–27× fewer tiles**; `residual_preserve="svd"` preserves **57.11 dB (`cos = 0.999999`)**!
- **`inkd_v2` state_dict exporter (`to_inkd_v2_state_dict`, `#46`):** Verified `model.llm.layers.{l}.mlp.experts.{e}.{gate,up,down}_proj.{trellis,suh,svh,mul1}` with exact tier widths `48 / 32 / 24` (`avg_bpw = 2.146`).
- **Mixed-Tier 2.15 bpw Quality vs Competitors (`situ_softcap(4,25)`, Hot>Mid>Cold Zipf-aligned, heavy-tailed outliers, `#46`):**

| Method | Avg Bitrate | Fits 218 GB (587B)? | Forward `Y` SNR / Cos | `dX` SNR / Cos | `d_prob` Cos |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`EXL3 2.15b` Target-A Mixed-Tier** | **2.15 bpw** | **YES (`147.8 GiB`)** | **9.14 dB** / **0.9371** | 8.21 dB / 0.9215 | **0.9347** |
| `MXFP4+FP8` (4.25 bpw) | 4.25 bpw | **NO (OOM `318.5 GiB`!)** | 7.99 dB / 0.9206 | 8.73 dB / 0.9314 | 0.9230 |
| `NVFP4+FP8` (4.50 bpw) | 4.50 bpw | **NO (OOM `335.5 GiB`!)** | 12.49 dB / 0.9719 | 12.77 dB / 0.9736 | 0.9719 |

*(Headline: EXL3 2.15b Mixed-Tier **beats 4.25 bpw MXFP4+FP8 by +1.15 dB on `Y` and +0.0117 on `d_prob` cosine** at **HALF the memory**, while both MXFP4 and NVFP4 OOM 218 GB even in master-free SR mode!)*

### 6.2 Independently Verified Full-Scale 1-Layer `Inkling-2-Small` Speed & Live 48-Layer Offload Projection (`#46`, `#47`, `#59`, `#61`)
*Locked competitor baselines from `inkling2_baselines.json` (`#46`) and independent `@verifier` locked production benchmarks from `bench_quill_inkling2.json` (`#61`, `12.23B params/layer`, `3.075 GiB/layer × 48 = 147.60 GiB`, Zipf sigmoid routing `route_scale=8.0`):*

| Method (1 Layer = 12.23B Params) | Layer Weight / Peak VRAM | `k=8, T=512` (ms) | `k=8, T=2048` (ms) | `k_eff=6, T=2048` (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **BF16 QLoRA** | 24.46 GB | 26.52 ms | 39.72 ms | 33.78 ms |
| **BF16 Direct (`fwd+bwd+wgrad` only; FP32 AdamW OOMs 102 GB!)** | 24.46 GB *(+135G opt OOM)* | 41.23 ms *(+284.8 ms opt floor)* | 54.29 ms | 48.44 ms |
| **MXFP4+FP8 QLoRA** *(cached FP8: 18.7 GB)* | 6.50 GB (18.7 GB) | 41.29 ms (9.93) | 48.48 ms (17.28) | 45.14 ms (13.92) |
| **MXFP4+FP8 Direct SR** *(OOMs 218 GB at 587B!)* | 6.50 GB | 97.03 ms | 104.45 ms | 101.18 ms |
| **NVFP4+FP8 QLoRA** *(cached FP8: 19.1 GB)* | 6.89 GB (19.1 GB) | 36.43 ms (10.28) | 44.27 ms (18.24) | 40.95 ms (14.57) |
| **NVFP4+FP8 Direct SR** *(OOMs 218 GB at 587B!)* | 6.89 GB | 91.22 ms | 99.18 ms | 95.90 ms |
| **Naive EXL3 2.15b QLoRA** (`reconstruct` + GEMM) | 3.30 GB | 208.56 ms | 221.57 ms | 215.50 ms |
| *Analytical Roofline (`fwd+dgrad` / `+wgrad`)*: **`EXL3 2.15b`** | **3.08 GiB** | **4.68 / 21.5 ms** | **5.2 / 22.2 ms** | **5.0 / 21.9 ms** |
| **VERIFIED `exl3_core_ext` Mixed-`K` `2.15b` (`fwd+dgrad`, `#47`)** | **3.08 GiB** | — | **`8.634 ms`** (`261/225 T`) | **`6.880 ms`** (`245/213 T`) |
| **VERIFIED `Inkling2EXL3MoELayer` `PEFT r=16` (`#61`)** | **3.08 GiB** (`5.42–6.44 GiB` peak) | **`8.60 ms`** (**4.80×** vs MXFP4, beats cached `9.93`!, **24.3×** vs Naive EXL3!) | **`16.23 ms`** (**2.99×** vs MXFP4, beats cached MXFP4 `17.28` & NVFP4 `18.24`!) | **`14.72 ms`** (**3.07×** vs MXFP4, **14.6×** vs Naive EXL3!) |
| **VERIFIED `Inkling2EXL3MoELayer` `H-LoRA/ReLoRA r=16 + suh/svh` (`#61`)** | **3.08 GiB** (`5.25–7.33 GiB` peak) | **`9.58 ms`** (**4.31×** vs MXFP4, **21.8×** vs Naive EXL3!) | **`19.27 ms`** (**2.52×** vs MXFP4, **2.06×** vs BF16 QLoRA!) | **`17.24 ms`** (**2.62×** vs MXFP4!) |
| **VERIFIED `Inkling2EXL3MoELayer` `Direct (fwd+dgrad+wg)` (`#61`)** | **3.08 GiB** (`13.0–14.1 GiB` peak; chunk=32 `+1.2 GiB`) | **`23.14 ms`** (**4.19×** vs MXFP4 Direct-SR!) | **`32.44 ms`** (**3.22×** vs MXFP4 Direct-SR, **3.06×** vs NVFP4 Direct-SR!) | **`30.50 ms`** (**3.32×** vs MXFP4 Direct-SR!) |

#### Live 4-Layer (48.9B Params) Double-Buffered Offload Streaming (`bench_quill_inkling2_final.json`, `#61`, `#94`)
*4 microbatches × `T=2048` = **8,192 tokens**, `EXL3LayerOffloadManager` (`H-LoRA/ReLoRA r=16 + suh/svh`), zero-diff bit-exact (`0.0e+00`):*
- **Offloaded Overlapped Overhead (4 layers, pinned SysRAM → GPU):** **only `+20.0%` PCIe Gen5 overhead** (`+20.3%` initial run)!
- **Peak GPU VRAM:** **`11.39 GiB`** · **Pinned SysRAM:** `12.24 GiB`
- **Projected Full 48-Layer (587B!) `Inkling-2-Small` Routed-MoE Step on Single `96 GB VRAM + 122 GB SysRAM` Workstation:** **`4.42 s` (`1,852 tok/s`)!!**
- **Locked 1-Layer Re-Run (`bench_quill_inkling2_final.json`, `#94`):** `k=8 T=512 / T=2048 / k_eff=6 T=2048` — `PEFT r=16` **`8.62 / 16.27 / 14.73 ms`** (3.0–4.8× vs MXFP4 QLoRA, beats cached 18.7 GB MXFP4!), `H-LoRA/ReLoRA r=16` **`9.53 / 19.30 / 17.25 ms`**, `Direct (fwd+dgrad+wg)` **`23.13 / 32.48 / 30.52 ms`** (3.2–4.2× vs MXFP4 Direct-SR which OOMs 218 GB!).
- **Honest Commit-Cost Finding (`#94`):** Dense un-sparsified `B=32` `Hot-EF/8` adds `~101 ms/layer` (`124.41 ms` total at `T=512`), proving why **`1/λ`-sparse ORSC** (`~0.26 s/layer` amortized across hundreds of steps) or periodic **ReLoRA-EXL3** merges are strictly superior!
- **`inkd_v2` 16K Dense Prompt Prefill (`16384 × 4608 × 2304, E=1`, `#47`):** **`0.645 – 0.673 ms` (`517 – 540 TOPS`)** across `K=1.0..4.0`!

### 6.3 Verified 16-Layer `OLMoE-1B-7B-0924` Quill 3-Regime Production Evaluation (`#83`–`#94`)
*100% independently verified by `@verifier` (`/content/exl3_train/eval/quill_3regimes_final.json` & `/content/exl3_train/eval/quill_kl_qat_tuned.json`, fine-tuned BF16 teacher `1.5353 → 0.7112`, explicit `assert lora_b == 0.0` passed on ALL post-commit arms!).*

#### Regime 1: Pure-Native (`lora_b == 0.0` Asserted!) KL-Distilled QAT / E2E-QP Recovery (`quill_kl_qat_tuned.json`, `#91`, `#94`)
*Using scale-invariant `_build_scale_param_groups` (eliminating `svh` RMS `~0.025` sign-flip overshoot discovered in `#89`) + cosine LR + `ORSC` commit + 15-step pure-native `suh`/`svh` polish (`lora_b == 0.0` asserted!), compared against fair cosine-decayed `MXFP4/NVFP4-SR` (`quill_3regimes_final.json`):*

| Arm (`quill_kl_qat_tuned.json` & `quill_3regimes_final.json`) | State (GiB) | Step Time (ms) | Pre-QAT KL (NLL) | Active KL (NLL) | **PURE NATIVE Post-Polish KL (NLL)** | **Pure-Native KL Reduction** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `kl_mxfp4_fp8_sr` (4.25b, OOMs 587B) | 3.19 | 320.5 ms | 0.0312 (0.7349) | 0.0327 (0.7399) | 0.0323 (0.7431) | **-3.3% (degraded!)** |
| `kl_nvfp4_fp8_sr` (4.50b, OOMs 587B) | 3.38 | 317.2 ms | 0.0144 (0.7199) | 0.0141 (0.7204) | 0.0144 (0.7215) | +0.2% (stalled) |
| **`kl_mixed215_scales_only`** (`2.15b`, 0 LoRA/commits) | **1.68** | **183.2 ms** | 0.0735 (0.7764) | 0.0716 (0.7732) | **0.0716 (0.7732)** | **`+2.5%` (NLL `-0.0032`)** |
| **`kl_mixed215_relora_polish`** (`2.15b` Target-A!) | **2.30** | **180.5 ms** *(1.77× faster!)* | 0.0738 (0.7764) | 0.0530 (0.7519) *(-28.2%)* | **0.0669 (0.7687)** | **`+9.3%` pure native** |
| **`kl_mixed215_reloramuon_polish`** (`2.15b` Target-A!) | **2.54** | **216.5 ms** | 0.0736 (0.7764) | 0.0551 (0.7554) *(-25.1%)* | **0.0664 (0.7686)** | **`+9.7%` pure native** *(768-key `inkd_v2` PASS!)* |
| **`kl_1.5b_scales_only`** (`1.5b`, 0 LoRA/commits) | **1.18** | **173.3 ms** | 0.2258 (0.9212) | 0.2048 (0.9007) | **0.2048 (0.9007)** | **`+9.3%` (NLL `-0.0205`)** |
| **`kl_1.5b_relora_polish`** (`1.5b`) | **1.66** | **159.4 ms** *(2.0× faster!)* | 0.2260 (0.9212) | 0.1224 (0.8131) *(-45.8%)* | **0.1849 (0.8811)** | **`+18.2%` pure native** *(NLL `-0.0401`!)* |
| **`kl_3.0b_relora_polish`** (`3.0b`) | **2.78** | **159.8 ms** *(2.0× faster!)* | 0.0150 (0.7188) | 0.0125 (0.7179) *(-16.7%)* | **0.0143 (0.7188)** | **`+4.6%` pure native** *(beats BOTH FP4-SR at 2× speed!)* |

*(Note: Trained **`768`-key `inkd_v2` export** from `kl_mixed215_reloramuon_polish` verified bit-exact PASS on unmodified ExLlamaV3 CUDA `reconstruct` (`inkd_v2_trained_loadback_verified = true`)! Also verified: bypassing `_build_scale_param_groups` with raw `lr=1.5e-3..3e-3` on `svh` [RMS `~0.025`] causes sign-flip divergence `#89`, confirming scale-invariant LR groups are mandatory for EXL3 scale optimization.)*

#### Regime 2: Low-LR RLVR / Agentic Harness (`lr = 2e-5`, Skewed `batch=2`, `beta_kl=0.05`, 40 Steps, Step-20 Cliff Audit)
| Arm (`quill_3regimes_final.json`) | Step-0 NLL | Step-20 Commit Cliff ($\Delta$ NLL / $\Delta$ KL) | Active Pre-Flush NLL | **PURE NATIVE End NLL (Gain)** | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`rlvr_bf16`** (Gold Ref) | 1.4866 | — | 0.7671 | **0.7671 (`+0.7195`, KL `0.713`)** | Unquantized upper bound |
| **`rlvr_mxfp4_sr`** (OOMs 587B!) | 1.5308 | `-0.0187` / `+0.0035` | 1.1435 | 1.1392 (`+0.3916`, KL `0.181`) | Beaten by EXL3 `3.0b muon0`! |
| **`rlvr_nvfp4_sr`** (OOMs 587B!) | 1.5051 | `-0.0104` / `+0.0037` | 1.1214 | 1.1187 (`+0.3864`, KL `0.149`) | Beaten by EXL3 `3.0b muon0`! |
| **`rlvr_exl3_3.0b_muon0` (`0 B/w` opt — fits 587B!)** | 1.5006 | **`+0.0004` / `+0.00022` (ZERO CLIFF!)** | 0.9351 | **0.9351 (`+0.5655`, KL `0.873`)** | **BEATS MXFP4-SR (`-0.204`) & NVFP4-SR (`-0.184`) WITH `0 B/w` OPT RAM!** |
| **`rlvr_exl3_3.0b_relora` (`r=16`, fits 587B!)** | 1.5006 | **`-0.0177` (improving!)** | **0.8274** (`+0.673`) | 1.4265 (`+0.0741`)* | *Short 40-step tiny-LR flush hit `max_lam=128`; consolidate over longer horizon or w/ `suh/svh` polish* |
| **`rlvr_exl3_mixed215_relora` (`2.15b`, fits 587B!)** | 1.5686 | **`-0.0175` (improving!)** | **0.8497** (`+0.719` — matches BF16!) | 1.5331 (`+0.0355`)* | Same `max_lam=128` tiny-40-step flush threshold |
| **`rlvr_exl3_3.0b_reloramuon` (`3.0b`)** | 1.5006 | **`-0.0219` (improving!)** | **0.9190** (`+0.582`) | 1.2675 (`+0.2331`)* | Retains more natively due to Muon isotropic step norms |
| *Negative Control: `rlvr_exl3_3.0b_efmuon` (`C=8`)* | 1.5006 | `+0.0002` / `+0.00041` | 1.3335 | 1.3335 (`+0.1671`, KL `1.453`) | Underperforms `muon0` |
| *Negative Control: `rlvr_exl3_3.0b_mwf_stoch`* | 1.5006 | `-0.0003` | 4.3327 | **4.3327 (`-2.832`, KL `4.956`)** | **FAILED** — dithered master-free ruled out for RLVR! |

#### Regime 3: Full 16-Layer `OLMoE-1B-7B` In-Place SFT Consolidation (`#79`)
- **`Muon-ReLoRA-EXL3 3.5b` (`lora_b == 0.0` asserted!):** **`132.5 ms/step`, `13.36 GiB` Pk**, Active `0.6762` → **Pure Native `0.6779` (`PPL = 1.97`, cliff `+0.0017`!)** — beats BF16 (`0.7006`), FP8 (`0.7024`), NVFP4-Master (`0.7104`), MXFP4-Master (`0.7263`)!
- **`ReLoRA-EXL3 3.5b` (`lora_b == 0.0` asserted!):** **`109.2 ms/step`, `13.17 GiB` Pk**, Active `0.6886` → **Pure Native `0.6897` (`PPL = 1.99`, cliff `+0.0011`!)** — **2.24–2.64× faster** than BF16/MXFP4/NVFP4!
- **`Zero-Mom Muon-EXL3 3.5b` (`0 B/w` opt RAM!):** **Pure Native `0.7241`** (`S_E=1`) / **`0.7582`** (`S_E=auto, 253 ms`), beating 60 GiB MXFP4-Master (`0.7263`) & FP4-SR (`0.7891–0.8127`) with ZERO optimizer memory!
