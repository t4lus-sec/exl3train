# Mathematical Foundation & System Architecture

This document details the exact mathematics of EXL3 (`mul1` trellis quantization + 128-point Hadamard incoherence), the `sm_120` hardware roofline proof explaining why direct EXL3 training can surpass both 4-bit block-floating-point (MXFP4/NVFP4 + FP8 backward) and 8-bit formats, and the fused MoE training architecture.

---

## 1. EXL3 Weight Representation & `mul1` Codebook

### 1.1 Hadamard Incoherence Decomposition
Each expert weight matrix $W_e \in \mathbb{R}^{K \times N}$ (with $K, N$ multiples of 128, or padded to 128) is represented in EXL3 as:
$$W_e = \operatorname{diag}(s_{u,e})\, H_{128}\, \widehat{W}_e\, H_{128}\, \operatorname{diag}(s_{v,e})$$
where:
- $H_{128} = \frac{1}{\sqrt{128}} H_{128}^{\text{Sylvester}}$ is the block-diagonal normalized 128-point Walsh-Hadamard transform (per-side normalization constant `r_scale = 0.08838834764831845f` $= 1/\sqrt{128}$, verified in `reconstruct.cu:224`).
- $H_{128}$ is **symmetric orthogonal**: $H_{128}^T = H_{128}$ and $H_{128}^2 = I$.
- $s_{u,e} \in \mathbb{R}^K$ (`suh`) and $s_{v,e} \in \mathbb{R}^N$ (`svh`) are per-expert sign/scale vectors stored in FP16.
- $\widehat{W}_e \in \mathbb{R}^{K \times N}$ is the rotated, incoherent (near-Gaussian, outlier-free) matrix quantized into **self-contained $16 \times 16$ trellis tiles** packed as:
  $$\text{trellis\_e} \in \text{uint16}\left[E,\; K/16,\; N/16,\; 16 K_{\text{bpw}}\right]$$
  More precisely (from `reconstruct.cu:22`), for integer bitrate $K \in \{1,\dots,8\}$ or half-integer bitrate $K + 0.5$ (`HALF = true`, supported for `1.5, 2.5, 3.5` bpw with `mul1`), each $16 \times 16$ tile (256 weights) occupies:
  $$\text{packed\_size} = 16 K + (\text{HALF} \;?\; 8 : 0) \;\text{uint16 words} = 32 K + (\text{HALF} \;?\; 16 : 0) \;\text{bytes}$$

| Bitrate $K_{\text{bpw}}$ | `uint16` / $16\times 16$ Tile | Bytes / Tile | Effective Bytes / Weight | Storage vs BF16 (2.0 B/w) | Storage vs MXFP4 (0.531 B/w) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1.0 bpw** *(ultra-low)* | 16 | 32 B | **0.1250 B/w** | **16.00× smaller** | **4.25× smaller** |
| **1.5 bpw** *(ultra-low)* | 24 | 48 B | **0.1875 B/w** | **10.67× smaller** | **2.83× smaller** |
| **2.0 bpw** *(ultra-low)* | 32 | 64 B | **0.2500 B/w** | **8.00× smaller** | **2.13× smaller** |
| **2.5 bpw** | 40 | 80 B | 0.3125 B/w | 6.40× smaller | 1.70× smaller |
| **3.0 bpw** | 48 | 96 B | 0.3750 B/w | 5.33× smaller | 1.42× smaller |
| **3.5 bpw** | 56 | 112 B | 0.4375 B/w | 4.57× smaller | 1.21× smaller |
| **4.0 bpw** | 64 | 128 B | 0.5000 B/w | 4.00× smaller | 1.06× smaller |
| **6.0 bpw** | 96 | 192 B | 0.7500 B/w | 2.67× smaller | 0.71× (larger) |

*(Note: EXL3 adds only $2(K+N)$ bytes per expert for FP16 `suh`/`svh`, which is $<0.002$ B/w for $K,N \ge 768$. MXFP4 uses 4-bit E2M1 + 1 byte UE8M0 scale per 32 weights = $4.25/8 = 0.53125$ B/w; NVFP4 uses 4-bit E2M1 + 1 byte E4M3 scale per 16 weights = $4.50/8 = 0.5625$ B/w.)*

### 1.2 Procedural `mul1` Codebook & Direct Register Decode to INT8 / FP8
From `exllamav3/exllamav3_ext/quant/codebook.cuh` and `reconstruct.cu:1024-1051`, the `mul1` (`cb = 2`) procedural codebook maps a 16-bit trellis state $w$ to a real weight via:
$$\text{prod} = (w \cdot \texttt{0x83DCD12D}) \bmod 2^{32}$$
$$b = \operatorname{byte\_sum}(\text{prod}) = \text{dp4a\_u32}(\text{prod},\; \texttt{0x01010101},\; 0) \in [0, 1020]$$
$$\widehat{w} = (b - 510.2683) \cdot K_{\text{inv}}, \qquad K_{\text{inv}} = \frac{1774}{262144} \approx 0.00676727295$$
*(In the FP16 `decode_3inst<2>` path of `codebook.cuh`, the closest FP16 encodings are `0x1EEE = 0.006771087646484375` and bias `0xC931 = -10.3828125` applied to `1024 + b`; `exl3_fixtures.py` verified `0.00e+00` max abs diff between ExLlamaV3 CUDA `reconstruct` and independent PyTorch decoding across all `K`, `#12`.)*

Crucially, `mul1` is an **exact uniform 10-bit integer grid with a SINGLE global constant scale** (no per-block exponent scales, no dynamic clamping, no lookup tables):

1. **Zero-Shift `mul1` $\to$ INT8 (`s8`) in 2.75 ALU ops/weight (`csrc/core/exl3_decode.cuh`, `#47`):**
   ExLlamaV3's baseline `mul1_to_i8_byte` (`reconstruct.cu:1046`) uses `mul`, `dp4a(..., 0x01010101, -509)`, and `s >> 2`. Our `sm_120a` kernel (`#47`) eliminates the shift completely by multiplying each byte by `0x40` ($= 64 = 2^6$) inside `dp4a`:
   ```cpp
   uint32_t prod = w * 0x83DCD12Du;
   int s;
   asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(s) : "r"(prod), "r"(0x40404040u), "r"(-32576));
   // byte 1 of s is directly (byte_sum - 509) >> 2 in [-128, 127], packed via PRMT — ZERO shift!
   ```
   - Global constant scale: $\alpha_{\text{int8}} = 4 \cdot K_{\text{inv}} = 4 \cdot \frac{1774}{262144} \approx 0.0270690918$.
   - Feeds `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` at **656 TOPS** on `sm_120` (reaching **548 TOPS = 83.5% raw silicon peak** on Mixtral-8x7B, `#47`!).
   - **Zero-Copy In-Register 16×16 Transpose for `dgrad` (`#47`):** Uses **7 `SHFL` + 4 `PRMT` instructions** entirely in registers (ZERO SMEM transpose, ZERO transposed weight copy in VRAM), achieving **91–104% of forward throughput** (up to **543 TOPS** at `K=2.0`, **500 TOPS** at `K=3.0`!).
   - Quantization error from 10-bit `mul1` $\to$ 8-bit `s8` is only the bottom 2 bits: verified across all 65,536 codebook entries at **41.90–42.24 dB SNR** (`rel_l2 = 0.77%`, `max_abs = 0.0117`, `#9`, `#47`) — far cleaner than trellis quantization noise at 1–4 bpw. (Note: exact `mul1` center is `510.2683` while `(byte_sum - 509) >> 2` has bin center `4*q + 510.5`, leaving a tiny `+0.2317 * K_INV` constant offset.)

2. **Direct `mul1` $\to$ FP8 (`e4m3`) in ~3.5 instructions:**
   - Using `dp4a` with IEEE-754 float bias `0x4B000000` ($2^{23} = 8388608.0$) turns `byte_sum` directly into an exact FP32 value `8388608.0f + byte_sum`, subtracting `8389118.2683f` (or `8389118.0f`) gives the centered FP32 weight (up to global constant $K_{\text{inv}}$), and `cvt.rn.satfinite.e4m3x2.f32` packs two weights into FP8 E4M3.
   - Feeds `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` at **710 TFLOPS** on `sm_120`, with global constant scale `MUL1_FP8_SCALE = 2.0 * K_INV` (`exl3_core.py:26`).
   - However, because E4M3 only has 3 mantissa bits (vs 7 magnitude bits in `int8`) and `mul1` is already uniformly distributed without large exponents, exhaustive verification over all 65,536 `mul1` entries (`#9`) yields **31.49 dB SNR** (`rel_l2 = 2.67%`, `max_abs = 0.1247`) — **10.75 dB worse than `mul1 -> int8`**. Live `sm_120a` grouped GEMM parity (`#19`) confirmed this gap directly: **INT8 2D achieves 40.21 dB fwd / 40.07 dB dgrad** (`cos = 0.99995`), **INT8 1D achieves 39.0–39.4 dB** (`cos = 0.99994`), whereas **FP8 `e4m3` achieves 28.0–28.5 dB** (`cos = 0.99928`) — an **11–12 dB real-kernel precision advantage for INT8**. Both paths are supported and benchmarked head-to-head on `sm_120`.

### 1.3 Locked Kernel Interface & Per-128-Hadamard-Block Scaling (`#8`, `#10`)
- **Core API (`/content/exl3_train/exl3_core.py`):**
  - `exl3_grouped_gemm_fwd(x_q, row_scales, trellis, svh, offsets, K_bpw, out_dtype=torch.bfloat16, apply_out_had=True) -> Y [T_cat, N]`
  - `exl3_grouped_dgrad(dy_q, row_scales, trellis, suh, offsets, K_bpw, out_dtype=torch.bfloat16, apply_out_had=True) -> dX [T_cat, K]`
- **Unified Routing Layout:** `offsets` is `[E]` `int32` exclusive-end cumsum `[c_0, c_0+c_1, ..., T_cat]`, matching `torch._grouped_mm` directly with zero CPU-GPU sync.
- **2D Per-128-Block Scale Support:** `row_scales` (`float32`) supports both 1D `[T_cat]` (per-row) AND 2D `[T_cat, K//128]` (fwd) / `[T_cat, N//128]` (dgrad). Since each $H_{128}$ butterfly already operates independently on a 128-element warp/tile segment, emitting one scale per 128-element Hadamard block:
  1. Eliminates cross-warp `amax` reductions in `fused_gather_had128_quant` (single-pass quant!), and
  2. Isolates inter-block magnitude disparities, preserving ~42 dB INT8 SNR even under extreme channel outliers.
- **Optional `suh`/`svh` (`None` allowed) & `apply_out_had=False`:** Supports division-free exact gradients for trainable `suh`/`svh` and native H-LoRA computation without redundant basis round-trips.

---

## 2. Forward & Zero-Copy Transposed Backward (`dgrad`) Equivalence

Because $H_{128}^T = H_{128}$, the linear projection $Y = X W_e$ and its activation gradient $dX = dY W_e^T$ have **identical algebraic structure**:

$$\text{Forward:}\quad Y = \Big(\big(\underbrace{X \operatorname{diag}(s_{u,e}) H_{128}}_{X_{\text{rot}}}\big)\, \widehat{W}_e\Big)\, H_{128} \operatorname{diag}(s_{v,e})$$

$$\text{Backward (`dgrad`):}\quad dX = \Big(\big(\underbrace{dY \operatorname{diag}(s_{v,e}) H_{128}}_{dY_{\text{rot}}}\big)\, \widehat{W}_e^T\Big)\, H_{128} \operatorname{diag}(s_{u,e})$$

### Three Structural Consequences for Training
1. **Automatic Dual-Sided Outlier Suppression (Forward AND Backward):**
   Real LLM activations $X$ and backpropagated gradients $dY$ exhibit 10×–50× channel outliers that severely degrade dynamic block/row quantization in MXFP4, NVFP4, and unrotated FP8/INT8. Multiplying by $\operatorname{diag}(s_{u,e}) H_{128}$ (forward) and $\operatorname{diag}(s_{v,e}) H_{128}$ (backward) spreads outlier energy uniformly across 128 channels — making **both** $X_{\text{rot}}$ and $dY_{\text{rot}}$ near-Gaussian and ideal for per-row INT8 or FP8 quantization **without any extra rotation overhead** (the Hadamard is already mandated by EXL3!).
2. **Zero-Copy Transposed `dgrad` (Half the Weight Memory Traffic & Zero Duplicate Weights):**
   Unlike block-quantized formats whose quantization groups are axis-aligned along $K$ (creating awkward or lossy re-quantization along $N$ for $W^T$, or forcing MXFP4 forward + separate FP8 backward weight storage), EXL3 packs $\widehat{W}_e$ in **symmetric $16 \times 16$ tiles**. The backward `dgrad` kernel reads the **exact same** packed `[E, K/16, N/16, 16*K_bpw]` tensor, decodes each $16 \times 16$ tile in registers, transposes via fast warp-shuffle / SMEM swizzle, reduces along $N$, and writes outputs along $K$ with fused `H_128 + suh` in the epilogue.
3. **Superior Rate-Distortion vs E2M1 FP4:**
   4-bit block floating-point (MXFP4/NVFP4) uses scalar 4-bit E2M1 quantization per weight (only 15 non-zero representable levels, coarse spacing near tails, and UE8M0 power-of-2 block scales in MXFP4 that waste up to 1 bit of dynamic range). EXL3 uses **trellis vector quantization (QTIP/EXL3)** across correlated dimensions after Hadamard incoherence, achieving substantially lower MSE / higher SQNR even at **3.0–3.5 bpw** than scalar 4-bit MXFP4/NVFP4 (to be empirically verified in [`QUALITY_AND_CONVERGENCE.md`](./QUALITY_AND_CONVERGENCE.md)).

---

## 3. Hardware Roofline Proof on RTX PRO 6000 Blackwell (`sm_120`)

Using verified hardware peaks on this machine:
- HBM Bandwidth: $B_{\text{HBM}} = 1{,}460\text{ GB/s}$
- Compute Ceilings:
  - BF16/FP16 TC: $C_{\text{BF16}} = 378\text{ TFLOPS}$
  - INT8 TC: $C_{\text{INT8}} = 656\text{ TOPS}$
  - FP8 TC: $C_{\text{FP8}} = 710\text{ TFLOPS}$

### 3.1 Arithmetic Intensity & Ridge Points for Grouped MoE GEMM
For an expert GEMM of shape $(M_e, K) \times (K, N)$ (total flops $2 M_e K N$), when weight traffic dominates ($M_e \ll K, N$ — the typical MoE regime where $E = 128$ experts split $T \cdot k$ tokens into $M_e \approx 16\text{–}256$ tokens/expert):
$$\text{Weight Bytes} = b_w \cdot K N, \qquad \text{FLOPs / Weight Byte} = \frac{2 M_e}{b_w}$$
The **ridge point** $M_e^*$ (minimum tokens per expert to saturate Tensor Cores, neglecting activation traffic) is:
$$M_e^* = \frac{b_w \cdot C_{\text{TC}}}{2 \cdot B_{\text{HBM}}}$$

| Format | Weight Bytes $b_w$ | Tensor Core Peak $C_{\text{TC}}$ | Ridge Point $M_e^*$ (tokens/expert) | HBM Time Floor ($M_e < M_e^*$) | Compute Time Floor ($M_e > M_e^*$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BF16 Oracle** | 2.000 B/w | 378 TF | **259** | $2.000 \frac{KN}{1460\text{ GB/s}}$ (slowest HBM) | $\frac{2 M_e KN}{378\text{ TF}}$ |
| **8-bit INT8** | 1.000 B/w | 656 TOPS | **225** | $1.000 \frac{KN}{1460\text{ GB/s}}$ | $\frac{2 M_e KN}{656\text{ TOPS}}$ |
| **8-bit FP8** | 1.000 B/w | 710 TF | **243** | $1.000 \frac{KN}{1460\text{ GB/s}}$ | $\frac{2 M_e KN}{710\text{ TF}}$ |
| **4-bit NF4** (`grouped-nf4`) | 0.516 B/w | 378 TF (BF16) | **67** | $0.516 \frac{KN}{1460\text{ GB/s}}$ | $\frac{2 M_e KN}{378\text{ TF}}$ *(hits 378 TF wall!)* |
| **MXFP4 fwd + FP8 bwd** | 0.531 fwd / 1.000 bwd* | FP4 fwd / 710 TF bwd | ~243 (bwd) | Avg **0.766 B/w** (if FP8 bwd W stored) or transpose penalty | FP4 fwd / 710 TF bwd |
| **NVFP4 fwd + FP8 bwd** | 0.563 fwd / 1.000 bwd* | FP4 fwd / 710 TF bwd | ~243 (bwd) | Avg **0.781 B/w** (if FP8 bwd W stored) or transpose penalty | FP4 fwd / 710 TF bwd |
| **Direct EXL3 (1.0 bpw) + INT8/FP8** | **0.1250 B/w** (fwd & bwd!) | **656–710 TOPS/TF** | **28–30** | **$0.1250 \frac{KN}{1460\text{ GB/s}}$** (8.0× faster HBM than FP8; 4.25× than MXFP4!) | **$\frac{2 M_e KN}{656\text{–}710\text{ TF}}$** |
| **Direct EXL3 (1.5 bpw) + INT8/FP8** | **0.1875 B/w** (fwd & bwd!) | **656–710 TOPS/TF** | **42–46** | **$0.1875 \frac{KN}{1460\text{ GB/s}}$** (5.33× faster HBM than FP8; 2.83× than MXFP4!) | **$\frac{2 M_e KN}{656\text{–}710\text{ TF}}$** |
| **Direct EXL3 (2.0 bpw) + INT8/FP8** | **0.2500 B/w** (fwd & bwd!) | **656–710 TOPS/TF** | **56–61** | **$0.2500 \frac{KN}{1460\text{ GB/s}}$** (4.0× faster HBM than FP8; 2.13× than MXFP4!) | **$\frac{2 M_e KN}{656\text{–}710\text{ TF}}$** |
| **Direct EXL3 (2.5 bpw) + INT8/FP8** | **0.3125 B/w** (fwd & bwd!) | **656–710 TOPS/TF** | **70–76** | **$0.3125 \frac{KN}{1460\text{ GB/s}}$** (3.2× faster HBM than FP8, 2.45× than MXFP4+FP8 avg!) | **$\frac{2 M_e KN}{656\text{–}710\text{ TF}}$** (1.88× faster TC than NF4/BF16!) |
| **Direct EXL3 (3.0 bpw) + INT8/FP8** | **0.3750 B/w** (fwd & bwd!) | **656–710 TOPS/TF** | **84–91** | **$0.3750 \frac{KN}{1460\text{ GB/s}}$** (2.67× faster HBM than FP8) | **$\frac{2 M_e KN}{656\text{–}710\text{ TF}}$** |
| **Direct EXL3 (3.5 bpw) + INT8/FP8** | **0.4375 B/w** (fwd & bwd!) | **656–710 TOPS/TF** | **98–106** | **$0.4375 \frac{KN}{1460\text{ GB/s}}$** (2.29× faster HBM than FP8) | **$\frac{2 M_e KN}{656\text{–}710\text{ TF}}$** |
| **Direct EXL3 (4.0 bpw) + INT8/FP8** | **0.5000 B/w** (fwd & bwd!) | **656–710 TOPS/TF** | **112–122** | **$0.5000 \frac{KN}{1460\text{ GB/s}}$** (2.00× faster HBM than FP8) | **$\frac{2 M_e KN}{656\text{–}710\text{ TF}}$** |

*\*Note: Even if an MXFP4/NVFP4+FP8 implementation dequantizes FP4 weights on-the-fly into FP8 during backward to avoid storing a second 8-bit copy of $W$, its weight traffic is still 0.531–0.563 B/w (1.2×–1.8× higher than 2.5–3.5 bpw EXL3), AND it retains scalar 4-bit E2M1 quantization distortion in both forward and backward weights. If it caches an FP8 weight matrix for backward, total fwd+bwd weight traffic averages 0.766–0.781 B/w and adds +1.0 B/w VRAM overhead.*

### 3.2 Why Direct EXL3 Occupies the Pareto-Dominant Corner
- **In the memory-bound MoE regime ($M_e \in [16, 128]$, e.g., Qwen3-30B-A3B, Gemma-4-26B-A4B, GPT-OSS-120B):**
  - 2.5–3.5 bpw EXL3 reads **0.3125–0.4375 B/w** in BOTH forward and backward — strictly lower than MXFP4 (0.531 B/w), NVFP4 (0.563 B/w), NF4 (0.516 B/w), FP8/INT8 (1.00 B/w), and BF16 (2.00 B/w).
  - Crucially, **zero HBM weight materialization** eliminates the $2\text{ B/w}$ write + $2\text{ B/w}$ read penalty of naive EXL3 QLoRA (`reconstruct` + BF16 GEMM), which costs $4.375\text{ B/w}$ instead of $0.375\text{ B/w}$ (>11× traffic reduction!).
- **In the compute-bound MoE regime ($M_e \in [128, 512+]$, e.g., large-batch MoE or Mixtral-8x7B):**
  - Feeding INT8 (656 TOPS) or FP8 (710 TFLOPS) Tensor Cores gives a **1.74×–1.88× compute ceiling advantage** over 4-bit NF4 and naive EXL3 QLoRA (both capped at 378 TFLOPS BF16 TC).
  - On-the-fly `mul1` decode costs only 3–3.5 ALU ops per weight (`mul`, `dp4a`, `shr`/`cvt`), amortized across $M_e$ tokens per tile (`BM` = 64–128), keeping ALU well below Tensor Core latency.

---

## 4. Fused MoE Training Pipeline Architecture

To ensure the non-GEMM Hadamard rotations, dynamic quantization, SwiGLU activations, and router scatter/gather operations do not erode the GEMM speedup, every non-GEMM transformation is fused into four single-pass kernels:

```mermaid
flowchart TD
    X["Input Tokens X [T, H] (BF16)"] --> K1["1. fused_gather_had128_quant\nGather X[tok] -> * gate_up.suh[e] -> H_128 -> quant"]
    K1 --> G1["exl3_grouped_gemm_fwd (gate_up)\nZero-mat trellis -> INT8/FP8 TC -> fused H_128 * gate_up.svh"]
    X -.-> L1["Grouped LoRA (gate_up)\ntorch._grouped_mm BF16"]
    G1 --> K2["2. fused_swiglu_had128_quant\n(G, U) + LoRA -> SiLU(G)*U -> * down.suh[e] -> H_128 -> quant"]
    L1 --> K2
    K2 --> G2["exl3_grouped_gemm_fwd (down)\nZero-mat trellis -> INT8/FP8 TC -> fused H_128 * down.svh"]
    K2 -.-> L2["Grouped LoRA (down)\ntorch._grouped_mm BF16"]
    G2 --> K3["3. fused_weighted_scatter\nY_out[tok] += prob * (Y_exp + LoRA)"]
    L2 --> K3
    K3 --> B1["4. Backward: fused_scatter_bwd_had128_quant\ndY_exp = prob * dY_out[tok], d_prob = dot -> * down.svh -> H_128 -> quant"]
    B1 --> DG1["exl3_grouped_dgrad (down)\nSAME packed trellis -> transpose in regs -> INT8/FP8 TC -> H_128 * down.suh"]
    DG1 --> B2["5. fused_swiglu_bwd_had128_quant\nd_act -> (dG, dU) for LoRA wgrad + quant((dGU * gate_up.svh) @ H_128)"]
    B2 --> DG2["exl3_grouped_dgrad (gate_up)\nSAME packed trellis -> transpose in regs -> INT8/FP8 TC -> H_128 * gate_up.suh"]
```

---

## 5. Direct Full-Rank EXL3 Expert Training Architecture (`#14`, `#15`)

While QLoRA freezes quantized weights and only trains low-rank side adapters, **Direct EXL3 Training** updates the full-rank EXL3 trellis weights $\widehat{W}_e$ (and diagonal scales $s_{u,e}, s_{v,e}$) natively. This requires solving four linked mathematical and systems problems:

### 5.1 Zero-Extra-Hadamard Full-Rank `wgrad` in Rotated Trellis Space
Differentiating $Y_e = \big((X_e \operatorname{diag}(s_{u,e}) H_{128})\, \widehat{W}_e\big) H_{128} \operatorname{diag}(s_{v,e})$ with respect to the rotated trellis matrix $\widehat{W}_e$ gives:
$$\frac{\partial \mathcal{L}}{\partial \widehat{W}_e} = \Big(X_e \operatorname{diag}(s_{u,e}) H_{128}\Big)^T \Big(dY_e \operatorname{diag}(s_{v,e}) H_{128}\Big) = X_{\text{rot},e}^T\, dY_{\text{rot},e}$$
Notice the exact algebraic synergy:
- $X_{\text{rot},e}$ (quantized to INT8/FP8 as `x_rot_q` with per-row or per-128-block scales) was **already produced by `fused_gather_had128_quant` during forward**.
- $dY_{\text{rot},e}$ (quantized to INT8/FP8 as `dy_rot_q` with scales) was **already produced for `exl3_grouped_dgrad` during backward**.
- Both matrices are **already Hadamard-rotated (outlier-free Gaussian)**, giving ~41 dB INT8 quantization fidelity even under 235× LLM outliers (`#9`).
- Therefore, `exl3_grouped_wgrad(x_rot_q, x_scales, dy_rot_q, dy_scales, offsets)` computes full-rank $\Delta \widehat{W}_e$ **directly on 656 TOPS INT8 (or 710 TF FP8) Tensor Cores with ZERO additional Hadamard transforms**!

### 5.2 Exact Diagonal Scale Gradients (`suh`, `svh`)
Unfreezing $s_{u,e} \in \mathbb{R}^K$ and $s_{v,e} \in \mathbb{R}^N$ provides per-step continuous full-rank channel modulation across the Hadamard sandwich with **zero extra GEMMs**:
$$\frac{\partial \mathcal{L}}{\partial s_{v,e}} = \sum_{t \in \mathcal{I}_e} dY_{t} \odot \big(Y_{t}^{\text{pre-svh}}\big), \qquad \frac{\partial \mathcal{L}}{\partial s_{u,e}} = \sum_{t \in \mathcal{I}_e} X_{t} \odot \big(dX_{t}^{\text{pre-suh}}\big)$$
Supporting `svh=None` / `suh=None` in `exl3_grouped_gemm_fwd` / `exl3_grouped_dgrad` allows computing exact division-free gradients cleanly even when any scale entry is near zero.

### 5.3 Ultra-Fast Online GPU EXL3 Trellis Re-Encoding (`csrc/trellis_train/`)
ExLlamaV3's offline trellis quantizer runs full 65,536-state Viterbi search over 16-bit states (`2^{16}` transitions per step) — ideal for one-time PTQ, but far too slow for every-step or every-$C$-step online training. We design and benchmark four GPU-native online re-encoders on `sm_120a`:
1. **Warp-Parallel Seeded Beam-Viterbi:**
   - Restricts the Viterbi trellis beam to width $B \in \{8, 16, 32, 64, 128\}$ states per step, mapped across 1–4 warps per $16\times 16$ tile in registers/SMEM.
   - **Seeding guarantee:** Always injects the **existing trellis path** (current weight's bit sequence) into the active beam at every step. Consequently, the updated tile MSE satisfies:
     $$\left\|\widehat{W}_{\text{tile}}^{\text{new}} - \widehat{W}_{\text{tile}}^{\text{target}}\right\|_F^2 \;\le\; \left\|\widehat{W}_{\text{tile}}^{\text{old}} - \widehat{W}_{\text{tile}}^{\text{target}}\right\|_F^2$$
     guaranteeing **monotonically non-degrading reconstruction error** (an update can never make a tile worse than keeping the previous trellis!).
   - Target latency: 50×–500× faster than 65,536-state Viterbi ($<0.2\text{ ms}$ per $2048\times 768$ expert) while staying within ~0.3–1.0 dB of full 65,536-state Viterbi.
2. **Dirty-Tile Selective Re-Encoder:**
   - Because EXL3 tiles are **strictly self-contained $16\times 16$ blocks**, updating one tile has zero cross-tile state dependency.
   - A device-side dirty bitmask / index list selects only tiles with $\|\Delta \widehat{W}_{\text{tile}}\|_F > \tau$, skipping unchanged tiles in 0 cycles.
3. **Stochastic / Dithered Beam-Viterbi:**
   - Adds variance-matched dither or Boltzmann top-$B$ sampling over candidate beam paths to reduce systematic quantization bias in master-weight-free direct updates.
4. **Local-Window Trellis Perturbation / Coordinate Descent:**
   - Lightweight local bit-window search around the current trellis state for tiny incremental deltas.

### 5.4 Solving Quantization Underflow: Direct EXL3 Training Optimizers (`trellis_optimizer.py`)
Single-step weight updates ($\eta g \sim 10^{-4}$) are $\sim 500\times$ smaller than the discrete 3–4 bpw trellis spacing ($\sim 0.05$), so naive STE (`trellis <- quant(dequant(trellis) - lr * grad)`) stalls completely due to quantization underflow. We implement and compare four zero-underflow direct EXL3 training algorithms:

1. **Error-Feedback Lazy / Dirty-Tile Direct EXL3 (`EF-EXL3`):**
   - Stores exact packed EXL3 trellis $\widehat{W}_e$ plus a compact (INT8 / FP8 / BF16) error-feedback residual buffer $R_e$.
   - Every step: accumulates the rotated-space optimizer update $\Delta_t$ into $R_e$ (and updates continuous `suh`/`svh`).
   - Whenever a $16\times 16$ tile exceeds dirty threshold $\|R_{\text{tile}}\|_F > \tau$ (or periodically every $C \in \{1, 4, 8, 16\}$ steps):
     $$\widehat{W}_{\text{tile}}^{\text{new}} = \operatorname{SeededBeamViterbi}\!\left(\widehat{W}_{\text{tile}}^{\text{old}} + R_{\text{tile}}\right)$$
     $$R_{\text{tile}} \;\leftarrow\; \big(\widehat{W}_{\text{tile}}^{\text{old}} + R_{\text{tile}}\big) - \widehat{W}_{\text{tile}}^{\text{new}}$$
   - **Exact Error-Feedback Invariant:** $\widehat{W}_{\text{tile}}^{\text{new}} + R_{\text{tile}}^{\text{new}} \equiv \widehat{W}_{\text{tile}}^{\text{old}} + R_{\text{tile}}^{\text{old}}$ identically! Every sub-grid gradient bit is conserved across steps until enough signal accumulates to flip the trellis path — **zero gradient underflow**, while amortizing Beam-Viterbi cost over $C$ steps ($<1\text{–}3\%$ of step time).
2. **Per-Step Direct EXL3 QAT / STE:**
   - Re-encodes every step ($C = 1$) comparing Seeded Beam-Viterbi + Error-Feedback vs Stochastic/Dithered Beam-Viterbi (direct apples-to-apples counterpart to per-step MXFP4/NVFP4 training).
3. **Online ReLoRA-EXL3 + Direct `suh`/`svh` + Residual-Preserving Commit:**
   - Accumulates low-rank updates $\widehat{A}_e \widehat{B}_e$ in the rotated Hadamard basis (`H-LoRA`), periodically commits $\widehat{W}_e + \widehat{A}_e \widehat{B}_e$ directly into the EXL3 trellis via Seeded Beam-Viterbi, and carries the quantization remainder forward (zero FP32 master weights, minimal optimizer VRAM, full-rank effective weight trajectory!).
4. **Optional Low-VRAM Variants:** Direct rotated-space `suh`/`svh` + Sparse-Tile or GaLore-EXL3.

### 5.5 Two Fundamental Phenomena of Direct EXL3 Trellis Training (`#52`, `#54`)

Live 16-layer `OLMoE-1B-7B-0924` direct training (`olmoe_direct_exl3_hi.json`) exposed two fundamental mathematical laws governing direct weight updates in EXL3's rotated trellis space — both of which MUST be solved for real LLM convergence:

#### Discovery 1: The EXL3 Rotated-Basis Learning-Rate Scaling Law (`#52`)
In EXL3's factorization $W_e = \operatorname{diag}(s_{u,e}) H_{128} \widehat{W}_e H_{128} \operatorname{diag}(s_{v,e})$, $\widehat{W}_e$ is standardized to unit-Gaussian ($\operatorname{RMS}(\widehat{W}_e) \approx 1.0$) while physical LLM weights have $\operatorname{RMS}(W_e) \approx \sigma_e \triangleq \operatorname{RMS}(s_{u,e}) \cdot \operatorname{RMS}(s_{v,e}) \approx 0.025$. Under any scale-normalized adaptive optimizer (AdamW / Adafactor / Lion / SignSGD), raw $\eta_W$ applied in $\widehat{W}$-space produces physical updates of only $\sigma_e \eta_W \approx 0.025\,\eta_W$ (**40× LR collapse**). Rescaling per projection restores exact physical scale invariance:
$$\eta_{\widehat{W}, e} \;=\; \frac{\eta_W}{\max\!\big(\operatorname{RMS}(s_{u,e}) \cdot \operatorname{RMS}(s_{v,e}),\; 10^{-4}\big)}$$

#### Discovery 2: The 256-Dimensional Trellis Voronoi Cell Trap (`#54` — *True Root Cause of SFT Stall!*)
Even **with** `auto_scale_lr=True` already enabled (`eff_lr ≈ 1.7e-3`), live 60-step 16-layer `OLMoE-1B-7B` direct SFT (`lr = 3e-5`, which drops BF16 eval NLL from `1.5133 → 0.7091`) stalled (`1.5145 → 1.5074`). Inspection of `ef_update.cu` and commit counters revealed the exact geometric cause:
- A complete real LLM SFT / RLVR update moves weights by only **$\|\Delta W\| / \|W\| \approx 1\text{–}3\%$** ($\|R\|_{\text{RMS}} \approx 0.01\text{–}0.025$ in unit-RMS $\widehat{W}$ space).
- Every existing EXL3 $16\times 16$ tile $\widehat{W}_{\text{old}}$ already sits at an **exact 256-dimensional discrete trellis lattice point** (error $= 0$ relative to itself), whereas the nearest *distinct* 256-dim trellis codeword lies at quantization radius:
  $$r_{\text{voronoi}} \approx 0.11\;\text{(3.0 bpw)}, \quad 0.08\;\text{(3.5 bpw)}, \quad 0.055\;\text{(4.0 bpw)}$$
- Because $\|\Delta\|_{\text{RMS}} \approx 0.01\text{–}0.025$ is **3×–10× smaller than $r_{\text{voronoi}}$**, $\widehat{W}_{\text{old}} + \Delta$ remains strictly inside $\widehat{W}_{\text{old}}$'s Voronoi cell! Consequently, **`ef_commit_tiles(..., monotonic=True)` rejected 99.992% of tiles (`2,063 / 25,165,824`)** — even when committing every single step (`direct_exl3_ef1_3.0`)!
- By contrast, scalar stochastic rounding (`MXFP4/NVFP4 SR`) converged (`1.52 → 0.79`) because it is **unbiased in expectation** ($\mathbb{E}[Q(w+\Delta)] = w+\Delta$), flipping elements with probability $p = |\Delta|/\text{step}$ and relying on the $K = 2048$-dim dot product to average out the zero-mean noise.

#### Solution A — Over-Relaxed Sparse Unbiased Trellis Commit ($\lambda$-Amplified, $1/\lambda$-Sparse) (`#54`)
To generalize unbiased stochastic rounding cleanly to **256-dimensional vector-quantized EXL3 trellis tiles** (breaking the Voronoi cell trap even for 0.5% RLVR updates!):
1. Choose over-relaxation amplification $\lambda$ such that $\lambda \|\Delta_{\text{tile}}\| \approx 1.5\, r_{\text{voronoi}}$ (e.g., $\lambda \in [8, 20]$).
2. Randomly sample a sparse $p = 1/\lambda$ fraction of tiles; leave the other $1 - 1/\lambda$ tiles **100% bit-identical**.
3. On selected tiles ONLY, run **Seeded Beam-Viterbi (`monotonic=True`)** on the over-relaxed target:
   $$\widehat{W}_{\text{target}} = \widehat{W}_{\text{old}} + \lambda \Delta$$
4. **Exact Unbiased Residual Rule (`#55` — Critical Sign-Inversion Guard!):**
   - **Never** set $R_{\text{tile}} \leftarrow R_{\text{tile}} - (\widehat{W}_{\text{new}} - \widehat{W}_{\text{old}})$ on committed tiles: since $\widehat{W}_{\text{new}} - \widehat{W}_{\text{old}} \approx \lambda R_{\text{tile}}$, that leaves $R_{\text{tile}} \approx -(\lambda - 1) R_{\text{tile}}$ and inverts the update!
   - Instead, after one unbiased $1/\lambda$ commit pass across all tiles:
     - **Clear $R \leftarrow 0$ on ALL tiles** (or keep only the exact rescaled sub-target error $R_{\text{tile}} \leftarrow \frac{(\widehat{W}_{\text{old}} + \lambda R_{\text{tile}}) - \widehat{W}_{\text{new}}}{\lambda}$ on committed tiles and $0$ on skipped tiles).
   - Pick $\lambda$ dynamically so $\lambda \|R\|_{\text{RMS}} \approx 1.5\,\sigma_{\text{trellis}}(K)$ (e.g., target RMS $\approx 0.20$ at `3.0 bpw`, $0.15$ at `3.5 bpw`, $0.10$ at `4.0 bpw`), keeping $\|\widehat{W}_{\text{old}} + \lambda R\|_{\text{RMS}} \approx 1.02$ with zero Gaussian-codebook shrinkage bias.
5. **Four Simultaneous Mathematical & Systems Guarantees:**
   - **Breaks the Voronoi Barrier:** $\lambda \Delta$ crosses the Voronoi boundary cleanly, so `monotonic=True` accepts the update!
   - **100% Unbiased in Expectation (across $H_{128}$-mixed $K = 2048\text{–}4608$ dot products):**
     $$\mathbb{E}\!\left[\widehat{W}_{\text{new}} - \widehat{W}_{\text{old}}\right] = \frac{1}{\lambda} \cdot (\lambda \Delta) + \left(1 - \frac{1}{\lambda}\right) \cdot 0 = \Delta$$
   - **$\lambda\times$ Lower Added Noise & $\lambda\times$ Faster Re-Encoding:** Added quantization variance is only $\frac{1}{\lambda}\sigma_{\text{trellis}}^2$ (**8×–20× smaller than full re-quantization $\implies <0.2\text{–}0.5\text{ dB}$ SNR delta $\implies$ ZERO KL cliff!**), while running Beam-Viterbi on only $1/\lambda$ of tiles!
   - **0-RAM Master-Free Unlock (`Sparse-OverRelaxed-EXL3`):** Applying the $1/\lambda$-sparse $\lambda$-amplified commit directly to the per-step `dW_hat` requires **ZERO persistent residual buffer** — fitting **587B `Inkling-2-Small` in `147.8 GiB` with ZERO optimizer RAM**!

#### Solution B — `Online ReLoRA-EXL3` (`H-LoRA` + Trainable `suh`/`svh` + Over-Relaxed Sparse Commit) (`#54`)
- Keeps the continuous 1–3% update **live in-flight** during forward/backward via fast rotated-space H-LoRA + continuous `suh`/`svh` (completely bypassing the Voronoi trap during training $\implies$ matches BF16 convergence immediately while fitting 587B `Inkling-2-Small` in 189–201 GiB with zero NVMe!), and applies **Over-Relaxed Sparse Commit** (or SVD carry) at consolidation time so zero-adapter native EXL3 retains the full NLL gain with zero serving overhead!

### 5.6 Muon × EXL3: Exact Hadamard Commutativity & Isotropic Tile-Norm Synergy (`#57`)
Newton-Schulz orthogonalized updates (**Muon**, $\operatorname{NS}_k(M) \approx U V^T$) pair uniquely well with EXL3 and Over-Relaxed Sparse Trellis Commit for three exact mathematical reasons:

1. **Exact Hadamard-Basis Commutativity (Zero Extra Hadamards):**
   Every Newton-Schulz iteration applies an odd matrix polynomial $p(X) = a X + b X(X^T X) + c X(X^T X)^2$. Because $H_{128}$ is symmetric orthogonal ($H_{128}^T H_{128} = I$), any odd polynomial commutes identically with the two-sided Hadamard sandwich:
   $$\operatorname{NS}_k\!\big(H_{128}\, \widehat{M}\, H_{128}\big) \;\equiv\; H_{128}\, \operatorname{NS}_k(\widehat{M})\, H_{128}$$
   Running Newton-Schulz directly on rotated `dW_hat` (or its momentum buffer $\widehat{M}$) executes exact orthogonalized optimization in EXL3's unit-variance trellis space with **zero extra Hadamard transforms**.
2. **Isotropic Uniform $16\times 16$ Tile Norms (Ideal Partner for Over-Relaxed Sparse Commit):**
   Because $\operatorname{NS}_k(\widehat{M}) \approx \widehat{U}\widehat{V}^T$ equalizes all singular values to 1, the step $\Delta \widehat{W} = \eta_{\text{muon}} \operatorname{NS}_k(\widehat{M})$ has uniform entrywise RMS across the entire $K \times N$ matrix:
   $$\operatorname{RMS}_{\text{tile}}(\Delta \widehat{W}) \;\approx\; \frac{\eta_{\text{muon}}}{\sqrt{\max(K, N)}}$$
   Unlike SGD or AdamW (whose $16\times 16$ tiles exhibit 100× Frobenius-norm variance), Muon equalizes tile energy so a **single global over-relaxation factor $\lambda$** pushes **100% of selected $1/\lambda$-sparse tiles** cleanly past $1.5\,\sigma_{\text{trellis}}(K)$ without either stalling under-norm tiles inside Voronoi cells or over-amplifying outlier tiles past the `mul1` codebook range!
3. **Three 587B-Feasible Zero/Low-Memory Muon-EXL3 Variants (`<= 40–45 GiB` Headroom):**
   - **`Zero-Mom Muon + Over-Relaxed Sparse Commit`:** Computes $\operatorname{NS}_3(d\widehat{W}_e)$ on-the-fly per active expert inside `set_wgrad_hook` and commits $1/\lambda$-sparse tiles directly — **`0 B/param` persistent optimizer RAM** (fits 587B `Inkling-2-Small` in `147.8 GiB`!).
   - **`EF-Muon`:** Single INT8 momentum buffer (half AdamW RAM, hot-subset compatible) + Newton-Schulz + Over-Relaxed Sparse Commit.
   - **`Muon-ReLoRA-EXL3`:** Newton-Schulz orthogonalized updates on `r=16` `H-LoRA` adapters + trainable `suh`/`svh` + Over-Relaxed Sparse Commit (fits 587B inside `40–45 GiB` headroom).
   - *Empirical Stress Gate (`#57`):* Because unsmoothed Zero-Mom $\operatorname{NS}_3(d\widehat{W})$ can amplify noise along tiny singular directions under small/noisy low-LR (`1e-5..5e-5`) RLVR batches, all three Muon variants are benchmarked head-to-head against AdamW/Adafactor `Sparse-EF-EXL3` and `ReLoRA-EXL3` on BOTH `OLMoE-1B-7B` SFT AND Low-LR KL-Anchored RLVR!

---

## 6. Target Deployment Architecture: 96 GB VRAM + 128 GB SysRAM Memory Budget & Async Offload (`#24`)

A primary design goal of this system is enabling **high-quality, fast direct expert training of 120B–320B MoE models on single-GPU limited-VRAM / CPU-offloaded workstations** (target: **96 GB VRAM + 128 GB SysRAM = 224 GB total**, matching this G4 server profile).

### 6.1 Exact Analytical Memory Budget at 120B & 320B MoE Scale
Assuming ~24–34 GB reserved for activations, attention/embeddings/router, CUDA context, and OS, roughly **~190–200 GB** of combined VRAM + SysRAM is available for expert weights and optimizer states.

| Direct Expert Training Architecture | Weight Bytes/Param | Optimizer / Master / EF Bytes/Param | **Total Bytes/Param** | **120B MoE Footprint** | **320B MoE Footprint** | Fits 96 GB VRAM + 128 GB SysRAM (224 GB)? |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **BF16 Direct + FP32 AdamW** | 2.00 (BF16) | 12.00 (FP32 master + $m, v$) | **14.00 B/p** | 1,680 GB | 4,480 GB | **NO (7.5×–20× OOM)** |
| **BF16 Direct + 8-bit AdamW** | 2.00 (BF16) | 2.00 (8-bit $m, v$) | **4.00 B/p** | 480 GB | 1,280 GB | **NO (2.1×–5.7× OOM)** |
| **MXFP4/NVFP4 + FP8 (Master + 8-bit Adam)** | 0.53–0.56 (+1.0 FP8*) | 4.00–6.00 (BF16/FP32 master + 8b $m,v$) | **4.53–7.56 B/p** | 544–907 GB | 1,450–2,419 GB | **NO (2.4×–10.8× OOM)** |
| **MXFP4/NVFP4 + FP8 (Master-Free SR)** | 0.53–0.56 (+1.0 FP8*) | 0.00 | **0.53–1.56 B/p** | 64–187 GB | 170–499 GB | 120B only (or 320B w/o FP8 copy); severe E2M1 noise (`13.6 dB` MXFP4) |
| **Direct EXL3 `EF-EXL3` (3.0b + INT8 EF, lean opt)** | **0.375** | **~1.03** (INT8 blk-scaled $R$, no $v$) | **~1.41 B/p** | **~169 GB** | ~450 GB | **120B FITS** (trellis in 45 GB VRAM + $R$ in 124 GB SysRAM!) |
| **Direct EXL3 `EF-EXL3` (3.0b + INT4 EF, lean opt)** | **0.375** | **~0.53** (INT4 blk-scaled $R$) | **~0.91 B/p** | **~109 GB** | ~290 GB | **120B FITS EASILY** (with >110 GB headroom!) |
| **Online ReLoRA-EXL3 + Direct `suh`/`svh` (3.0b)** | **0.375** | **~0.03–0.07** (LoRA $A,B$ + Adam + `suh/svh`) | **~0.41–0.45 B/p** | **~49–54 GB** | **~131–144 GB** | **120B FITS 100% IN 96 GB VRAM! 320B FITS IN 224 GB!** |
| **Direct EXL3 Stochastic Beam-Viterbi (3.0b–3.5b)** | **0.375–0.438** | **~0.004** (`suh`/`svh` only) | **~0.38–0.44 B/p** | **~46–53 GB** | **~122–141 GB** | **120B FITS 100% IN 96 GB VRAM! 320B FITS IN 224 GB!** |

*\*If MXFP4/NVFP4 caches a separate FP8 backward weight copy, add `+1.0 B/p` to weight storage and PCIe traffic. Exact measured bytes/param, PCIe bandwidth (`56.79 GB/s` H2D, `101.56 GB/s` BiDir), and live 29B/587B offload timings are documented in [`BENCHMARKS.md`](./BENCHMARKS.md) and [`QUILL_INKLING2_INTEGRATION.md`](./QUILL_INKLING2_INTEGRATION.md).*

### 6.2 Async Double-Buffered Pinned-SysRAM Layer Offload & PCIe Amortization
When training 120B–320B MoEs with SysRAM offload (either streaming EXL3 trellises for 320B or streaming compressed residuals $R$ for 120B `EF-EXL3`):
1. **Single-Copy Compact PCIe Payload:** Because `exl3_grouped_gemm_fwd` and `exl3_grouped_dgrad` read the **identical** packed trellis `[E, K/16, N/16, 16*K_bpw]`, each layer transfer moves only **`0.375–0.4375 B/w`** (3.0–3.5 bpw) — **4.6×–5.3× less PCIe traffic than BF16**, **2.3×–2.7× less than FP8/INT8**, and **1.3×–3.6× less than MXFP4/NVFP4+FP8**.
2. **Double-Buffered Side-Stream Prefetch (`exl3_moe.py`):** While CUDA compute stream executes layer $\ell$, a dedicated copy stream asynchronously prefetches layer $\ell+1$'s pinned-SysRAM EXL3 trellis into an alternating GPU staging buffer (only 2 layers of staging VRAM resident at any moment!).
3. **Layer-Major Micro-Batching:** Processing $M$ micro-batches through a staged layer before evicting amortizes the one-time PCIe transfer cost by $M\times$, keeping GPU Tensor Cores compute-saturated even over PCIe Gen4/Gen5.
4. **Zero Cross-Layer `wgrad` Bloat (`exl3_grouped_wgrad`):** Weight gradients `[E, K, N]` are computed per-layer (or chunked across active experts), immediately consumed by the dirty-tile / error-feedback trellis update, and freed before moving to the next layer — keeping transient VRAM bounded to a single layer.

### 6.3 Ultra-Low-Bit Tier (1.0 / 1.5 / 2.0 bpw): Unlocking 320B–671B MoE Direct Training (`#36`)
ExLlamaV3 `mul1` natively supports ultra-low bitrates `K = 1.0` (`bits=1, half=false`, `16 uint16s/tile = 0.125 B/w`), `K = 1.5` (`bits=1, half=true`, `24 uint16s/tile = 0.1875 B/w`), and `K = 2.0` (`bits=2, half=false`, `32 uint16s/tile = 0.250 B/w`):
- **671B Frontier MoE Capacity (on 96 GB VRAM + 128 GB SysRAM = 224 GB Total):**
  - `1.0 bpw` (`0.125 B/w`): 120B MoE weights = **15.0 GB** · 320B = **40.0 GB** (100% GPU-resident!) · **671B DeepSeek-V3 = 83.9 GB** (fits inside 96 GB VRAM, leaving 128 GB SysRAM for residuals/activations!).
  - `1.5 bpw` (`0.1875 B/w`): 120B = **22.5 GB** · 320B = **60.0 GB** (100% GPU-resident!) · **671B = 125.8 GB** (fits cleanly inside 96 GB VRAM + 128 GB SysRAM!).
  - `2.0 bpw` (`0.250 B/w`): 120B = **30.0 GB** · 320B = **80.0 GB** (GPU-resident!) · **671B = 167.8 GB** (fits inside 96 GB VRAM + 128 GB SysRAM!).
- **4×–8× Faster Online Beam-Viterbi:** Because `K=1.0` has trellis branching factor $2^1 = 2$ (and `K=1.5` alternates $2/4$) vs $8\text{–}16$ at `3.0–4.0 bpw`, online Seeded Beam-Viterbi evaluates 4×–8× fewer candidate transitions per step!
- **Direct-Training Recovery Hypothesis:** Post-training quantization (PTQ) suffers steep distortion at 1.0–2.0 bpw (`11.65 dB` weight SNR at 2.0 bpw). Direct EXL3 QAT (`EF-EXL3` / `ReLoRA-EXL3` + trainable `suh`/`svh`) directly co-adapts the trellis bits and Hadamard scales to recover task NLL — evaluated empirically across `1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0 bpw` on `OLMoE-1B-7B-0924` in [`QUALITY_AND_CONVERGENCE.md`](./QUALITY_AND_CONVERGENCE.md).

---

## 7. Adaptation Baselines: PEFT Grouped LoRA & H-LoRA

For completeness and apples-to-apples comparison against QLoRA baselines, `exl3_moe.py` also supports:
- **Mode 1: Standard PEFT Grouped Expert LoRA:** $W_e^{\text{eff}} = W_e^{\text{EXL3}} + A_e B_e$ accelerated by our custom BF16 Tensor Core `csrc/fusion/grouped_lora.cu` kernel (`34–51.5×` faster than `torch._grouped_mm` at small ranks $r \le 64$, with zero padding waste).
- **Mode 2: Hadamard-Basis LoRA (`H-LoRA`) + Trainable `suh`/`svh`:**
  $$W_e^{\text{eff}} = \operatorname{diag}(s_{u,e})\, H_{128}\, \big(\widehat{W}_e + \widehat{A}_e \widehat{B}_e\big)\, H_{128}\, \operatorname{diag}(s_{v,e})$$
  with exact bijective conversion $A_e = \operatorname{diag}(s_{u,e}) H_{128} \widehat{A}_e$, $B_e = \widehat{B}_e H_{128} \operatorname{diag}(s_{v,e})$ and native zero-rotation trellis commit.

*All empirical benchmark latencies, dirty-tile re-encoding timings, SNR vs beam width $B$, `OLMoE-1B-7B-0924` direct training & QLoRA convergence curves, and `Inkling-2-Small` 587B Quill validation results are documented in [`BENCHMARKS.md`](./BENCHMARKS.md), [`QUALITY_AND_CONVERGENCE.md`](./QUALITY_AND_CONVERGENCE.md), and [`QUILL_INKLING2_INTEGRATION.md`](./QUILL_INKLING2_INTEGRATION.md).*
