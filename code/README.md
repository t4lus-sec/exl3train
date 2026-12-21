# Verified Direct EXL3 MoE Training Codebase (`sm_120a` Blackwell)

This directory contains the complete, `@verifier`-tested source tree and locked JSON benchmark artifacts archived from `/content/exl3_train/` (excluding `_build/`, `__pycache__/`, `.pyc`, and `.so` binaries; all CUDA C++ extensions compile automatically on first import via PyTorch `cpp_extension.load` targeting `-gencode=arch=compute_120a,code=sm_120a` with CUDA 13.0 + `ninja`).

---

## Directory & File Index

### 1. Core `sm_120a` Grouped EXL3 GEMM Kernels (`csrc/core/`, `exl3_core.py`)
Pure-CUDA headers (zero PyTorch includes inside `.h`/`.cuh`/`.cu` kernels — portable directly into `inkd_v2`'s 16K prompt prefill; only `bindings.cpp` wraps PyTorch):
- `exl3_core.py` — Python API: `exl3_grouped_gemm_fwd`, `exl3_grouped_dgrad`, `exl3_grouped_mixed_k_fwd`, `exl3_grouped_mixed_k_dgrad`, `exl3_grouped_wgrad`, `quantize_rotated_acts`.
- `csrc/core/exl3_decode.cuh` — Zero-shift 2.75-ALU `mul1 -> int8` (`dp4a.u32.s32(w*0x83DCD12D, 0x40404040, -32576)` -> byte 1, 41.90 dB codebook SNR) and `mul1 -> fp8_e4m3` decoders + zero-SMEM 7-`SHFL`/4-`PRMT` in-register 16×16 transpose.
- `csrc/core/exl3_grouped_kernel.cuh` — Zero-materialization grouped `fwd` and zero-copy transposed `dgrad` kernels (`WARPS_M=1, WARPS_N=8`, 4-stage `cp.async`, `GROUP_M=8` L2 swizzle, inline SMEM prefix scan, fused 128-pt Sylvester Hadamard + optional `suh`/`svh` epilogue, zero spills, 2 CTAs/SM, 1D row & 2D per-128-block scales, mixed-`K` `tier_expert_ids` dispatch).
- `csrc/core/exl3_wgrad_kernel.cu` — V4.1 rotated-space full-rank `exl3_grouped_wgrad` (48 KB SMEM, 0 spills, 2 CTAs/SM, balanced `sqrt(r_m)` Q8 split scaling, expert-chunked low-VRAM `[expert_start, expert_end)`, in-place accumulate, optional fused 16×16 Frobenius `tile_norms`).
- `csrc/core/inst_k{1,15,2,25,3,35,4,5,6,8}.cu` — Parallel compilation units covering all 10 bitrates `{1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0}`.
- `csrc/core/exl3_params.h`, `csrc/core/exl3_inst_common.cuh`, `csrc/core/bindings.cpp`.

### 2. Fused MoE Non-GEMM Pipeline, Autograd Layers & Offload (`csrc/fusion/`, `exl3_moe.py`, `direct_commit.py`)
- `csrc/fusion/moe_fusion.cu` — 10 single-pass non-GEMM MoE CUDA kernels (`routing_finalize`, `fused_gather_had128_quant`, `fused_swiglu_had128_quant`, `fused_swiglu_bwd_had128_quant`, `fused_swiglu_bwd_sep_had128_quant`, `fused_weighted_scatter_fwd`, `fused_gather_bwd_reduce`, `fused_scatter_bwd_had128_quant`, `fused_expert_scale_{fwd,bwd}`, `had128_rows`) supporting `activation="silu" | "situ_softcap"` (`4.0, 25.0`, uncapped `sigmoid(g)`), zero-SMEM 2D per-128-block INT8/FP8 quantization, and `recomp_act_mode=3`.
- `csrc/fusion/grouped_lora.cu` — 3 custom BF16 Tensor Core small-rank grouped LoRA kernels (`r <= 64`, 34×–51.5× faster than `torch._grouped_mm` on `sm_120`).
- `csrc/fusion/fusion_ops.py`, `csrc/fusion/__init__.py`.
- `exl3_moe.py` — Differentiable `EXL3MoELayer` (`direct` / `hlora` / `peft`, trainable `suh`/`svh`, lossless `hlora_to_peft`/`peft_to_hlora`, streaming `set_wgrad_hook`), Quill `Inkling-2-Small` `EXL3SeparateMixedKMoELayer` (`Inkling2EXL3MoELayer`, `sigmoid_topk_router`, bit-exact `from_inkd_v2_state_dict` / `to_inkd_v2_state_dict`), and async double-buffered pinned-SysRAM `EXL3LayerOffloadManager`.
- `direct_commit.py` — `commit_rotated_delta_to_trellis`, `commit_lora_to_exl3_layer`, `commit_full_fp_delta_to_trellis`, and `ReLoRAEXL3Controller` (`residual_preserve="svd"` + Over-Relaxed Sparse Unbiased Commit `over_relax_lambda="auto"`).

### 3. Online GPU Trellis Re-Encoder & Direct EXL3 Training Optimizers (`csrc/trellis_train/`, `trellis_optimizer.py`)
- `csrc/trellis_train/beam_viterbi.cuh` — High-occupancy `sm_120a` Warp-Parallel Seeded Beam-Viterbi (`K in {1.0..4.0}`, `B in {8, 16, 32, 64, 128}`, 32-step centered boundary warmup + `LA=2` bridge, exact `self_mse=0.0` monotonic guard, dirty-tile bitmask) + Fused CUDA Over-Relaxed Sparse Unbiased Trellis Commit (`ORSC`).
- `csrc/trellis_train/ef_update.cu` — Fused SR-INT4 / SR-INT8 error-feedback residual update + `trellis_bcd` baseline.
- `csrc/trellis_train/inst_k{1,15,2,25,3,35,4}.cu`, `inst_common.cuh`, `launch_api.h`, `bindings.cpp`, `__init__.py`.
- `trellis_optimizer.py` — `ReLoRAEXL3Optimizer` (Adafactor/Muon/AdamW + scale-invariant `_build_scale_param_groups` + 0%-cliff SVD merges + single-pass `ORSC` native consolidation), `MuonEXL3Optimizer` (`zero_mom` 0 B/w + `expert_subsample="auto"`, `ef_muon`, `relora_muon`, `newton_schulz_batched`), `EFEXL3Optimizer` (GPU/SysRAM/Hot-Subset/NVMe), `PerStepDirectEXL3Optimizer`, `GaLoreEXL3Optimizer`, `inkling2_587b_memory_plan`, `export_inkd_v2_expert_tensors`.

### 4. Genuine EXL3 Fixtures & Strong Blackwell `sm_120` Baselines (`baselines/`)
- `baselines/exl3_fixtures.py` (+ `exl3_ref_bindings.cpp`) — Standalone ExLlamaV3 `mul1` CUDA quantizer/packer/reconstructor + exact FP32 Sylvester `H_128` oracle (`K in {1.0..8.0}`).
- `baselines/workloads.py` — 10 standard MoE workloads (`qwen3_30b_a3b`, `gemma4_26b_a4b`, `qwen35_35b_a3b`, `deepseek_v3_like`, `gpt_oss_120b`, `gpt_oss_120b_3072`, `mixtral_8x7b`, `olmoe_1b_7b`, `inkling2_small_587b`, `inkling2_small_587b_keff6`).
- `baselines/triton_quant_ops.py` & `baselines/competitors.py` — Authentic Blackwell `sm_120` baselines (`tl.dot_scaled` 980 TF MXFP4 & 970 TF NVFP4, 632 TF FP8, 626 TOPS INT8, fused zero-transpose FP4→FP8-T & SR-SGD, Triton grouped BF16 LoRA, `grouped-nf4-gemm`, `bitsandbytes`, Naive EXL3 QLoRA, BF16 `_grouped_mm`).
- `baselines/inkling2_fixtures.py`, `baselines/run_baseline_sweep.py`, `baselines/run_inkling2_baselines.py`.
- Archived baseline JSONs: `baselines/baseline_results.json`, `baselines/inkling2_baselines.json`.

### 5. Independent Verification, Parity, & Benchmark Suites (`tests/`, `eval/`)
- `tests/oracle_metrics.py`, `tests/test_exl3_parity.py` (Suites 1–5), `tests/test_quill_inkling2.py` (Quill Q1–Q5 + `inkd_v2` bit-exact loadback).
- Archived parity JSONs: `tests/parity_{all,core,fusion,competitors,trellis_train,quill_inkling2,quill_inkling2_q5}.json`.
- `eval/olmoe_data.py` (SHA-256 deterministic `OLMoE-1B-7B-0924` `gsm8k` & `wikitext2` loaders), `eval/timing_utils.py`, `eval/bench_h2h.py`, `eval/bench_offload_96_128.py`, `eval/bench_quill_inkling2.py`, `eval/train_quality_eval.py`, `eval/eval_quill_regimes.py`, `eval/eval_quill_native_kl_qat.py`.
- Archived eval JSONs: `eval/bench_h2h_{qlora_qm,qlora_dg,direct}.json`, `eval/bench_quill_inkling2.json`, `eval/bench_quill_inkling2_final.json`, `eval/offload_96_128.json`, `eval/offload_96_128_final.json`, `eval/olmoe_{direct_baselines,direct_exl3_hi,direct_exl3_final,matched_baselines_and_qlora,qlora_final}.json`, `eval/quill_3regimes_final.json`, `eval/quill_kl_qat_tuned.json`.

---

## Reproduction Commands

Set `PYTHONPATH` to the directory containing this code tree (e.g. `export PYTHONPATH=/content/exl3_train:$PYTHONPATH` or copy `code/` to `/content/exl3_train`) and ensure `/content/exl3_research/exllamav3` is present for `exl3_ref_ext` fixture quantization:

```bash
# 1. Full Numerical & Autograd Parity (Suites 1-5 + Quill Inkling-2 Q1-Q5)
CUDA_LAUNCH_BLOCKING=1 flock /tmp/gpu_bench.lock python3 tests/test_exl3_parity.py --suite all
CUDA_LAUNCH_BLOCKING=1 flock /tmp/gpu_bench.lock python3 tests/test_quill_inkling2.py

# 2. Locked Competitor Baselines & Inkling-2-Small 587B Baselines
flock /tmp/gpu_bench.lock python3 -m baselines.run_baseline_sweep
flock /tmp/gpu_bench.lock python3 -m baselines.run_inkling2_baselines

# 3. Locked Interleaved ABBA Head-to-Head Speed Benchmarks (Track 1 Direct & Track 2 QLoRA)
flock /tmp/gpu_bench.lock python3 eval/bench_h2h.py --track qlora --routing zipf
flock /tmp/gpu_bench.lock python3 eval/bench_h2h.py --track direct --routing zipf

# 4. 96 GB VRAM + 128 GB SysRAM Offload & Full-Scale 587B Inkling-2-Small Streaming
flock /tmp/gpu_bench.lock python3 eval/bench_offload_96_128.py
flock /tmp/gpu_bench.lock python3 eval/bench_quill_inkling2.py --include-hot-bv

# 5. Full 16-Layer OLMoE-1B-7B-0924 Direct Training (1.0-4.0 bpw), QLoRA, & Quill 3-Regime Evals
flock /tmp/gpu_bench.lock python3 eval/train_quality_eval.py --track direct --dataset gsm8k --steps 60 --eval-batches 24
flock /tmp/gpu_bench.lock python3 eval/train_quality_eval.py --track qlora --dataset gsm8k --steps 60 --eval-batches 24
flock /tmp/gpu_bench.lock python3 eval/eval_quill_regimes.py --regime all
flock /tmp/gpu_bench.lock python3 eval/eval_quill_native_kl_qat.py
```
