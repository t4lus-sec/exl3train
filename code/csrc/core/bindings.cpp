#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "exl3_params.h"

namespace exl3_core {

static int parse_k_halfbits(double K_bpw)
{
    int k2 = static_cast<int>(llround(K_bpw * 2.0));
    TORCH_CHECK(std::abs(K_bpw * 2.0 - static_cast<double>(k2)) < 1e-4,
                "Unsupported K_bpw=", K_bpw, " (must be in {1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8})");
    TORCH_CHECK(k2 == 2 || k2 == 3 || k2 == 4 || k2 == 5 || k2 == 6 || k2 == 7 || k2 == 8 || k2 == 10 || k2 == 12 || k2 == 16,
                "Unsupported K_bpw=", K_bpw, " (supported: 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8)");
    return k2;
}

static int select_bm(int T_cat, int E, bool block_scale, int bm_override)
{
    if (bm_override == 16 || bm_override == 32 || bm_override == 64 || bm_override == 128)
        return bm_override;
    if (E <= 0 || T_cat <= 0) return 64;
    double m_avg = static_cast<double>(T_cat) / static_cast<double>(E);
    if (m_avg <= 12.0) return 16;
    if (m_avg <= 36.0) return 32;
    if (block_scale)   return 64;
    if (m_avg <= 76.0) return 64;
    return 128;
}

static at::Tensor run_grouped_exl3(
    const at::Tensor& a_q,
    const at::Tensor& row_scales,
    const at::Tensor& trellis,
    const c10::optional<at::Tensor>& post_scale_opt,
    const at::Tensor& offsets,
    double K_bpw,
    int64_t out_dtype_code,
    bool apply_out_had,
    bool transposed,
    int64_t bm_override,
    const c10::optional<at::Tensor>& tier_expert_ids_opt,
    const c10::optional<at::Tensor>& out_opt)
{
    TORCH_CHECK(a_q.is_cuda() && row_scales.is_cuda() && trellis.is_cuda() && offsets.is_cuda(),
                "exl3_core: all tensors must be CUDA tensors");
    const at::cuda::OptionalCUDAGuard device_guard(a_q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int k2 = parse_k_halfbits(K_bpw);
    const int expected_tile_u16 = 8 * k2;  // 16 * K_bpw

    bool is_fp8 = false;
    if (a_q.scalar_type() == at::kChar)
        is_fp8 = false;
    else if (a_q.scalar_type() == at::kFloat8_e4m3fn)
        is_fp8 = true;
    else
        TORCH_CHECK(false, "exl3_core: x_q/dy_q must be torch.int8 or torch.float8_e4m3fn");

    TORCH_CHECK(trellis.scalar_type() == at::kShort || trellis.scalar_type() == at::kUInt16,
                "exl3_core: trellis must be int16 or uint16");
    TORCH_CHECK(row_scales.scalar_type() == at::kFloat, "exl3_core: row_scales must be float32");
    TORCH_CHECK(offsets.scalar_type() == at::kInt, "exl3_core: offsets must be int32");

    TORCH_CHECK(a_q.is_contiguous() && row_scales.is_contiguous() &&
                trellis.is_contiguous() && offsets.is_contiguous(),
                "exl3_core: all input tensors must be contiguous");

    TORCH_CHECK(a_q.dim() == 2, "exl3_core: a_q must be 2D [T_cat, K_red]");
    TORCH_CHECK(trellis.dim() == 4, "exl3_core: trellis must be 4D [E_tier, K/16, N/16, 16*K_bpw]");
    TORCH_CHECK(offsets.dim() == 1, "exl3_core: offsets must be 1D [E_total]");

    const int E_tier = static_cast<int>(trellis.size(0));
    const int E_total = static_cast<int>(offsets.size(0));
    const int K_orig = static_cast<int>(trellis.size(1) * 16);
    const int N_orig = static_cast<int>(trellis.size(2) * 16);
    const int T_cat  = static_cast<int>(a_q.size(0));
    const int K_red  = transposed ? N_orig : K_orig;
    const int N_out  = transposed ? K_orig : N_orig;

    const int32_t* tier_ids_ptr = nullptr;
    if (tier_expert_ids_opt.has_value() && tier_expert_ids_opt.value().defined())
    {
        const at::Tensor& tids = tier_expert_ids_opt.value();
        TORCH_CHECK(tids.is_cuda() && tids.is_contiguous() && tids.scalar_type() == at::kInt && tids.dim() == 1,
                    "exl3_core: tier_expert_ids must be 1D contiguous CUDA int32");
        TORCH_CHECK(tids.size(0) == E_tier,
                    "exl3_core: tier_expert_ids.size(0)=", tids.size(0), " must equal trellis.size(0)=", E_tier);
        tier_ids_ptr = tids.data_ptr<int32_t>();
    }
    else
    {
        TORCH_CHECK(E_tier == E_total,
                    "exl3_core: offsets.size(0)=", E_total, " must equal trellis.size(0)=", E_tier,
                    " when tier_expert_ids is not provided");
    }

    TORCH_CHECK(E_tier <= 1024, "exl3_core: E_tier <= 1024 supported in inline SMEM scan, got E_tier=", E_tier);
    TORCH_CHECK(trellis.size(3) == expected_tile_u16,
                "exl3_core: trellis.size(3)=", trellis.size(3), " != 16*K_bpw=", expected_tile_u16);
    TORCH_CHECK(K_orig % 128 == 0 && N_orig % 128 == 0,
                "exl3_core: K and N must be multiples of 128, got K=", K_orig, " N=", N_orig);
    TORCH_CHECK(a_q.size(1) == K_red,
                "exl3_core: a_q.size(1)=", a_q.size(1), " != expected reduction dim ", K_red);

    bool block_scale = false;
    if (row_scales.dim() == 1)
    {
        TORCH_CHECK(row_scales.size(0) == T_cat, "exl3_core: 1D row_scales must have shape [T_cat]");
        block_scale = false;
    }
    else if (row_scales.dim() == 2)
    {
        TORCH_CHECK(row_scales.size(0) == T_cat && row_scales.size(1) == K_red / 128,
                    "exl3_core: 2D row_scales must have shape [T_cat, K_red/128]");
        block_scale = true;
    }
    else
    {
        TORCH_CHECK(false, "exl3_core: row_scales must be 1D [T_cat] or 2D [T_cat, K_red/128]");
    }

    int scale_dtype = 0;
    bool post_scale_is_global = true;
    const void* post_scale_ptr = nullptr;
    if (post_scale_opt.has_value() && post_scale_opt.value().defined())
    {
        const at::Tensor& ps = post_scale_opt.value();
        TORCH_CHECK(ps.is_cuda() && ps.is_contiguous(), "exl3_core: post_scale must be contiguous CUDA");
        TORCH_CHECK(ps.dim() == 2 && ps.size(1) == N_out,
                    "exl3_core: post_scale must have shape [E_total or E_tier, N_out]");
        if (ps.size(0) == E_total)
            post_scale_is_global = true;
        else if (ps.size(0) == E_tier)
            post_scale_is_global = false;
        else
            TORCH_CHECK(false, "exl3_core: post_scale.size(0)=", ps.size(0),
                        " must match E_total=", E_total, " or E_tier=", E_tier);
        if (ps.scalar_type() == at::kBFloat16) scale_dtype = 1;
        else if (ps.scalar_type() == at::kHalf) scale_dtype = 2;
        else TORCH_CHECK(false, "exl3_core: post_scale must be bfloat16 or float16");
        post_scale_ptr = ps.data_ptr();
    }

    at::Tensor Y;
    int eff_out_dtype = static_cast<int>(out_dtype_code);
    if (out_opt.has_value() && out_opt.value().defined())
    {
        Y = out_opt.value();
        TORCH_CHECK(Y.is_cuda() && Y.is_contiguous() && Y.dim() == 2 &&
                    Y.size(0) == T_cat && Y.size(1) == N_out,
                    "exl3_core: out must be contiguous CUDA [T_cat, N_out]");
        if (Y.scalar_type() == at::kBFloat16) eff_out_dtype = 0;
        else if (Y.scalar_type() == at::kHalf) eff_out_dtype = 1;
        else if (Y.scalar_type() == at::kFloat) eff_out_dtype = 2;
        else TORCH_CHECK(false, "exl3_core: out must be bfloat16, float16, or float32");
    }
    else
    {
        at::ScalarType out_st;
        if (eff_out_dtype == 0)      out_st = at::kBFloat16;
        else if (eff_out_dtype == 1) out_st = at::kHalf;
        else if (eff_out_dtype == 2) out_st = at::kFloat;
        else TORCH_CHECK(false, "exl3_core: invalid out_dtype_code=", eff_out_dtype);
        Y = at::empty({T_cat, N_out}, a_q.options().dtype(out_st));
    }

    if (T_cat == 0 || E_tier == 0 || N_out == 0 || K_red == 0)
        return Y;

    GroupedExl3Params p{};
    p.A                    = reinterpret_cast<const uint8_t*>(a_q.data_ptr());
    p.row_scales           = row_scales.data_ptr<float>();
    p.trellis              = reinterpret_cast<const uint16_t*>(trellis.data_ptr());
    p.post_scale           = post_scale_ptr;
    p.offsets              = offsets.data_ptr<int32_t>();
    p.tier_expert_ids      = tier_ids_ptr;
    p.Y                    = Y.data_ptr();
    p.E_tier               = E_tier;
    p.T_cat                = T_cat;
    p.K_orig               = K_orig;
    p.N_orig               = N_orig;
    p.out_dtype            = eff_out_dtype;
    p.scale_dtype          = scale_dtype;
    p.apply_out_had        = apply_out_had;
    p.post_scale_is_global = post_scale_is_global;

    // Use E_total for m_avg estimation so mixed-K tiers select optimal BM for per-expert token count
    const int bm = select_bm(T_cat, E_total, block_scale, static_cast<int>(bm_override));

    switch (k2)
    {
        case 2:  launch_exl3_grouped_bitrate<1, false>(p, transposed, is_fp8, bm, block_scale, stream); break;
        case 3:  launch_exl3_grouped_bitrate<1, true >(p, transposed, is_fp8, bm, block_scale, stream); break;
        case 4:  launch_exl3_grouped_bitrate<2, false>(p, transposed, is_fp8, bm, block_scale, stream); break;
        case 5:  launch_exl3_grouped_bitrate<2, true >(p, transposed, is_fp8, bm, block_scale, stream); break;
        case 6:  launch_exl3_grouped_bitrate<3, false>(p, transposed, is_fp8, bm, block_scale, stream); break;
        case 7:  launch_exl3_grouped_bitrate<3, true >(p, transposed, is_fp8, bm, block_scale, stream); break;
        case 8:  launch_exl3_grouped_bitrate<4, false>(p, transposed, is_fp8, bm, block_scale, stream); break;
        case 10: launch_exl3_grouped_bitrate<5, false>(p, transposed, is_fp8, bm, block_scale, stream); break;
        case 12: launch_exl3_grouped_bitrate<6, false>(p, transposed, is_fp8, bm, block_scale, stream); break;
        case 16: launch_exl3_grouped_bitrate<8, false>(p, transposed, is_fp8, bm, block_scale, stream); break;
        default: TORCH_CHECK(false, "exl3_core: unsupported bitrate");
    }

    cudaError_t err = cudaPeekAtLastError();
    TORCH_CHECK(err == cudaSuccess, "exl3_core CUDA launch error: ", cudaGetErrorString(err));
    return Y;
}

at::Tensor exl3_grouped_gemm_fwd_op(
    const at::Tensor& x_q,
    const at::Tensor& row_scales,
    const at::Tensor& trellis,
    const c10::optional<at::Tensor>& svh,
    const at::Tensor& offsets,
    double K_bpw,
    int64_t out_dtype_code,
    bool apply_out_had,
    int64_t bm_override,
    const c10::optional<at::Tensor>& tier_expert_ids,
    const c10::optional<at::Tensor>& out)
{
    return run_grouped_exl3(x_q, row_scales, trellis, svh, offsets, K_bpw,
                            out_dtype_code, apply_out_had, false, bm_override,
                            tier_expert_ids, out);
}

at::Tensor exl3_grouped_dgrad_op(
    const at::Tensor& dy_q,
    const at::Tensor& row_scales,
    const at::Tensor& trellis,
    const c10::optional<at::Tensor>& suh,
    const at::Tensor& offsets,
    double K_bpw,
    int64_t out_dtype_code,
    bool apply_out_had,
    int64_t bm_override,
    const c10::optional<at::Tensor>& tier_expert_ids,
    const c10::optional<at::Tensor>& out)
{
    return run_grouped_exl3(dy_q, row_scales, trellis, suh, offsets, K_bpw,
                            out_dtype_code, apply_out_had, true, bm_override,
                            tier_expert_ids, out);
}

std::tuple<at::Tensor, c10::optional<at::Tensor>> exl3_grouped_wgrad_op(
    const at::Tensor& x_q,
    const at::Tensor& x_scales,
    const at::Tensor& dy_q,
    const at::Tensor& dy_scales,
    const at::Tensor& offsets,
    int64_t out_dtype_code,
    const c10::optional<at::Tensor>& out_opt,
    double alpha,
    int64_t expert_start,
    int64_t expert_end,
    bool return_tile_norms)
{
    TORCH_CHECK(x_q.is_cuda() && x_scales.is_cuda() && dy_q.is_cuda() &&
                dy_scales.is_cuda() && offsets.is_cuda(),
                "exl3_grouped_wgrad: all tensors must be CUDA tensors");
    const at::cuda::OptionalCUDAGuard device_guard(x_q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(x_q.scalar_type() == dy_q.scalar_type(),
                "exl3_grouped_wgrad: x_q and dy_q must have the same dtype (int8 or float8_e4m3fn)");
    bool is_fp8 = false;
    if (x_q.scalar_type() == at::kChar) is_fp8 = false;
    else if (x_q.scalar_type() == at::kFloat8_e4m3fn) is_fp8 = true;
    else TORCH_CHECK(false, "exl3_grouped_wgrad: x_q/dy_q must be int8 or float8_e4m3fn");

    TORCH_CHECK(x_scales.scalar_type() == at::kFloat && dy_scales.scalar_type() == at::kFloat,
                "exl3_grouped_wgrad: x_scales and dy_scales must be float32");
    TORCH_CHECK(offsets.scalar_type() == at::kInt, "exl3_grouped_wgrad: offsets must be int32");
    TORCH_CHECK(x_q.is_contiguous() && x_scales.is_contiguous() &&
                dy_q.is_contiguous() && dy_scales.is_contiguous() && offsets.is_contiguous(),
                "exl3_grouped_wgrad: all input tensors must be contiguous");

    TORCH_CHECK(x_q.dim() == 2 && dy_q.dim() == 2 && offsets.dim() == 1,
                "exl3_grouped_wgrad: invalid input dimensions");
    const int T_cat = static_cast<int>(x_q.size(0));
    const int K     = static_cast<int>(x_q.size(1));
    const int N     = static_cast<int>(dy_q.size(1));
    const int E     = static_cast<int>(offsets.size(0));
    TORCH_CHECK(dy_q.size(0) == T_cat, "exl3_grouped_wgrad: x_q and dy_q row mismatch");
    TORCH_CHECK(K % 128 == 0 && N % 128 == 0,
                "exl3_grouped_wgrad: K and N must be multiples of 128");

    bool block_x = false;
    if (x_scales.dim() == 1) {
        TORCH_CHECK(x_scales.size(0) == T_cat, "exl3_grouped_wgrad: 1D x_scales size mismatch");
    } else if (x_scales.dim() == 2) {
        TORCH_CHECK(x_scales.size(0) == T_cat && x_scales.size(1) == K / 128,
                    "exl3_grouped_wgrad: 2D x_scales must be [T_cat, K/128]");
        block_x = true;
    } else {
        TORCH_CHECK(false, "exl3_grouped_wgrad: x_scales must be 1D or 2D");
    }

    bool block_y = false;
    if (dy_scales.dim() == 1) {
        TORCH_CHECK(dy_scales.size(0) == T_cat, "exl3_grouped_wgrad: 1D dy_scales size mismatch");
    } else if (dy_scales.dim() == 2) {
        TORCH_CHECK(dy_scales.size(0) == T_cat && dy_scales.size(1) == N / 128,
                    "exl3_grouped_wgrad: 2D dy_scales must be [T_cat, N/128]");
        block_y = true;
    } else {
        TORCH_CHECK(false, "exl3_grouped_wgrad: dy_scales must be 1D or 2D");
    }

    const int e_start = static_cast<int>(expert_start);
    const int e_end   = (expert_end < 0) ? E : static_cast<int>(expert_end);
    TORCH_CHECK(e_start >= 0 && e_end >= e_start && e_end <= E,
                "exl3_grouped_wgrad: invalid expert range [", e_start, ", ", e_end, ") for E=", E);
    const int e_chunk = e_end - e_start;

    at::Tensor out;
    bool accumulate = false;
    int eff_out_dtype = static_cast<int>(out_dtype_code);
    if (out_opt.has_value() && out_opt.value().defined())
    {
        out = out_opt.value();
        TORCH_CHECK(out.is_cuda() && out.is_contiguous(), "exl3_grouped_wgrad: out must be contiguous CUDA");
        TORCH_CHECK(out.dim() == 3 && out.size(0) == e_chunk && out.size(1) == K && out.size(2) == N,
                    "exl3_grouped_wgrad: out must have shape [E_chunk, K, N]");
        if (out.scalar_type() == at::kBFloat16) eff_out_dtype = 0;
        else if (out.scalar_type() == at::kHalf) eff_out_dtype = 1;
        else if (out.scalar_type() == at::kFloat) eff_out_dtype = 2;
        else TORCH_CHECK(false, "exl3_grouped_wgrad: out must be bf16, fp16, or fp32");
        accumulate = true;
    }
    else
    {
        at::ScalarType out_st;
        if (eff_out_dtype == 0)      out_st = at::kBFloat16;
        else if (eff_out_dtype == 1) out_st = at::kHalf;
        else if (eff_out_dtype == 2) out_st = at::kFloat;
        else TORCH_CHECK(false, "exl3_grouped_wgrad: invalid out_dtype_code");
        out = at::empty({e_chunk, K, N}, x_q.options().dtype(out_st));
    }

    c10::optional<at::Tensor> norms_opt = c10::nullopt;
    float* norms_ptr = nullptr;
    if (return_tile_norms)
    {
        at::Tensor norms = at::empty({e_chunk, K / 16, N / 16}, x_q.options().dtype(at::kFloat));
        norms_ptr = norms.data_ptr<float>();
        norms_opt = norms;
    }

    if (e_chunk == 0 || K == 0 || N == 0)
        return {out, norms_opt};

    GroupedWgradParams p{};
    p.X            = reinterpret_cast<const uint8_t*>(x_q.data_ptr());
    p.x_scales     = x_scales.data_ptr<float>();
    p.dY           = reinterpret_cast<const uint8_t*>(dy_q.data_ptr());
    p.dy_scales    = dy_scales.data_ptr<float>();
    p.offsets      = offsets.data_ptr<int32_t>();
    p.out          = out.data_ptr();
    p.tile_norms   = norms_ptr;
    p.alpha        = static_cast<float>(alpha);
    p.E            = E;
    p.expert_start = e_start;
    p.expert_end   = e_end;
    p.T_cat        = T_cat;
    p.K            = K;
    p.N            = N;
    p.out_dtype    = eff_out_dtype;

    launch_exl3_grouped_wgrad(p, is_fp8, block_x, block_y, accumulate, return_tile_norms, stream);
    cudaError_t err = cudaPeekAtLastError();
    TORCH_CHECK(err == cudaSuccess, "exl3_grouped_wgrad CUDA launch error: ", cudaGetErrorString(err));
    return {out, norms_opt};
}

}  // namespace exl3_core

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("exl3_grouped_gemm_fwd", &exl3_core::exl3_grouped_gemm_fwd_op,
          "Zero-materialization grouped EXL3 forward GEMM with fused 128-pt output Hadamard + svh");
    m.def("exl3_grouped_dgrad", &exl3_core::exl3_grouped_dgrad_op,
          "Zero-materialization zero-copy transposed grouped EXL3 backward dgrad with fused 128-pt output Hadamard + suh");
    m.def("exl3_grouped_wgrad", &exl3_core::exl3_grouped_wgrad_op,
          "Grouped rotated-space weight gradient dW_hat = X_rot^T @ dY_rot on INT8/FP8 Tensor Cores with optional in-place accumulation, expert chunking, and fused 16x16 tile norms");
}
