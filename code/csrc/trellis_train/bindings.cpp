#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include "launch_api.h"

namespace trellis_train {

void launch_ef_update_residual(
    int r_mode, int grad_scalar_code, void* r_dense, int8_t* r_int8, uint8_t* r_int4,
    half* r_scale, int8_t* m_int8, half* m_scale,
    const float* v_row, const float* v_col, const float* v_mean,
    const void* grad, const int32_t* counts, uint8_t* dirty_mask, float* tile_mse,
    float* tile_delta_sq,
    int total_tiles, int tk, int tn, int opt_mode, float lr, float beta1, float beta2,
    float eps, float tau_sq, float max_step_abs, uint32_t rng_seed, cudaStream_t stream);

void launch_unpack_compressed_residual(
    int r_mode, float* out, const int8_t* r_int8, const uint8_t* r_int4, const half* r_scale,
    int total_tiles, int tk, int tn, cudaStream_t stream);

void launch_pack_compressed_residual(
    int r_mode, int scalar_code, const void* in, int8_t* r_int8, uint8_t* r_int4, half* r_scale,
    int total_tiles, int tk, int tn, cudaStream_t stream);

} // namespace trellis_train

static int k_bpw_to_code(double K_bpw) {
    if (std::fabs(K_bpw - 1.0) < 1e-4) return 5;
    if (std::fabs(K_bpw - 1.5) < 1e-4) return 6;
    if (std::fabs(K_bpw - 2.0) < 1e-4) return 0;
    if (std::fabs(K_bpw - 2.5) < 1e-4) return 1;
    if (std::fabs(K_bpw - 3.0) < 1e-4) return 2;
    if (std::fabs(K_bpw - 3.5) < 1e-4) return 3;
    if (std::fabs(K_bpw - 4.0) < 1e-4) return 4;
    TORCH_CHECK(false, "Unsupported K_bpw=", K_bpw, "; expected one of {1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0}");
    return -1;
}

static int expected_u16_words(int k_code) {
    static constexpr int table[7] = {32, 40, 48, 56, 64, 16, 24};
    return table[k_code];
}

static int dtype_to_scalar_code(torch::ScalarType dt) {
    if (dt == torch::kBFloat16) return 0;
    if (dt == torch::kHalf)     return 1;
    if (dt == torch::kFloat32)  return 2;
    TORCH_CHECK(false, "Unsupported scalar dtype; expected bfloat16, float16, or float32");
    return -1;
}

static void dispatch_k(int k_code, const trellis_train::LaunchParams& p) {
    switch (k_code) {
        case 0: trellis_train::launch_beam_viterbi_k<0>(p); break;
        case 1: trellis_train::launch_beam_viterbi_k<1>(p); break;
        case 2: trellis_train::launch_beam_viterbi_k<2>(p); break;
        case 3: trellis_train::launch_beam_viterbi_k<3>(p); break;
        case 4: trellis_train::launch_beam_viterbi_k<4>(p); break;
        case 5: trellis_train::launch_beam_viterbi_k<5>(p); break;
        case 6: trellis_train::launch_beam_viterbi_k<6>(p); break;
        default: TORCH_CHECK(false, "Invalid k_code");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void beam_viterbi_reencode_cuda(
    torch::Tensor trellis,                      // [E, tk, tn, words] int16 contiguous (in/out)
    torch::Tensor W_target,                     // [E, K, N] bf16/fp16/fp32 contiguous
    double K_bpw,
    int beam_width,
    int lookahead,
    bool seeded,
    bool monotonic,
    double tau_sq,
    double dither_std,
    double temperature,
    int64_t rng_seed,
    c10::optional<torch::Tensor> dirty_mask,    // [E, tk, tn] uint8
    c10::optional<torch::Tensor> dirty_ids,     // [M_dirty] int32
    c10::optional<torch::Tensor> out_q,         // [E, K, N] same dtype as W_target
    c10::optional<torch::Tensor> stats          // [2] int32
) {
    const at::cuda::OptionalCUDAGuard guard(trellis.device());
    int k_code = k_bpw_to_code(K_bpw);
    TORCH_CHECK(trellis.is_cuda() && trellis.is_contiguous() && trellis.dim() == 4, "trellis must be 4D contiguous CUDA");
    TORCH_CHECK(trellis.scalar_type() == torch::kInt16 || trellis.scalar_type() == torch::kUInt16, "trellis must be int16/uint16");
    TORCH_CHECK(trellis.size(3) == expected_u16_words(k_code), "trellis last dim mismatch for K_bpw");
    TORCH_CHECK(W_target.is_cuda() && W_target.is_contiguous() && W_target.dim() == 3, "W_target must be 3D contiguous CUDA");

    int E = trellis.size(0);
    int tk = trellis.size(1);
    int tn = trellis.size(2);
    TORCH_CHECK(W_target.size(0) == E && W_target.size(1) == tk * 16 && W_target.size(2) == tn * 16, "W_target shape mismatch");
    int total_tiles = E * tk * tn;
    int num_launch = dirty_ids.has_value() ? (int)dirty_ids->numel() : total_tiles;

    trellis_train::LaunchParams p{};
    p.trellis = reinterpret_cast<uint16_t*>(trellis.data_ptr());
    p.dense = W_target.data_ptr();
    p.out_q = out_q.has_value() ? out_q->data_ptr() : nullptr;
    p.dirty_mask = dirty_mask.has_value() ? dirty_mask->data_ptr<uint8_t>() : nullptr;
    p.dirty_ids = dirty_ids.has_value() ? dirty_ids->data_ptr<int32_t>() : nullptr;
    p.stats = stats.has_value() ? stats->data_ptr<int32_t>() : nullptr;
    p.total_tiles = total_tiles;
    p.num_launch_tiles = num_launch;
    p.tk = tk;
    p.tn = tn;
    p.scalar_code = dtype_to_scalar_code(W_target.scalar_type());
    p.mode = 0;
    p.beam_width = beam_width;
    p.lookahead = lookahead;
    p.seeded = seeded;
    p.monotonic = monotonic;
    p.tau_sq = (float)tau_sq;
    p.dither_std = (float)dither_std;
    p.temperature = (float)temperature;
    p.overrelax_target_rms = 0.0f;
    p.overrelax_max_lam = 20.0f;
    p.tile_delta_sq = nullptr;
    p.rng_seed = (uint32_t)rng_seed;
    p.stream = at::cuda::getCurrentCUDAStream().stream();

    dispatch_k(k_code, p);
}

void ef_commit_tiles_cuda(
    torch::Tensor trellis,                      // [E, tk, tn, words] int16 (in/out)
    int r_mode,                                 // 1=dense, 2=int8, 3=int4
    c10::optional<torch::Tensor> r_dense,       // mode 1: [E, K, N] bf16/fp16/fp32 (in/out)
    c10::optional<torch::Tensor> r_int8,        // mode 2: [E, tk, tn, 256] int8 (in/out)
    c10::optional<torch::Tensor> r_int4,        // mode 3: [E, tk, tn, 128] uint8 (in/out)
    c10::optional<torch::Tensor> r_scale,       // mode 2/3: [E, tk, tn] fp16 (in/out)
    double K_bpw,
    int beam_width,
    int lookahead,
    bool seeded,
    bool monotonic,
    double tau_sq,
    double dither_std,
    double temperature,
    double overrelax_target_rms,
    double overrelax_max_lam,
    int64_t rng_seed,
    c10::optional<torch::Tensor> dirty_mask,
    c10::optional<torch::Tensor> dirty_ids,
    c10::optional<torch::Tensor> out_q,
    c10::optional<torch::Tensor> stats,
    c10::optional<torch::Tensor> tile_delta_sq
) {
    const at::cuda::OptionalCUDAGuard guard(trellis.device());
    int k_code = k_bpw_to_code(K_bpw);
    TORCH_CHECK(trellis.is_cuda() && trellis.is_contiguous() && trellis.dim() == 4);
    TORCH_CHECK(trellis.size(3) == expected_u16_words(k_code));
    TORCH_CHECK(r_mode >= 1 && r_mode <= 3, "r_mode must be 1 (dense), 2 (int8), or 3 (int4)");

    int E = trellis.size(0);
    int tk = trellis.size(1);
    int tn = trellis.size(2);
    int total_tiles = E * tk * tn;
    int num_launch = dirty_ids.has_value() ? (int)dirty_ids->numel() : total_tiles;

    trellis_train::LaunchParams p{};
    p.trellis = reinterpret_cast<uint16_t*>(trellis.data_ptr());
    p.mode = r_mode;
    if (r_mode == 1) {
        TORCH_CHECK(r_dense.has_value() && r_dense->is_contiguous());
        p.dense = r_dense->data_ptr();
        p.scalar_code = dtype_to_scalar_code(r_dense->scalar_type());
    } else if (r_mode == 2) {
        TORCH_CHECK(r_int8.has_value() && r_scale.has_value());
        p.r_int8 = r_int8->data_ptr<int8_t>();
        p.r_scale = reinterpret_cast<half*>(r_scale->data_ptr());
        p.scalar_code = 0; // bf16 for optional out_q
    } else {
        TORCH_CHECK(r_int4.has_value() && r_scale.has_value());
        p.r_int4 = r_int4->data_ptr<uint8_t>();
        p.r_scale = reinterpret_cast<half*>(r_scale->data_ptr());
        p.scalar_code = 0;
    }
    if (out_q.has_value()) {
        if (r_mode >= 2) TORCH_CHECK(out_q->scalar_type() == torch::kBFloat16, "out_q must be bf16 for compressed residual modes");
        p.out_q = out_q->data_ptr();
    }
    p.dirty_mask = dirty_mask.has_value() ? dirty_mask->data_ptr<uint8_t>() : nullptr;
    p.dirty_ids = dirty_ids.has_value() ? dirty_ids->data_ptr<int32_t>() : nullptr;
    p.stats = stats.has_value() ? stats->data_ptr<int32_t>() : nullptr;
    p.tile_delta_sq = tile_delta_sq.has_value() ? tile_delta_sq->data_ptr<float>() : nullptr;
    p.total_tiles = total_tiles;
    p.num_launch_tiles = num_launch;
    p.tk = tk;
    p.tn = tn;
    p.beam_width = beam_width;
    p.lookahead = lookahead;
    p.seeded = seeded;
    p.monotonic = monotonic;
    p.tau_sq = (float)tau_sq;
    p.dither_std = (float)dither_std;
    p.temperature = (float)temperature;
    p.overrelax_target_rms = (float)overrelax_target_rms;
    p.overrelax_max_lam = (float)overrelax_max_lam;
    p.rng_seed = (uint32_t)rng_seed;
    p.stream = at::cuda::getCurrentCUDAStream().stream();

    dispatch_k(k_code, p);
}

void trellis_bcd_cuda(
    torch::Tensor trellis,
    torch::Tensor W_target,
    double K_bpw,
    int sweeps
) {
    const at::cuda::OptionalCUDAGuard guard(trellis.device());
    int k_code = k_bpw_to_code(K_bpw);
    TORCH_CHECK(trellis.is_cuda() && trellis.is_contiguous() && trellis.dim() == 4);
    TORCH_CHECK(W_target.is_cuda() && W_target.is_contiguous() && W_target.dim() == 3);
    int E = trellis.size(0), tk = trellis.size(1), tn = trellis.size(2);
    int total_tiles = E * tk * tn;
    int sc = dtype_to_scalar_code(W_target.scalar_type());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    uint16_t* tptr = reinterpret_cast<uint16_t*>(trellis.data_ptr());
    switch (k_code) {
        case 0: trellis_train::launch_trellis_bcd_k<0>(tptr, W_target.data_ptr(), sc, total_tiles, tk, tn, sweeps, stream); break;
        case 1: trellis_train::launch_trellis_bcd_k<1>(tptr, W_target.data_ptr(), sc, total_tiles, tk, tn, sweeps, stream); break;
        case 2: trellis_train::launch_trellis_bcd_k<2>(tptr, W_target.data_ptr(), sc, total_tiles, tk, tn, sweeps, stream); break;
        case 3: trellis_train::launch_trellis_bcd_k<3>(tptr, W_target.data_ptr(), sc, total_tiles, tk, tn, sweeps, stream); break;
        case 4: trellis_train::launch_trellis_bcd_k<4>(tptr, W_target.data_ptr(), sc, total_tiles, tk, tn, sweeps, stream); break;
        case 5: trellis_train::launch_trellis_bcd_k<5>(tptr, W_target.data_ptr(), sc, total_tiles, tk, tn, sweeps, stream); break;
        case 6: trellis_train::launch_trellis_bcd_k<6>(tptr, W_target.data_ptr(), sc, total_tiles, tk, tn, sweeps, stream); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ef_update_residual_cuda(
    int r_mode,
    c10::optional<torch::Tensor> r_dense,
    c10::optional<torch::Tensor> r_int8,
    c10::optional<torch::Tensor> r_int4,
    c10::optional<torch::Tensor> r_scale,
    c10::optional<torch::Tensor> m_int8,
    c10::optional<torch::Tensor> m_scale,
    c10::optional<torch::Tensor> v_row,
    c10::optional<torch::Tensor> v_col,
    c10::optional<torch::Tensor> v_mean,
    torch::Tensor grad,
    c10::optional<torch::Tensor> counts,
    c10::optional<torch::Tensor> dirty_mask,
    c10::optional<torch::Tensor> tile_mse,
    c10::optional<torch::Tensor> tile_delta_sq,
    int opt_mode,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double tau_sq,
    double max_step_abs,
    int64_t rng_seed
) {
    const at::cuda::OptionalCUDAGuard guard(grad.device());
    TORCH_CHECK(grad.is_cuda() && grad.is_contiguous() && grad.dim() == 3);
    int E = grad.size(0), K = grad.size(1), N = grad.size(2);
    TORCH_CHECK(K % 16 == 0 && N % 16 == 0);
    int tk = K / 16, tn = N / 16, total_tiles = E * tk * tn;
    int gsc = dtype_to_scalar_code(grad.scalar_type());
    if (r_mode == 1) {
        TORCH_CHECK(r_dense.has_value() && r_dense->scalar_type() == grad.scalar_type(), "r_dense must match grad dtype");
    }
    trellis_train::launch_ef_update_residual(
        r_mode, gsc,
        r_dense.has_value() ? r_dense->data_ptr() : nullptr,
        r_int8.has_value() ? r_int8->data_ptr<int8_t>() : nullptr,
        r_int4.has_value() ? r_int4->data_ptr<uint8_t>() : nullptr,
        r_scale.has_value() ? reinterpret_cast<half*>(r_scale->data_ptr()) : nullptr,
        m_int8.has_value() ? m_int8->data_ptr<int8_t>() : nullptr,
        m_scale.has_value() ? reinterpret_cast<half*>(m_scale->data_ptr()) : nullptr,
        v_row.has_value() ? v_row->data_ptr<float>() : nullptr,
        v_col.has_value() ? v_col->data_ptr<float>() : nullptr,
        v_mean.has_value() ? v_mean->data_ptr<float>() : nullptr,
        grad.data_ptr(),
        counts.has_value() ? counts->data_ptr<int32_t>() : nullptr,
        dirty_mask.has_value() ? dirty_mask->data_ptr<uint8_t>() : nullptr,
        tile_mse.has_value() ? tile_mse->data_ptr<float>() : nullptr,
        tile_delta_sq.has_value() ? tile_delta_sq->data_ptr<float>() : nullptr,
        total_tiles, tk, tn,
        opt_mode, (float)lr, (float)beta1, (float)beta2, (float)eps, (float)tau_sq,
        (float)max_step_abs, (uint32_t)rng_seed,
        at::cuda::getCurrentCUDAStream().stream()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor unpack_compressed_residual_cuda(
    int r_mode,
    c10::optional<torch::Tensor> r_int8,
    c10::optional<torch::Tensor> r_int4,
    torch::Tensor r_scale
) {
    const at::cuda::OptionalCUDAGuard guard(r_scale.device());
    TORCH_CHECK(r_scale.dim() == 3 && r_scale.is_contiguous());
    int E = r_scale.size(0), tk = r_scale.size(1), tn = r_scale.size(2);
    auto out = torch::empty({E, tk * 16, tn * 16}, r_scale.options().dtype(torch::kFloat32));
    trellis_train::launch_unpack_compressed_residual(
        r_mode, out.data_ptr<float>(),
        r_int8.has_value() ? r_int8->data_ptr<int8_t>() : nullptr,
        r_int4.has_value() ? r_int4->data_ptr<uint8_t>() : nullptr,
        reinterpret_cast<const half*>(r_scale.data_ptr()),
        E * tk * tn, tk, tn,
        at::cuda::getCurrentCUDAStream().stream()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> pack_compressed_residual_cuda(
    torch::Tensor dense,
    int r_mode
) {
    const at::cuda::OptionalCUDAGuard guard(dense.device());
    TORCH_CHECK(dense.is_cuda() && dense.is_contiguous() && dense.dim() == 3);
    int E = dense.size(0), K = dense.size(1), N = dense.size(2);
    TORCH_CHECK(K % 16 == 0 && N % 16 == 0);
    int tk = K / 16, tn = N / 16;
    auto scale = torch::empty({E, tk, tn}, dense.options().dtype(torch::kHalf));
    int sc = dtype_to_scalar_code(dense.scalar_type());
    if (r_mode == 2) {
        auto q = torch::empty({E, tk, tn, 256}, dense.options().dtype(torch::kInt8));
        trellis_train::launch_pack_compressed_residual(
            2, sc, dense.data_ptr(), q.data_ptr<int8_t>(), nullptr,
            reinterpret_cast<half*>(scale.data_ptr()), E * tk * tn, tk, tn,
            at::cuda::getCurrentCUDAStream().stream()
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {q, scale};
    } else {
        auto q = torch::empty({E, tk, tn, 128}, dense.options().dtype(torch::kUInt8));
        trellis_train::launch_pack_compressed_residual(
            3, sc, dense.data_ptr(), nullptr, q.data_ptr<uint8_t>(),
            reinterpret_cast<half*>(scale.data_ptr()), E * tk * tn, tk, tn,
            at::cuda::getCurrentCUDAStream().stream()
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {q, scale};
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("beam_viterbi_reencode", &beam_viterbi_reencode_cuda, "Fast sm_120a Seeded Beam-Viterbi EXL3 re-encoder");
    m.def("ef_commit_tiles", &ef_commit_tiles_cuda, "Fused Error-Feedback Seeded Beam-Viterbi commit (dense/INT8/INT4)");
    m.def("trellis_bcd", &trellis_bcd_cuda, "Warp-parallel Trellis-BCD local window baseline");
    m.def("ef_update_residual", &ef_update_residual_cuda, "Fused compressed residual optimizer update + dirty mask");
    m.def("unpack_compressed_residual", &unpack_compressed_residual_cuda, "Unpack INT8/INT4 tile residual to FP32");
    m.def("pack_compressed_residual", &pack_compressed_residual_cuda, "Pack dense tensor to INT8/INT4 tile residual");
}
