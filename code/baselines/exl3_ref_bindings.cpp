#include <torch/extension.h>
#include <pybind11/pybind11.h>

#include "quant/quantize.cuh"
#include "quant/pack.cuh"
#include "quant/frac.cuh"
#include "quant/reconstruct.cuh"
#include "quant/hadamard.cuh"
#include "quant/exl3_devctx.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("quantize_tiles", &quantize_tiles, "quantize_tiles");
    m.def("quantize_tiles_scratch", &quantize_tiles_scratch, "quantize_tiles_scratch");
    m.def("quantize_tiles_frac", &quantize_tiles_frac, "quantize_tiles_frac");
    m.def("decode", &decode, "decode");
    m.def("pack_trellis", &pack_trellis, "pack_trellis");
    m.def("unpack_trellis", &unpack_trellis, "unpack_trellis");
    m.def("pack_trellis_frac", &pack_trellis_frac, "pack_trellis_frac");
    m.def("unpack_trellis_frac", &unpack_trellis_frac, "unpack_trellis_frac");
    m.def("pack_signs", &pack_signs, "pack_signs");
    m.def("reconstruct", &reconstruct, "reconstruct");
    m.def("reconstruct_slice", &reconstruct_slice, "reconstruct_slice");
    m.def("reconstruct_had_slice", &reconstruct_had_slice, "reconstruct_had_slice");
    m.def("reconstruct_had_batch", &reconstruct_had_batch, "reconstruct_had_batch");
    m.def("reconstruct_batch", &reconstruct_batch, "reconstruct_batch");
    m.def("reconstruct_int8_slice", &reconstruct_int8_slice, "reconstruct_int8_slice");
    m.def("had_r_128", &had_r_128, "had_r_128");
    m.def("had_r_128_batch", &had_r_128_batch, "had_r_128_batch");
    m.def("had_r_128_quant_int8", &had_r_128_quant_int8, "had_r_128_quant_int8");
    m.def("had_r_128_dequant_int32", &had_r_128_dequant_int32, "had_r_128_dequant_int32");
    m.def("g_get_cc", &g_get_cc, "g_get_cc");
    m.def("g_get_num_sms", &g_get_num_sms, "g_get_num_sms");
    m.def("g_get_smem_max", &g_get_smem_max, "g_get_smem_max");
}
