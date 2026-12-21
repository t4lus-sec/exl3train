#include "exl3_inst_common.cuh"
namespace exl3_core {
template void launch_exl3_grouped_bitrate<5, false>(const GroupedExl3Params&, bool, bool, int, bool, cudaStream_t);
}
