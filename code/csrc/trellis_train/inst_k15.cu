#include "inst_common.cuh"
namespace trellis_train {
template void launch_beam_viterbi_k<6>(const LaunchParams& p);
template void launch_trellis_bcd_k<6>(uint16_t*, const void*, int, int, int, int, int, cudaStream_t);
}
