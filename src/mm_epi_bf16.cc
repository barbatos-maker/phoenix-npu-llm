// phoenix-npu-llm: epilogue of the fused GEMM design. The f32 accumulator tile the
// matmul left (its blocked layout; the rounding is lane-wise so the layout carries over) is rounded once, to nearest
// even, into the bf16 output tile. Identity only: the prefill GEMM (prefill_gemm.py) applies no activation, so the
// LUT activations of the first version (GELU / SiLU through mm_activation_epilogue.cc and lut_based_ops) are gone,
// and with them the LUT wrapper (common/lut_kernel.cc) the build needed for them.
#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie_kernel_utils.h"

static inline aie::vector<bfloat16, 16> to_bf16_v16(aie::vector<float, 16> f) {
  aie::accum<accfloat, 16> a;
  a.from_vector(f);
  return a.template to_vector<bfloat16>();
}

extern "C" {

// Band form (the band GEMM of prefill_gemm.py): acc holds one band of rows of the output tile (n elements, a positive
// multiple of 16); its results go to out + off. The output tile's blocked layout is row-block major, so a band of rows
// is one contiguous run of it. A new name (the old mm_epi_f32_bf16 / mm_epi_f32_bf16_band also took an activation
// mode), so a design still built for the old signature fails to link instead of reading off from the mode slot.
void mm_epi_band_bf16(const float *__restrict acc, bfloat16 *__restrict out, int32_t n, int32_t off) {
  event0();
  const aie::rounding_mode saved = aie::get_rounding();
  aie::set_rounding(aie::rounding_mode::conv_even);
  auto it_in = aie::begin_restrict_vector<16>(acc);
  auto it_out = aie::begin_restrict_vector<16>(out + off);
  auto body = [&]() __attribute__((always_inline)) { *it_out++ = to_bf16_v16(*it_in++); };
  VERSIONED_LOOP(4, (uint32_t)n / 16, body);
  aie::set_rounding(saved);
  event1();
}

} // extern "C"
