// phoenix-npu-llm int8 weight tile -> bf16 for the prefill GEMM.
// Input: one 64 x 64 weight tile in the decode engine's int8 layout (gen_engine.q8_into): two halves of
// [32 rows x 64 int8 | the 32 rows' bf16 scales] = 2 x 2112 bytes; row = output channel n, one scale per row for this
// 64-k tile. The int8 bytes of a half are in mmul<2,8,8> tile order (4 nb, 8 kb, 8 k, 8 n): one 64-byte [8 k][8 n]
// tile per 8 rows x 8 k; the scales are in row order. Output: the bf16 tile w = q * s in the blocked layout mm.cc
// reads for a column-major B (mm_stream_dims b_col_maj, mac dims r,s,t = 4,8,4): [n/4][k/8][4 rows][8 k].
// Throughput layout: the 16 per-tile scale vectors [s_a x 8 | s_b x 8] of each half come from one 64-byte
// load and 7 interleave_zip shuffles into a 1 KB stack table, and the (half, nb, kb) loops are one flattened
// 64-iteration loop whose pointers the address unit walks (add_2d_byte), so it can be software-pipelined. The values
// are unchanged: to_float (int8 -> bf16, exact), one mul (q * s, exact in f32), one conv_even rounding to bf16.
#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie_kernel_utils.h"

// [rows 8 nb .. + 3 | rows 8 nb + 4 .. + 7] of one row group, each scale 8 times, from b = [s(8 nb + r) x 4, r < 8]
static inline void tab_group(const aie::vector<bfloat16, 32> b, bfloat16 *__restrict t) {
  const auto c = aie::interleave_zip(b, b, 4);
  aie::store_v(t, c.first.extract<16>(0));
  aie::store_v(t + 16, c.first.extract<16>(1));
  aie::store_v(t + 32, c.second.extract<16>(0));
  aie::store_v(t + 48, c.second.extract<16>(1));
}

// tab[64 g + 16 j .. 64 g + 16 j + 15] = [s(2 j) x 8 | s(2 j + 1) x 8] for row group g = 4 hf + nb (rows 8 nb .. 8 nb + 7
// of half hf, scales at byte 2112 hf + 2048): the scales of the two rows a 16-lane slice of one transposed tile holds.
// Doubling with interleave_zip: [s0 s1 ..] -> [s0 s0 s1 s1 ..] -> [s0 x 4 s1 x 4 ..] -> [s0 x 8 s1 x 8 ..].
static inline void scale_table(const int8_t *__restrict in, bfloat16 *__restrict tab) {
  for (int hf = 0; hf < 2; hf++) {
    const aie::vector<bfloat16, 32> s = aie::load_v<32>((const bfloat16 *)(in + 2112 * hf + 2048));
    const auto a = aie::interleave_zip(s, s, 1);                // rows 0..15, rows 16..31, each twice
    const auto b0 = aie::interleave_zip(a.first, a.first, 2);   // rows 0..7, rows 8..15, each 4 times
    const auto b1 = aie::interleave_zip(a.second, a.second, 2); // rows 16..23, rows 24..31, each 4 times
    bfloat16 *__restrict t = tab + 256 * hf;
    tab_group(b0.first, t);
    tab_group(b0.second, t + 64);
    tab_group(b1.first, t + 128);
    tab_group(b1.second, t + 192);
  }
}

extern "C" {

void q8_dequant(const bfloat16 *__restrict in_, bfloat16 *__restrict out) {
  aie::set_rounding(aie::rounding_mode::conv_even); // the core powers up truncating
  const int8_t *__restrict in = (const int8_t *)in_;
  alignas(aie::vector_decl_align) bfloat16 tab[512];
  scale_table(in, tab);
  // iteration i = 8 g + kb, g = 4 hf + nb: the tile (nb, kb) of half hf -> row groups 2 g and 2 g + 1, block kb
  const int8_t *__restrict q = in;  // 2112 hf + 64 (8 nb + kb) bytes
  const bfloat16 *__restrict t = tab; // 64 g
  bfloat16 *__restrict o = out;     // 512 g + 32 kb; the next row group at + 256
  dims_2d_t q_dims = dims_2d_from_steps(32, 64, 2112);
  dims_2d_t t_dims = dims_2d_from_steps(8, 0, 64 * sizeof(bfloat16));
  dims_2d_t o_dims = dims_2d_from_steps(8, 32 * sizeof(bfloat16), 512 * sizeof(bfloat16));
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_RANGE(64, 64)
  for (int i = 0; i < 64; i++) {
    const aie::vector<int8, 64> v = aie::load_v<64>(q); // [8 k][8 n]
    const aie::vector<int8, 64> vt = aie::transpose(v, 8, 8); // [8 n][8 k]: rows 0..3, then 4..7
    const aie::vector<bfloat16, 32> f0 = aie::to_float<bfloat16>(vt.extract<32>(0));
    const aie::vector<bfloat16, 16> r01 = aie::mul(f0.extract<16>(0), aie::load_v<16>(t)).to_vector<bfloat16>();
    const aie::vector<bfloat16, 16> r23 = aie::mul(f0.extract<16>(1), aie::load_v<16>(t + 16)).to_vector<bfloat16>();
    aie::store_v(o, aie::concat(r01, r23));
    const aie::vector<bfloat16, 32> f1 = aie::to_float<bfloat16>(vt.extract<32>(1));
    const aie::vector<bfloat16, 16> r45 = aie::mul(f1.extract<16>(0), aie::load_v<16>(t + 32)).to_vector<bfloat16>();
    const aie::vector<bfloat16, 16> r67 = aie::mul(f1.extract<16>(1), aie::load_v<16>(t + 48)).to_vector<bfloat16>();
    aie::store_v(o + 256, aie::concat(r45, r67));
    q = add_2d_byte(q, q_dims);
    t = add_2d_byte(t, t_dims);
    o = add_2d_byte(o, o_dims);
  }
}

} // extern "C"
