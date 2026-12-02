// phoenix-npu-llm int4 (W4A16 g128) weight group -> bf16 for the prefill GEMM.
// Input: one 64-row x 128-k weight group in the decode engine's int4 layout (gen_engine.q4_into): two halves of
// [32 rows x 128 signed int4 | the 32 rows' bf16 scales] = 2 x 2112 bytes; row = output channel n, one scale per
// row for this 128-k group. The packed int4 bytes of a half are in mmul<2,8,8> tile order (4 nb, 16 kb, 8 k, 8 n):
// one 32-byte [8 k][8 n] tile per 8 rows x 8 k, element 2i in the low nibble of byte i and element 2i + 1 in the high
// nibble (the order aie::unpack(vector<int4, 64>) reads); the scales are in row order at bytes 2048 .. 2111, the same
// offset as the int8 layout. half selects the 64 k this call dequantizes: 0 -> kb 0..7, 1 -> kb 8..15.
// Output: the bf16 64 x 64 tile w = q * s in the blocked layout mm.cc reads for a column-major B (mm_stream_dims
// b_col_maj, mac dims r,s,t = 4,8,4): [n/4][k/8][4 rows][8 k], exactly as q8_dequant.cc writes it.
// Throughput layout: the scale vectors come from a stack table built with 7 interleave_zip shuffles per half
// (as in q8_dequant.cc), the (half, nb, kb) loops are one flattened 64-iteration loop walked by the address unit, and
// there is no int -> float conversion. For q in [-8, 7] the int16 0x4308 + q is the bf16 bit pattern of 136 + q
// exactly ([128, 143] is inside the binade [128, 256), whose step is 1), and one two-term mac computes
// (136 + q) * s + (-136) * s: both products are exact in f32 (at most 8 x 8 significant bits) and so is their sum
// q * s, so the one conv_even rounding to bf16 gives the bits of to_float(q) * s. Checked exhaustively over the 16 q
// and every normal bf16 s; the only difference is q = 0 with a negative s (a bias row): +0 instead of -0, which the
// matmul cannot see (its accumulator starts at +0, and +0 + -0 = +0).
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

// 16 lanes of q * s from f = bf16(136 + q) and the scales s: (136 + q) s + (-136) s in one mac, rounded once
static inline aie::vector<bfloat16, 16> dq16(v16bfloat16 f, v16bfloat16 m136, v16bfloat16 s) {
  return aie::vector<bfloat16, 16>(to_v16bfloat16(mul_elem_16_2(concat(f, m136), concat(s, s))));
}

// bf16(136 + q) for 32 int8 q in [-8, 7]: the int16 bit patterns 0x4308 + q
static inline aie::vector<bfloat16, 32> biased(aie::vector<int8, 32> q) {
  return aie::add(aie::unpack(q), (int16_t)0x4308).cast_to<bfloat16>();
}

extern "C" {

void q4_dequant(const bfloat16 *__restrict in_, bfloat16 *__restrict out, int half) {
  aie::set_rounding(aie::rounding_mode::conv_even); // the core powers up truncating
  const int8_t *__restrict in = (const int8_t *)in_;
  alignas(aie::vector_decl_align) bfloat16 tab[512];
  scale_table(in, tab);
  const v16bfloat16 m136 = aie::broadcast<uint16_t, 16>(0xC308).cast_to<bfloat16>(); // -136.0
  // iteration i = 8 g + kb, g = 4 hf + nb: the tile (nb, 8 half + kb) of half hf -> row groups 2 g, 2 g + 1, block kb
  const int8_t *__restrict q = in + 256 * half; // 2112 hf + 32 (16 nb + 8 half + kb) bytes
  const bfloat16 *__restrict t = tab;           // 64 g
  bfloat16 *__restrict o = out;                 // 512 g + 32 kb; the next row group at + 256
  dims_3d_t q_dims = dims_3d_from_steps(8, 32, 4, 512, 2112);
  dims_2d_t t_dims = dims_2d_from_steps(8, 0, 64 * sizeof(bfloat16));
  dims_2d_t o_dims = dims_2d_from_steps(8, 32 * sizeof(bfloat16), 512 * sizeof(bfloat16));
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_RANGE(64, 64)
  for (int i = 0; i < 64; i++) {
    // one 32-byte tile: 64 signed nibbles -> 64 int8 in [-8, 7], [8 k][8 n]
    const aie::vector<int8, 64> v = aie::unpack(aie::load_v<32>(q).cast_to<int4>());
    const aie::vector<int8, 64> vt = aie::transpose(v, 8, 8); // [8 n][8 k]: rows 0..3, then 4..7
    const aie::vector<bfloat16, 32> f0 = biased(vt.extract<32>(0));
    const aie::vector<bfloat16, 16> r01 = dq16(f0.extract<16>(0), m136, aie::load_v<16>(t));
    const aie::vector<bfloat16, 16> r23 = dq16(f0.extract<16>(1), m136, aie::load_v<16>(t + 16));
    aie::store_v(o, aie::concat(r01, r23));
    const aie::vector<bfloat16, 32> f1 = biased(vt.extract<32>(1));
    const aie::vector<bfloat16, 16> r45 = dq16(f1.extract<16>(0), m136, aie::load_v<16>(t + 32));
    const aie::vector<bfloat16, 16> r67 = dq16(f1.extract<16>(1), m136, aie::load_v<16>(t + 48));
    aie::store_v(o + 256, aie::concat(r45, r67));
    q = add_3d_byte(q, q_dims);
    t = add_2d_byte(t, t_dims);
    o = add_2d_byte(o, o_dims);
  }
}

} // extern "C"
