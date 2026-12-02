// phoenix-npu-llm decode engine: the AIE core program (one source for every model gen_spec accepts). Derived from a
// model-specific first version (LFM3-1.7B only): the model's sizes, layer order and small-op set are
// compile-time constants (GK_*) that gen_spec.Plan.macros() derives from the model's config.json, so one source
// serves every model gen_spec accepts and each model gets its own compiled core program (16 KB program memory).
//
// Same machine as before: each lane (DDR read channel -> memtile -> two cores) streams one sequence of 4096-value
// bf16 objects and returns 64-value objects joined from the two cores' 32-value units; the residual stream stays
// in every core; values cross ops as bf16, norms / RoPE / softmax / SiLU in f32; the core powers up truncating, so
// every kernel that rounds sets conv_even. Attention: lane = (KV head, split of the cached positions), core = half
// of that KV head's query heads (GK_QPC each); the o_proj prologue merges the GK_S splits of every head.
//
// vexp16 and sexp16 below are adapted from mlir-aie's aie_kernels/common/exp_f32.h,
// Copyright (C) 2026 Advanced Micro Devices, Inc., SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception.
#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie_kernel_utils.h"
#include "common/bf16_limbs.h"
#include "common/exp_f32.h"

#ifndef GK_D
#error "compile with the GK_* constants from gen_spec.Plan.macros()"
#endif
// GK_B = 2 (batch knob): two sequences per run. Every weight tile multiplies both
// sequences' inputs (xl holds them side by side, stride st[S_XS]); the residual stream, part and the norm prologue
// are per sequence; each layer's mixer (attention / conv) runs once per sequence as its own phase; the down
// projection runs in GK_W2S K slices (row sums of the earlier slices wait in scr at GK_SCR_PA); a panel group's
// output units are staged in scr (GK_SCR_STG) and sent one after the other (d_out).
#ifndef GK_B
#define GK_B 1
#endif

#ifdef DEC_W8
#define KPO 128 // k per weight object: two 64 x 64 int8 tiles with their scales
#else
#define KPO 64 // one 64 x 64 bf16 tile
#endif
#define KT_D (GK_D / KPO)
#define KT_QD (GK_QD / KPO)
#define KT_FF (GK_FF / KPO)
// GK_FF_W2: the down projection's input width (without its bias object) when it is zero-padded past GK_FF (an int4
// down projection with GK_FF % 256 == 128, gen_spec.Plan.FF_W2); the host keeps the inputs past GK_FF zero
#ifndef GK_FF_W2
#define GK_FF_W2 GK_FF
#endif
// DEC_W4 (W4A16 g128, gen_spec.Plan.W4M): runs on the int8 engine; GK_W4_QKV / GK_W4_O / GK_W4_W13 / GK_W4_W2 /
// GK_W4_LM = 1 mark the matrices stored as int4 (256 k per object, st[S_FMT] = 1 in their phases); every other
// matrix (conv, a matrix whose K is not a multiple of 256, the LM head without GK_W4_LM) stays int8 (KPO = 128).
// GK_W4_ALL = 1: every matrix of the program is int4 (no conv layers), so the int8 GEMV branch is compiled out and
// st[S_FMT] is never read. GK_LM_HDRAIN = 1 (int4 LM head with host top-K rescoring): each core keeps the final
// normed hidden state before d_mid quantizes it, and one more phase after the LM head (K_HD) sends it from lane 0
#ifndef GK_W4_LM
#define GK_W4_LM 0
#endif
#ifndef GK_W4_ALL
#define GK_W4_ALL 0
#endif
#ifndef GK_LM_HDRAIN
#define GK_LM_HDRAIN 0
#endif
#ifdef DEC_W4
#ifndef DEC_W8
#error "DEC_W4 needs DEC_W8 (gen_spec.Plan.macros)"
#endif
#if !defined(GK_W4_QKV) || !defined(GK_W4_O) || !defined(GK_W4_W13) || !defined(GK_W4_W2)
#error "DEC_W4 needs GK_W4_QKV, GK_W4_O, GK_W4_W13 and GK_W4_W2 (gen_spec.Plan.macros)"
#endif
#if GK_W4_ALL && !(GK_W4_QKV && GK_W4_O && GK_W4_W13 && GK_W4_W2 && GK_W4_LM && !GK_HAS_CONV)
#error "GK_W4_ALL needs every matrix int4 and no conv layers (gen_spec.Plan.W4_ALL)"
#endif
#elif GK_W4_LM || GK_W4_ALL
#error "GK_W4_LM / GK_W4_ALL need DEC_W4 (gen_spec.Plan.macros)"
#endif
#if GK_LM_HDRAIN && !GK_W4_LM
#error "GK_LM_HDRAIN needs GK_W4_LM (gen_spec.Plan.HDRAIN)"
#endif
#if GK_FF_W2 != GK_FF && !(defined(DEC_W4) && GK_W4_W2 && GK_FF_W2 % 256 == 0 && GK_FF_W2 - GK_FF == 128)
#error "GK_FF_W2: only an int4 down projection is padded, by 128 to a multiple of 256 (gen_spec.Plan.FF_W2)"
#endif
// the format of the phase's matrix for d_tile / d_mid (DEC_W4); nothing to set when every matrix is int4
#if defined(DEC_W4) && !GK_W4_ALL
#define SET_FMT(v) (st[S_FMT] = (v))
#else
#define SET_FMT(v) ((void)0)
#endif
#define TK 64
#define HD GK_HD             // head size: 64 or 128
#define NH (GK_QD / HD)
#define QPK (2 * GK_QPC) // query heads per KV head
#define HC (HD / 64)     // 64-value chunks per head (the KV cache interleaves k and v by 64)
#define BP (4096 / (2 * HD)) // cached positions per block object (16 or 32)
// scores are q . k / sqrt(HD). Head 64: the 1/8 goes into q once (att_norm; exact, the scores come out the same
// bits). Head 128: 2^-3.5 is not a bf16, the 16 scores of a block are multiplied as a vector (softmax_fold)
#if GK_HD == 128
#define SCALE 0.08838834764831845f // 1 / sqrt(128)
#endif
// GK_SEXP = 1 (tune sexp): the softmax weights through the short exp (sexp16, about 1e-5) instead of the exact one
// (vexp16, ~420 cycles a call). A cache object brings BP / 16 blocks of 16 positions for each of the core's GK_QPC
// heads and every block of a head costs one exp; with 4 of them per object (head 64 and 2 heads per core: Llama)
// the exact exp keeps the core a little behind the arriving objects (Llama int8 at 6,000 positions: 15.6 instead of
// 16.4 tokens/s). Off by default: against the kernel before the block path, the logits differ by a standard
// deviation of 0.045 with the short exp and 0.015 - 0.02 without (changed order of the sums only); their own bf16
// step is 0.06 - 0.12 and the distance to the CPU reference stays the same either way
#ifndef GK_SEXP
#define GK_SEXP 0
#endif
// GK_RES32 = 1 (tune res32): the residual stream is kept in f32 in the cores (pro_res) instead of being rounded to
// bf16 at every add; twice the bytes for xres
#ifndef GK_RES32
#define GK_RES32 0
#endif
// GK_BQ / GK_BO / GK_B13 / GK_B2 = 1: the q|k|v(|g), o, gate|up or down matrix has a bias (linear-layer biases:
// Qwen2.5's q / k / v). A biased matrix has one more weight object per panel, behind its last input columns, whose
// first column is the bias; the GEMV input gets [1 0 0 ..] (KPO values) behind its last value and the tile loop
// runs one object longer. The 1 is written here after the norm prologue (q|k|v, gate|up: bias_in) and after the
// merged attention output (o); the down projection's arrives with its input (the host keeps it behind the MLP
// activations in DDR). Batched: the sequences' inputs are GK_XS_D / GK_XS_QD apart instead of GK_D / GK_QD
#ifndef GK_BQ
#define GK_BQ 0
#endif
#ifndef GK_BO
#define GK_BO 0
#endif
#ifndef GK_B13
#define GK_B13 0
#endif
#ifndef GK_B2
#define GK_B2 0
#endif
#define GK_BRES (GK_BQ | GK_B13)
#ifndef GK_XS_D
#define GK_XS_D GK_D
#endif
#ifndef GK_XS_QD
#define GK_XS_QD GK_QD
#endif
// GK_DN: the model's own hidden size when the engine runs it wider (zero channels up to 1024, gen_spec.Spec): what
// the norms' mean divides by
#ifndef GK_DN
#define GK_DN GK_D
#endif
#define NEG -1.0e30f
#define NOINL __attribute__((noinline))
// run once per phase / layer: compiled for size (program memory is 16 KB); the per-tile and per-block code is not
#define COLD __attribute__((noinline, minsize))
#define COLDX __attribute__((minsize))
// combine at minsize for conv builds and all int8 builds (program memory); bf16 builds without conv keep it
// compiled for speed. Both combine branches walk heads with counters, no integer division (the division form
// tripped a Peano backend error, G_BITREVERSE not legal, at minsize with head size 64)
#if GK_HAS_CONV || defined(DEC_W8)
#define COLD_COMBINE COLD
#else
#define COLD_COMBINE NOINL
#endif
// per-block / per-panel helpers that are large (vexp16, softmax_fold): compiled for speed, except in builds tight on
// 16 KB program memory (conv builds with batch 2 or w8, w8 batch 2 with split-KV combine, and every w4 build); the
// panel row sums of every batched build are compiled for size too (ROWS_ATTR)
#ifndef GK_B
#define GK_B 1
#endif
#if (GK_HAS_CONV && (GK_B > 1 || defined(DEC_W8))) || (GK_B > 1 && defined(DEC_W8) && GK_S > 1) || defined(DEC_W4)
#define HOT_BIG COLD
#else
#define HOT_BIG NOINL
#endif
#if GK_B > 1
#define ROWS_ATTR COLD
#else
#define ROWS_ATTR NOINL
#endif
#define LCH (GK_D / 8)  // conv channels per lane
#define CPC (GK_D / 16) // conv channels per core
#define YU (CPC / 64)   // conv: 64-value units per core and slot
#define NSL (GK_CONV_L - 1)
#define OU (GK_QPC * HC)         // o units (64 values) of the core's heads
#define ATT_NOUT (OU + 1)        // + the [m l] unit

typedef aie::vector<bfloat16, 16> Vb16;
typedef aie::accum<accfloat, 16> AccF16;

// st[] (int32), per core. The core program reads S_NIN .. S_NOUT as loop counts.
#define S_NIN 0
#define S_NIN2 1
#define S_NOBJ 2
#define S_PPO 3
#define S_KTI 4
#define S_NOUT 5
#define S_KIND 6
#define S_IDX 7
#define S_U 8
#define S_K 9
#define S_FIRST 10
#define S_PP 11   // phase within the layer
#define S_L 12
#define S_HH 13
#define S_EPI 14
#define S_P0 15
#define S_LO 16
#define S_HI 17
#define S_XS 18   // batched: per-sequence stride of the GEMV inputs in xl
#define S_W2H 19  // batched down projection: 1 = first K slice (keep row sums), 3 = middle slice (add and keep),
                  // 2 = last slice (add and finish)
#define S_PAN 20  // panel counter within the phase (w2 halves)
#define S_NACC 21 // loop count: panel groups without output (first K half)
#define S_EMIT 22 // batched: staged unit sent next
#define S_NEMIT 23 // loop count: units sent from scr per panel group. GK_B = 1: 1 in the LM head (its second unit),
                   // else 0. Batched: GK_B, 2 GK_B in the LM head, 0 before the last K slice of the down projection
#define S_LAY 24  // layer of the next phase (GK_NL: the LM head)
#define S_FMT 25  // W4A16 (DEC_W4): 0 = int8 g64 (KPO 128), 1 = int4 g128 (KPO 256)

enum { K_RES = 1, K_COPY1, K_COPY2, K_COMB, K_CONV, K_ATT, K_HD }; // K_HD: GK_LM_HDRAIN's phase after the LM head

// attention scratch (bf16 offsets into scr); f32 arrays stay on 64-byte boundaries
#define A_CS 0                                 // cos_hi cos_lo sin_hi sin_lo (HD/2 each)
#define A_Q 256                                // this core's query heads, normed and rotated
#define A_K (A_Q + GK_QPC * HD)                // current key
#define A_V (A_K + HD)                         // current value
#define A_G (A_V + HD)                         // the heads' gate inputs
#define A_O (A_G + 32)                         // output (sized for at least 2 HD values)
#define A_ACC (A_O + (GK_QPC * HD > 2 * HD ? GK_QPC * HD : 2 * HD)) // f32 heads x HD
#define A_ML (A_ACC + 2 * GK_QPC * HD)         // f32 m l per head (16 floats, then zeros: att_norm)
#define A_S (A_ML + 32)                        // f32 16 scores (+ 3 x 16 of scratch for scores16)
// A_ML holds 16 floats: m l of at most 8 heads per core. More would run into A_S, which scores16 overwrites
#if GK_QPC > 8
#error "GK_QPC > 8: the softmax state at A_ML holds m l of at most 8 query heads per core"
#endif

// conv scratch (bf16 offsets)
#define C_B 0
#define C_C CPC
#define C_X (2 * CPC)
#define C_S (3 * CPC)          // state, NSL slots (oldest first) x CPC
#define C_Y (C_S + NSL * CPC)
#define C_NS (C_Y + CPC)       // new state

static const int8_t LAYER_CONV[GK_NL] = GK_KINDS;
static const int16_t NOBJ_MAT1_CONV[8] = GK_NOBJ_MAT1_CONV;
static const int16_t NOBJ_MAT1_ATT[8] = GK_NOBJ_MAT1_ATT;
static const int16_t NOBJ_OUT[8] = GK_NOBJ_OUT;
static const int16_t NOBJ_W13[8] = GK_NOBJ_W13;
static const int16_t NOBJ_W2[8] = GK_NOBJ_W2;
static const int16_t NOBJ_LM[8] = GK_NOBJ_LM;

static inline void rnd() { aie::set_rounding(aie::rounding_mode::conv_even); }

static inline Vb16 to_bf(AccF16 a) { return a.to_vector<bfloat16>(); }

static inline Vb16 bf_of(const float *__restrict v) {
  AccF16 a;
  a.from_vector(aie::load_v<16>(v));
  return to_bf(a);
}

static inline v32bfloat16 scal_limbs(float f) { return limbs(broadcast_to_v16accfloat(f)); }

// exp of 16 floats in place: Taylor to r^6, no NaN lanes, below -87.3 -> 0. Callers keep x <= 80
// (SiLU and expf_s cap it, softmax passes s - m <= 0), so there is no overflow lane (no check: smaller code)
static HOT_BIG void vexp16(float *__restrict v) {
  constexpr unsigned W = 16;
  using acc_t = AccF16;
  using f_t = aie::vector<float, W>;
  auto acc = [](float c) { return acc_t(aie::broadcast<float, W>(c)); };
  acc_t x;
  x.from_vector(aie::load_v<16>(v));
  const f_t xv = x.to_vector<float>();
  const auto xi = xv.cast_to<int32_t>();
  const auto below = aie::gt(xi.cast_to<uint32_t>(), aie::broadcast<float, W>(-87.33654f).cast_to<uint32_t>());
  const f_t magic = aie::broadcast<float, W>(12582912.0f);
  const f_t t = mul_limbs(bf16_limbs(x), bf16_limbs(acc(1.44269504f))).to_vector<float>();
  const f_t tm = aie::add(t, magic);
  const aie::vector<bfloat16, W> k = acc_t(aie::sub(tm, magic)).to_vector<bfloat16>();
  const acc_t r = aie::sub(aie::sub(x, mul_limbs(bf16_limbs(acc(0.693145751953125f)), k)),
                           mul_limbs(bf16_limbs(acc(1.42860677e-6f)), k));
  const Limbs<W> rl = bf16_limbs(r);
  // Horner steps p = p r + c, rolled over a coefficient table: one copy of the limb multiply in program memory
  // instead of six (the same operations in the same order, so the same bits as the unrolled list)
  static const float EXP_C[6] = {1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f};
  acc_t p = acc(1.0f / 720);
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < 6; i++)
    p = aie::add(mul_limbs(bf16_limbs(p), rl), acc(EXP_C[i]));
  const auto k_int = aie::sub(tm.cast_to<int32_t>(), aie::broadcast<int32_t, W>(0x4b400000));
  f_t e = aie::add(p.to_vector<float>().cast_to<int32_t>(), aie::mul(k_int, int32_t(1 << 23)).to_vector<int32_t>())
              .cast_to<float>();
  e = aie::select(e, aie::zeros<float, W>(), below);
  aie::store_v(v, e);
}

// an integer that orders like the float (sign-magnitude -> two's complement): float compares and multiplies of
// single values are library calls on this core (1 KB of program memory), so compares go through this in the
// scalar integer unit and multiplies through mulf
static inline int32_t fkey(float f) {
  const int32_t x = __builtin_bit_cast(int32_t, f);
  return x < 0 ? (int32_t)(0x80000000u - (uint32_t)x) : x;
}

static inline bool fgt(float a, float b) { return fkey(a) > fkey(b); }

// in-place 16-lane f32 product a[i] *= b[i] via bf16 limbs, as mul_limbs(a, b) (operand order kept: mul_limbs
// sums its partial products in a fixed order, so a * b and b * a can round apart). Pointer form avoids vector ABI
// spills and keeps mulf / vrecip16 / combine from each inlining the limb-multiply expansion; a == b is allowed
static COLD void vmul16(float *a, const float *b) {
  aie::store_v(a, mul_limbs(bf16_limbs(AccF16(aie::load_v<16>(a))), bf16_limbs(AccF16(aie::load_v<16>(b))))
                      .to_vector<float>());
}

// a * b in limbs: correctly rounded or 1 ulp off; exact when b is a power of two
static COLD float mulf(float a, float b) {
  alignas(64) float va[16], vb[16];
  aie::store_v(va, aie::broadcast<float, 16>(a));
  aie::store_v(vb, aie::broadcast<float, 16>(b));
  vmul16(va, vb);
  return va[0];
}

static COLD float expf_s(float x) {
  if (fgt(x, 60.0f)) // exp(-g), very negative gate: l * (1 + exp(60)) stays finite (recip of infinity is NaN)
    x = 60.0f;
  alignas(64) float v[16];
  aie::store_v(v, aie::zeros<float, 16>());
  v[0] = x;
  vexp16(v);
  return v[0];
}

// 1 / sqrt(mean(x^2) + eps) over n bf16 values (n = HD or GK_D), as [hi | lo] limbs
static COLD v32bfloat16 inv_rms_of(const bfloat16 *__restrict x, int n) {
  v16accfloat s0 = broadcast_to_v16accfloat(0.0f), s1 = broadcast_to_v16accfloat(0.0f);
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < n; i += 64) {
    v32bfloat16 a = aie::load_v<32>(x + i);
    v32bfloat16 b = aie::load_v<32>(x + i + 32);
    s0 = mac_elem_16_2(a, a, s0);
    s1 = mac_elem_16_2(b, b, s1);
  }
  float ss = aie::reduce_add(aie::add(AccF16(s0), AccF16(s1)).to_vector<float>());
  float m = mulf(ss, n == HD ? (1.0f / HD) : (1.0f / GK_DN)) + GK_EPS;
  return inv_sqrt_limbs(broadcast_to_v16accfloat(m));
}

// 1 / x for x > 0, as (1 / sqrt(x))^2 (no soft-float divide in the program)
static COLD float recip(float x) {
  const v32bfloat16 r = inv_sqrt_limbs(broadcast_to_v16accfloat(x));
  const v16bfloat16 zero = bf16_lanes(0);
  v16accfloat sq = mul_elem_16_2(r, bf16_pair(limb(r, 0), limb(r, 0)));
  sq = mac_elem_16_2(bf16_pair(limb(r, 1), zero), bf16_pair(limb(r, 0), zero), sq);
  return ::aie::vector<float, 16>(v16float(sq))[0];
}

// 1 / x in 16 lanes, each lane on its own, for x in [1, 1 + e^80], f32-accurate to about 2^103 (inv_sqrt_limbs
// seeds every lane from lane 0). Seed 0x7EF311C3 - bits(x), an integer subtract (no shift), 5 % off at most;
// then three Newton steps y = y (2 - x y) with the products in limbs: 5e-2 -> 2.6e-3 -> 7e-6 -> 1.5e-7 (2 f32
// ulps up to ~2^103). The form keeps every product near y: y + y (1 - x y) would flush the correction above
// 2^100. Above ~2^103, y drops below 2^-103 where split3 loses low limbs; at the SiLU cap x <= 1 + e^80 (~2^115.4)
// the error stays <= 9.5e-4 (silu is below 1e-30 and within 1 bf16 ulp). In place through a pointer, like vexp16:
// one minsize copy shared by silu_mul16 and combine, no vector arguments or results
static COLD void vrecip16(float *__restrict v) {
  const aie::vector<float, 16> x = aie::load_v<16>(v);
  alignas(64) float y[16], t[16];
  aie::store_v(y, aie::sub(aie::broadcast<int32_t, 16>(0x7EF311C3), x.cast_to<int32_t>()).cast_to<float>());
  const AccF16 two(aie::broadcast<float, 16>(2.0f));
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < 3; i++) {
    aie::store_v(t, x);
    vmul16(t, y); // x y
    aie::store_v(t, aie::sub(two, AccF16(aie::load_v<16>(t))).to_vector<float>()); // 2 - x y, as an accumulator sub
    vmul16(y, t); // y (2 - x y)
  }
  aie::store_v(v, aie::load_v<16>(y));
}

static inline Vb16 scale16(Vb16 x, v32bfloat16 r) { return Vb16(to_v16bfloat16(mul_elem_16_2(bf16_pair(x, x), r))); }

// out[0..n) = bf16(w * bf16(x * r)): RMSNorm's last two steps
static COLD void norm_apply(const bfloat16 *__restrict x, const bfloat16 *__restrict w, bfloat16 *__restrict out, int n,
                             v32bfloat16 r) {
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < n; i += 16)
    aie::store_v(out + i, to_bf(aie::mul(aie::load_v<16>(w + i), scale16(aie::load_v<16>(x + i), r))));
}

#ifndef DEC_W8
static ROWS_ATTR void row_sums16(const float *__restrict part, float *__restrict s) {
  AIE_LOOP_NO_UNROLL
  for (int j = 0; j < 16; j++)
    s[j] = aie::reduce_add(aie::load_v<16>(part + j * 16));
}
#endif

// acc (HD f32) * f into acc_out (f32) or else bf_out (bf16)
static COLD void acc_mul(const float *__restrict acc, float f, float *__restrict acc_out, bfloat16 *__restrict bf_out) {
  v32bfloat16 cl = scal_limbs(f);
  const Vb16 zero = aie::zeros<bfloat16, 16>();
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < HD; i += 16) {
    AccF16 av;
    av.from_vector(aie::load_v<16>(acc + i));
    v32bfloat16 al = limbs(v16accfloat(av));
    v16accfloat r = mul_elem_16_2(al, bf16_pair(limb(cl, 0), limb(cl, 0)));
    r = mac_elem_16_2(bf16_pair(limb(al, 0), zero), bf16_pair(limb(cl, 1), zero), r);
    if (acc_out)
      aie::store_v(acc_out + i, AccF16(r).to_vector<float>());
    else
      aie::store_v(bf_out + i, Vb16(to_v16bfloat16(r)));
  }
}

static COLD void copy_bf(const bfloat16 *__restrict src, bfloat16 *__restrict d, int n) {
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < n; i += 32)
    aie::store_v(d + i, aie::load_v<32>(src + i));
}

#if GK_BRES || GK_BO
// the bias object's input length, fixed at compile time. DEC_W4: 256 where a biased matrix of the phase kind is int4,
// else KPO. KB_RES (q|k|v, gate|up, and the LM head and conv phases, all K_RES) is gen_spec's max(KB qkv, KB w13) =
// GK_XS_D - GK_D: an int8 matrix's phase that writes 256 zeros only fills its own sequence's slot padding (B > 1)
// or the spent residual copy at GK_XL_V = GK_D (B = 1), past the KPO values its tile loop reads. KB_O = GK_XS_QD - GK_QD
#ifdef DEC_W4
#define KB_RES (((GK_BQ && GK_W4_QKV) || (GK_B13 && GK_W4_W13)) ? 256 : KPO)
#define KB_O ((GK_BO && GK_W4_O) ? 256 : KPO)
#else
#define KB_RES KPO
#define KB_O KPO
#endif
// one call site (only GK_BRES or only GK_BO): inlined there; two: one shared copy
#if GK_BRES && GK_BO
#define BIAS_ATTR COLD
#else
#define BIAS_ATTR inline __attribute__((always_inline))
#endif
#if GK_BRES && GK_BO && KB_RES != KB_O
// the input of a bias object: 1 0 0 .. (n values: KB_RES or KB_O)
static BIAS_ATTR void bias_in(bfloat16 *__restrict x, int n) {
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < n; i += 16)
    aie::store_v(x + i, aie::zeros<bfloat16, 16>());
  *(uint16_t *)x = 0x3f80; // 1.0
}
#define BIAS_IN(x, n) bias_in(x, n)
#else
// the input of a bias object: 1 0 0 .. (the one length of KB_RES / KB_O in use)
static BIAS_ATTR void bias_in(bfloat16 *__restrict x) {
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < (GK_BRES ? KB_RES : KB_O); i += 16)
    aie::store_v(x + i, aie::zeros<bfloat16, 16>());
  *(uint16_t *)x = 0x3f80; // 1.0
}
#define BIAS_IN(x, n) bias_in(x)
#endif
#endif

// ---- attention helpers (head size HD = 64 or 128) ----

// x (HD) = rope(w * norm(x)) (or rope(x) without q/k norm), in place; cs = cos_hi | cos_lo | sin_hi | sin_lo
static COLD void rms_rope(bfloat16 *__restrict x, const bfloat16 *__restrict w, const bfloat16 *__restrict cs) {
#if GK_QKNORM
  norm_apply(x, w, x, HD, inv_rms_of(x, HD));
#endif
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < HD / 2; i += 16) {
    const Vb16 a = aie::load_v<16>(x + i);
    const Vb16 b = aie::load_v<16>(x + HD / 2 + i);
    const v32bfloat16 c = bf16_pair(aie::load_v<16>(cs + i), aie::load_v<16>(cs + HD / 2 + i));
    const v32bfloat16 s = bf16_pair(aie::load_v<16>(cs + HD + i), aie::load_v<16>(cs + 3 * HD / 2 + i));
    const v16accfloat lo = msc_elem_16_2(bf16_pair(b, b), s, mul_elem_16_2(bf16_pair(a, a), c));
    const v16accfloat hi = mac_elem_16_2(bf16_pair(a, a), s, mul_elem_16_2(bf16_pair(b, b), c));
    aie::store_v(x + i, Vb16(to_v16bfloat16(lo)));
    aie::store_v(x + HD / 2 + i, Vb16(to_v16bfloat16(hi)));
  }
}

// two vectors of partial sums folded into one: [x even chunks + x odd chunks | y even + y odd], chunks of `step` lanes
static inline __attribute__((always_inline)) AccF16 fold2(AccF16 x, AccF16 y, unsigned step) {
  auto [ev, od] = aie::interleave_unzip(x.to_vector<float>(), y.to_vector<float>(), step);
  return aie::add(AccF16(ev), AccF16(od));
}

// the 16 scores q . k of a 16-position block; a position is [k 0-63 | v 0-63 (| k 64-127 | v 64-127)]. A position's
// dot product leaves 16 partial sums; instead of reducing each position by itself (4 folds each), neighbours are
// folded together: 2 positions x 8 lanes, 4 x 4, 8 x 2, 16 x 1 (15 folds for the block, each position's sum in the
// order a single reduce takes). t: 4 vectors of scratch, the scores end up in t[0..16)
static HOT_BIG void scores16(const bfloat16 *__restrict q, const bfloat16 *__restrict blk, float *__restrict t) {
  const v32bfloat16 q0 = aie::load_v<32>(q), q1 = aie::load_v<32>(q + 32);
#if GK_HD == 128
  const v32bfloat16 q2 = aie::load_v<32>(q + 64), q3 = aie::load_v<32>(q + 96);
#endif
  auto dot = [&](const bfloat16 *__restrict kv) __attribute__((always_inline)) {
    v16accfloat d = mul_elem_16_2(q0, aie::load_v<32>(kv));
    d = mac_elem_16_2(q1, aie::load_v<32>(kv + 32), d);
#if GK_HD == 128
    d = mac_elem_16_2(q2, aie::load_v<32>(kv + 128), d);
    d = mac_elem_16_2(q3, aie::load_v<32>(kv + 160), d);
#endif
    return AccF16(d);
  };
  AIE_LOOP_NO_UNROLL
  for (int g = 0; g < 4; g++) {
    const bfloat16 *__restrict kv = blk + 8 * HD * g;
    const AccF16 x = fold2(dot(kv), dot(kv + 2 * HD), 8);
    const AccF16 y = fold2(dot(kv + 4 * HD), dot(kv + 6 * HD), 8);
    aie::store_v(t + 16 * g, fold2(x, y, 4).to_vector<float>());
  }
  const AccF16 x = fold2(AccF16(aie::load_v<16>(t)), AccF16(aie::load_v<16>(t + 16)), 2);
  const AccF16 y = fold2(AccF16(aie::load_v<16>(t + 32)), AccF16(aie::load_v<16>(t + 48)), 2);
  aie::store_v(t, fold2(x, y, 1).to_vector<float>());
}

static inline v16accfloat ld_acc(const float *__restrict p) {
  AccF16 a;
  a.from_vector(aie::load_v<16>(p));
  return a;
}

#if GK_SEXP
// exp of 16 floats <= 0 for the softmax weights (see GK_SEXP). vexp16 is exact to an f32 ulp through a chain of
// ~100 dependent operations; the weights are rounded to bf16 next, so two bf16 limbs per factor and the series to
// r^5 are enough: 7e-6 relative at worst, 5e-7 on average (measured on the NPU), the bf16 weight differs
// from the exactly rounded one in 1 of 20,000, and the chain is a third as long. x = k ln 2 + r (k by the
// 1.5 * 2^23 rounding trick), 2^k added into the exponent, below -87.3 -> 0
static inline __attribute__((always_inline)) aie::vector<float, 16> sexp16(AccF16 xa) {
  const v16accfloat x = xa;
  const v16bfloat16 zero = bf16_lanes(0);
  const aie::vector<float, 16> xv = xa.to_vector<float>();
  const auto below = aie::gt(xv.cast_to<int32_t>().cast_to<uint32_t>(), aie::broadcast<float, 16>(-87.33654f).cast_to<uint32_t>());
  // t = x log2 e, log2 e = 0x3fb9 + 0xbb2c as bf16 limbs
  const v32bfloat16 xl = limbs(x);
  v16accfloat t = mul_elem_16_2(xl, bf16_pair(bf16_lanes(0x3fb9), bf16_lanes(0x3fb9)));
  t = mac_elem_16_2(bf16_pair(limb(xl, 0), zero), bf16_pair(bf16_lanes(0xbb2c), zero), t);
  const aie::vector<float, 16> magic = aie::broadcast<float, 16>(12582912.0f);
  const aie::vector<float, 16> tm = aie::add(AccF16(t).to_vector<float>(), magic);
  const Vb16 k = AccF16(aie::sub(tm, magic)).to_vector<bfloat16>();
  // r = x - k ln 2, ln 2 = 0x3f31 + 0x3ae4 + 0x35c0. The leading limb cancels x and is taken away in halves
  // (0x3eb1 twice): the accumulator rounds x to the product's exponent when that is the larger one
  const v32bfloat16 kz = bf16_pair(k, zero), h0 = bf16_pair(bf16_lanes(0x3eb1), zero);
  v16accfloat r = msc_elem_16_2(kz, h0, msc_elem_16_2(kz, h0, x));
  r = msc_elem_16_2(bf16_pair(k, k), bf16_pair(bf16_lanes(0x3ae4), bf16_lanes(0x35c0)), r);
  const v32bfloat16 rl = limbs(r);
  const v32bfloat16 rhh = bf16_pair(limb(rl, 0), limb(rl, 0)), rmm = bf16_pair(limb(rl, 1), limb(rl, 1));
  // e^r = 1 + r (1 + r (1/2 + r (1/6 + r (1/24 + r / 120)))); the innermost product in one limb (1 / 120 = 0x3c09)
  v16accfloat p = mac_elem_16_2(bf16_pair(limb(rl, 0), zero), bf16_pair(bf16_lanes(0x3c09), zero),
                                broadcast_to_v16accfloat(1.0f / 24));
  for (float c : {1.0f / 6, 0.5f, 1.0f, 1.0f}) {
    const v32bfloat16 pl = limbs(p);
    p = mac_elem_16_2(rhh, pl, mac_elem_16_2(rmm, pl, broadcast_to_v16accfloat(c)));
  }
  const auto k_int = aie::sub(tm.cast_to<int32_t>(), aie::broadcast<int32_t, 16>(0x4b400000));
  aie::vector<float, 16> e = aie::add(AccF16(p).to_vector<float>().cast_to<int32_t>(),
                                      aie::mul(k_int, int32_t(1 << 23)).to_vector<int32_t>())
                                 .cast_to<float>();
  return aie::select(e, aie::zeros<float, 16>(), below);
}
#endif

// one head: fold positions a..b-1 of a 16-position block (scores s, head 128: still without the 1 / sqrt(HD); values at
// blk + 2 HD p + 64 (+ 192)) into (m, l, acc). Everything per position is vector work on the 16 scores; the scalar
// part (new running max: rescale l and acc) runs only when a score of the block exceeds the max so far
static HOT_BIG void softmax_fold(float *__restrict ml, float *__restrict acc, float *__restrict s, int a, int b,
                               const bfloat16 *__restrict blk) {
#ifdef SCALE
#ifdef DEC_W4
  // w4 (program memory): the same product through vmul16 (s first, as below); s[16..32) is scores16 scratch
  aie::store_v(s + 16, aie::broadcast<float, 16>(SCALE));
  vmul16(s, s + 16);
#endif
#endif
  AccF16 sv;
  sv.from_vector(aie::load_v<16>(s));
#if defined(SCALE) && !defined(DEC_W4)
  sv = mul_limbs(bf16_limbs(sv), bf16_limbs(AccF16(aie::broadcast<float, 16>(SCALE))));
#endif
  const aie::mask<16> inr = aie::mask<16>::from_uint32(((1u << b) - 1u) & ~((1u << a) - 1u));
  float m = ml[0];
  aie::vector<float, 16> x = aie::sub(sv, AccF16(aie::broadcast<float, 16>(m))).to_vector<float>();
  // s - m > 0 somewhere in a..b (sign and zero test on the bits)?
  if ((aie::gt(x.cast_to<int32_t>(), aie::zeros<int32_t, 16>()) & inr).to_uint32()) {
#ifndef DEC_W4
    aie::store_v(s, sv.to_vector<float>()); // w4: s already holds the (scaled) scores sv was loaded from
#endif
    int pm = a;
    int32_t kb = fkey(s[a]);
    AIE_LOOP_NO_UNROLL
    for (int p = a + 1; p < b; p++) {
      const int32_t k = fkey(s[p]);
      if (k > kb) {
        kb = k;
        pm = p;
      }
    }
    const float mb = s[pm];
    const float c = expf_s(m - mb);
    ml[1] = mulf(ml[1], c);
    acc_mul(acc, c, acc, nullptr);
    ml[0] = m = mb;
    sv.from_vector(aie::load_v<16>(s));
    x = aie::sub(sv, AccF16(aie::broadcast<float, 16>(m))).to_vector<float>();
  }
  x = aie::select(aie::broadcast<float, 16>(-100.0f), x, inr); // outside a..b: exp gives 0
#if GK_SEXP
  AccF16 pa;
  pa.from_vector(sexp16(AccF16(x)));
  const Vb16 pb = to_bf(pa);
#else
  aie::store_v(s, x);
  vexp16(s);
  const Vb16 pb = bf_of(s);
#endif
  ml[1] += aie::reduce_add(AccF16(ups_to_v16accfloat(pb)).to_vector<float>());
  bfloat16 *__restrict pp = (bfloat16 *)s; // the 16 probabilities as bf16
  aie::store_v(pp, pb);
  // acc += p v, two positions per multiply-accumulate (lane i: v_x[i] p_x + v_y[i] p_y): the pairs (2j, 2j+1)
  // that cover a..b-1. A position outside a..b has probability 0. Below a it is a cached position (numbers); at b
  // (odd b: the end of the cache, or the current token's one-position block) there may be anything, so an odd b's
  // last pair takes position b-1 twice (second pass, dy = 0)
#define V_LD(i) v16accfloat c##i = ld_acc(acc + 16 * i)
#define V_MAC(i, o) c##i = mac_elem_16_2(bf16_pair(aie::load_v<16>(vx + o), aie::load_v<16>(vy + o)), pv, c##i)
#define V_ST(i) aie::store_v(acc + 16 * i, AccF16(c##i).to_vector<float>())
  V_LD(0);
  V_LD(1);
  V_LD(2);
  V_LD(3);
#if GK_HD == 128
  V_LD(4);
  V_LD(5);
  V_LD(6);
  V_LD(7);
#endif
  const bfloat16 *__restrict vx = blk + 4 * HD * (a >> 1) + 64;
  const bfloat16 *__restrict pq = pp + 2 * (a >> 1);
  int n = (b >> 1) - (a >> 1), dy = 2 * HD;
  AIE_LOOP_NO_UNROLL
  for (int pass = 0; pass < 2; pass++) {
    AIE_LOOP_NO_UNROLL
    for (int j = 0; j < n; j++) {
      const bfloat16 *__restrict vy = vx + dy;
      const v32bfloat16 pv = bf16_pair(aie::broadcast<bfloat16, 16>(pq[0]), aie::broadcast<bfloat16, 16>(pq[1]));
      V_MAC(0, 0);
      V_MAC(1, 16);
      V_MAC(2, 32);
      V_MAC(3, 48);
#if GK_HD == 128
      V_MAC(4, 128);
      V_MAC(5, 144);
      V_MAC(6, 160);
      V_MAC(7, 176);
#endif
      vx += 4 * HD;
      pq += 2;
    }
    n = b & 1;
    dy = 0;
  }
  V_ST(0);
  V_ST(1);
  V_ST(2);
  V_ST(3);
#if GK_HD == 128
  V_ST(4);
  V_ST(5);
  V_ST(6);
  V_ST(7);
#endif
#undef V_LD
#undef V_MAC
#undef V_ST
}

// ---- phases ----

// RMSNorm prologue with the residual update. xl[GK_XL_V..] holds the previous op's output v; g = [w_post (of the op
// that made v) | w_in (of the next linear)] in sandwich-norm models (GK_POSTNORM, so D <= 2048), w_in alone in
// pre-norm models (D up to the 4096 values of an object). first: x = v (the token embedding). Otherwise
// x = x + w_post * norm(v) (GK_POSTNORM) or x = x + v. Then xl[0..D) = w_in * norm(x).
static COLD void pro_res(const bfloat16 *__restrict g, bfloat16 *__restrict xres, bfloat16 *__restrict xl,
                         bfloat16 *__restrict v, int first) {
#if GK_RES32
  // the residual stream stays in f32 (xres: GK_D floats); only what the norm reads is rounded to bf16, into v's place
  float *__restrict xf = (float *)xres;
#if GK_POSTNORM
  if (!first)
    norm_apply(v, g, v, GK_D, inv_rms_of(v, GK_D));
#endif
  const Vb16 one = aie::broadcast<bfloat16, 16>(1.0f);
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < GK_D; i += 16) {
    AccF16 a = aie::mul(aie::load_v<16>(v + i), one);
    if (!first) {
      AccF16 x;
      x.from_vector(aie::load_v<16>(xf + i));
      a = aie::add(x, a);
    }
    aie::store_v(xf + i, a.to_vector<float>());
    aie::store_v(v + i, to_bf(a));
  }
  norm_apply(v, g + (GK_POSTNORM ? GK_D : 0), xl, GK_D, inv_rms_of(v, GK_D));
#else
  if (first) {
    copy_bf(v, xres, GK_D);
  } else {
#if GK_POSTNORM
    norm_apply(v, g, v, GK_D, inv_rms_of(v, GK_D));
#endif
    const Vb16 one = aie::broadcast<bfloat16, 16>(1.0f);
    AIE_LOOP_NO_UNROLL
    for (int i = 0; i < GK_D; i += 16) {
      AccF16 a;
      a.from_vector(aie::load_v<16>(xres + i));
      aie::store_v(xres + i, to_bf(aie::mac(a, aie::load_v<16>(v + i), one)));
    }
  }
  norm_apply(xres, g + (GK_POSTNORM ? GK_D : 0), xl, GK_D, inv_rms_of(xres, GK_D));
#endif
}

#if GK_HAS_CONV
// LFM short conv: lane = LCH channels, this core CPC of them. bcx object: [B LCH | C LCH | x LCH]
static COLD void conv_bcx(const bfloat16 *__restrict o, bfloat16 *__restrict scr, int hh) {
  const int c0 = CPC * hh;
  copy_bf(o + c0, scr + C_B, CPC);
  copy_bf(o + LCH + c0, scr + C_C, CPC);
  copy_bf(o + 2 * LCH + c0, scr + C_X, CPC);
}

// state objects: NSL * YU of 128 = [core 0's 64 | core 1's 64]; unit k = slot k / YU, channels 64 (k % YU) ..
static COLD void conv_st(const bfloat16 *__restrict o, bfloat16 *__restrict scr, int hh) {
  AIE_LOOP_NO_UNROLL
  for (unsigned k = 0; k < NSL * YU; k++)
    copy_bf(o + 128 * k + 64 * hh, scr + C_S + (k / YU) * CPC + (k % YU) * 64, 64);
}

// weights object: [GK_CONV_L taps][LCH channels]; y = C * conv(B * x), new state = slots 1.. + B * x
static COLD void conv_mix(const bfloat16 *__restrict w, bfloat16 *__restrict scr, int hh) {
  const int c0 = CPC * hh;
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < CPC; i += 16) {
    const Vb16 bx = to_bf(aie::mul(aie::load_v<16>(scr + C_B + i), aie::load_v<16>(scr + C_X + i)));
    AccF16 acc = aie::mul(aie::load_v<16>(w + NSL * LCH + c0 + i), bx);
    AIE_LOOP_NO_UNROLL
    for (int j = 0; j < NSL; j++)
      acc = aie::mac(acc, aie::load_v<16>(w + j * LCH + c0 + i), aie::load_v<16>(scr + C_S + j * CPC + i));
    aie::store_v(scr + C_Y + i, to_bf(aie::mul(aie::load_v<16>(scr + C_C + i), to_bf(acc))));
    AIE_LOOP_NO_UNROLL
    for (int j = 0; j < NSL - 1; j++)
      aie::store_v(scr + C_NS + j * CPC + i, aie::load_v<16>(scr + C_S + (j + 1) * CPC + i));
    aie::store_v(scr + C_NS + (NSL - 1) * CPC + i, bx);
  }
}
#endif

// attention params object (int32 words): nb[GK_S] pstart[GK_S] lo hi; cos/sin limbs (2 HD) at bf16 offset 64
static COLD void att_par(const bfloat16 *__restrict o, bfloat16 *__restrict scr, int32_t *st) {
  const int32_t *w = (const int32_t *)o;
  const int sp = st[S_L] & (GK_S - 1); // GK_S is a power of two (a % in size-optimized code is a library call)
  st[S_NIN2] = w[sp];
  st[S_P0] = w[GK_S + sp];
  st[S_LO] = w[2 * GK_S];
  st[S_HI] = w[2 * GK_S + 1];
  copy_bf(o + 64, scr + A_CS, 2 * HD);
}

// q|k|v|g object of KV head h: q (QPK heads x HD) | k HD | v HD | g QPK
static COLD void att_qkv(const bfloat16 *__restrict o, bfloat16 *__restrict scr, int hh) {
  copy_bf(o + GK_QPC * HD * hh, scr + A_Q, GK_QPC * HD);
  copy_bf(o + QPK * HD, scr + A_K, 2 * HD); // k and v
#if GK_GATE
  AIE_LOOP_NO_UNROLL
  for (int e = 0; e < GK_QPC; e++)
    scr[A_G + e] = o[QPK * HD + 2 * HD + GK_QPC * hh + e];
#endif
}

// q-norm / k-norm weights object (wq HD | wk HD; not read without q/k norm, where d_in passes the q|k|v|g object
// and no weights object is sent): norms + RoPE, reset the softmax state
static COLD void att_norm(const bfloat16 *__restrict o, bfloat16 *__restrict scr) {
  AIE_LOOP_NO_UNROLL
  for (int e = 0; e < GK_QPC; e++)
    rms_rope(scr + A_Q + HD * e, o, scr + A_CS);
  rms_rope(scr + A_K, o + HD, scr + A_CS);
#ifndef SCALE
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < GK_QPC * HD; i += 16) // q / 8: a power of two, exact
    aie::store_v(scr + A_Q + i, to_bf(aie::mul(aie::load_v<16>(scr + A_Q + i), aie::broadcast<bfloat16, 16>(0.125f))));
#endif
  float *acc = (float *)(scr + A_ACC);
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < GK_QPC * HD; i += 16)
    aie::store_v(acc + i, aie::zeros<float, 16>());
  // m = NEG, l = 0 for every head (lanes 2 e, 2 e + 1), and the lanes past 2 GK_QPC zeroed (no head; d_out sends
  // all 16 as the [m l] unit), in one vector store
  aie::store_v((float *)(scr + A_ML),
               aie::select(aie::zeros<float, 16>(), aie::broadcast<float, 16>(NEG),
                           aie::mask<16>::from_uint32(0x5555u & ((1u << (2 * GK_QPC)) - 1u))));
}

// one block object: BP positions x [k|v interleaved by 64] (2 HD values each), taken 16 positions at a time. w4:
// compiled for size (an outer loop around scores16 / softmax_fold; program memory)
#ifdef DEC_W4
#define ATT_BLK_ATTR COLD
#else
#define ATT_BLK_ATTR NOINL
#endif
static ATT_BLK_ATTR void att_blk(const bfloat16 *__restrict o, bfloat16 *__restrict scr, int32_t *st) {
  float *ml = (float *)(scr + A_ML);
  float *acc = (float *)(scr + A_ACC);
  float *s = (float *)(scr + A_S);
  AIE_LOOP_NO_UNROLL
  for (int sb = 0; sb < BP / 16; sb++) {
    const bfloat16 *__restrict blk = o + sb * 32 * HD;
    const int p0 = st[S_P0];
    st[S_P0] = p0 + 16;
    int a = st[S_LO] - p0;
    if (a < 0)
      a = 0;
    int b = st[S_HI] - p0;
    if (b > 16)
      b = 16;
    if (b <= a)
      continue;
    AIE_LOOP_NO_UNROLL
    for (int e = 0; e < GK_QPC; e++) {
      scores16(scr + A_Q + HD * e, blk, s); // all 16: positions outside a..b are masked in the fold
      softmax_fold(ml + 2 * e, acc + HD * e, s, a, b, blk);
    }
  }
}

// positive (not zero, not negative) by the bits
static inline bool fpos(float f) { return __builtin_bit_cast(int32_t, f) > 0; }

// the current token (last split only), then o = acc / l (* sigmoid(g)) for every head of the core. The current k / v
// go through the block path as position 0 of a block in xl (free between the q/k/v projection and the o_proj
// inputs; what the other 15 positions hold is masked)
static COLD void att_cur(bfloat16 *__restrict xl, bfloat16 *__restrict scr, int last) {
  float *ml = (float *)(scr + A_ML);
  float *acc = (float *)(scr + A_ACC);
  float *s = (float *)(scr + A_S);
  if (last) {
    AIE_LOOP_NO_UNROLL
    for (int c = 0; c < HC; c++) {
      copy_bf(scr + A_K + 64 * c, xl + 128 * c, 64);
      copy_bf(scr + A_V + 64 * c, xl + 128 * c + 64, 64);
    }
    AIE_LOOP_NO_UNROLL
    for (int e = 0; e < GK_QPC; e++) {
      scores16(scr + A_Q + HD * e, xl, s);
      softmax_fold(ml + 2 * e, acc + HD * e, s, 0, 1, xl);
    }
  }
  AIE_LOOP_NO_UNROLL
  for (int e = 0; e < GK_QPC; e++) {
    const float l = ml[2 * e + 1];
    float f = 0.0f;
    if (fpos(l)) {
#if GK_GATE
      const float g = (float)scr[A_G + e];
      f = recip(mulf(l, 1.0f + expf_s(-g)));
#else
      f = recip(l);
#endif
    }
    acc_mul(acc + HD * e, f, nullptr, scr + A_O + HD * e);
  }
}

// combine (GK_S > 1) keeps 2 GK_S + 1 vectors of split state on the core's 2 KB stack (576 bytes at GK_S = 4);
// GK_S = 8 (one KV head over all 8 lanes) would put 1,088 bytes there, on top of the frames of its callers and of
// vexp16 / vrecip16 below it. Refused until that shape is measured or the arrays move into scr
#if GK_S > 4
#error "GK_S > 4: combine's per-split arrays would crowd the 2 KB core stack"
#endif

// o_proj prologue: merge the GK_S cache splits of every head. The AP region (lane l at GK_APL l: objects of
// [core 0 unit 64 | core 1 unit 64]; units: the core's heads' o (HC each), then [m l] per head) is stashed at
// xl + GK_XL_AP; output xl[0..NH*HD) in head order
static COLD_COMBINE void combine(const bfloat16 *__restrict ap, bfloat16 *__restrict xl) {
#if GK_S == 1
  // one split per KV head: every head's o is already final (acc / l), only the order changes. Nested loops, no
  // division (the division form trips a Peano backend error, G_BITREVERSE, with head size 64)
  AIE_LOOP_NO_UNROLL
  for (int h = 0; h < NH / QPK; h++) {
    AIE_LOOP_NO_UNROLL
    for (int hh = 0; hh < 2; hh++) {
      AIE_LOOP_NO_UNROLL
      for (int e = 0; e < GK_QPC; e++) {
        const int qh = QPK * h + GK_QPC * hh + e;
        AIE_LOOP_NO_UNROLL
        for (int c = 0; c < HC; c++)
          copy_bf(ap + GK_APL * h + 64 * hh + 128 * (HC * e + c), xl + HD * qh + 64 * c, 64);
      }
    }
  }
#else
  // 16 heads at a time, one head per lane: the split weights (max, exp, 1 / sum) are vector work, GK_S vexp16 and
  // one vrecip16 per 16 heads. Per lane the same steps as one head alone: m = max of the active splits' m (l > 0),
  // w = l exp(m_s - m) (inactive: 0), weights w / den. Heads walk as (h, hh, e) (qh = QPK h + GK_QPC hh + e), no
  // division
  const aie::vector<float, 16> neg_v = aie::broadcast<float, 16>(NEG), z_v = aie::zeros<float, 16>();
  const aie::vector<int32_t, 16> izero = aie::zeros<int32_t, 16>();
  int h = 0, hh = 0, e = 0;
  AIE_LOOP_NO_UNROLL
  for (int q0 = 0; q0 < NH; q0 += 16) {
    const int n = NH - q0 < 16 ? NH - q0 : 16;
    alignas(64) float ms[GK_S][16]; // 2 GK_S + 1 vectors of stack (576 bytes at GK_S = 4, of the 2 KB)
    alignas(64) float ls[GK_S][16];
    alignas(64) float ev[16];
    // lanes n..15 (no head): m = NEG, l = 0, inactive
    AIE_LOOP_NO_UNROLL
    for (int sp = 0; sp < GK_S; sp++) {
      aie::store_v(ms[sp], neg_v);
      aie::store_v(ls[sp], z_v);
    }
    int h1 = h, hh1 = hh, e1 = e;
    AIE_LOOP_NO_UNROLL
    for (int j = 0; j < n; j++) {
      const float *ml = (const float *)(ap + GK_APL * GK_S * h1 + 64 * hh1 + 128 * OU) + 2 * e1;
      AIE_LOOP_NO_UNROLL
      for (int sp = 0; sp < GK_S; sp++) {
        ms[sp][j] = ml[0];
        ls[sp][j] = ml[1];
        ml += GK_APL / 2; // GK_APL bf16 = GK_APL / 2 floats: the next split's object
      }
      if (++e1 == GK_QPC) {
        e1 = 0;
        if (++hh1 == 2) {
          hh1 = 0;
          h1++;
        }
      }
    }
    // m: the max over the active splits (l > 0 by the bits); a larger m_s shows as m_s - m > 0 (sign test on the
    // bits, as in softmax_fold)
    aie::vector<float, 16> m = neg_v;
    AIE_LOOP_NO_UNROLL
    for (int sp = 0; sp < GK_S; sp++) {
      const auto pos = aie::gt(aie::load_v<16>(ls[sp]).cast_to<int32_t>(), izero);
      const aie::vector<float, 16> me = aie::select(neg_v, aie::load_v<16>(ms[sp]), pos);
      m = aie::select(m, me, aie::gt(aie::sub(me, m).cast_to<int32_t>(), izero));
    }
    // w = l exp(m_s - m): m_s - m <= 0 on active lanes; inactive lanes take -100 (exp gives 0, never NEG - NEG)
    // and are set to 0
    aie::vector<float, 16> den = z_v;
    AIE_LOOP_NO_UNROLL
    for (int sp = 0; sp < GK_S; sp++) {
      const aie::vector<float, 16> lv = aie::load_v<16>(ls[sp]);
      const auto pos = aie::gt(lv.cast_to<int32_t>(), izero);
      aie::store_v(ev, aie::select(aie::broadcast<float, 16>(-100.0f), aie::sub(aie::load_v<16>(ms[sp]), m), pos));
      vexp16(ev);
      vmul16(ls[sp], ev); // l exp(m_s - m), l first as before
      const aie::vector<float, 16> w = aie::select(z_v, aie::load_v<16>(ls[sp]), pos);
      aie::store_v(ls[sp], w);
      den = aie::add(den, w);
    }
    // 1 / den: an active head has den >= 1 (its max split contributes l exp(0) = l >= 1) and at most the number of
    // positions, within vrecip16's range; heads without an active split (den = 0) get 0
    const auto dpos = aie::gt(den.cast_to<int32_t>(), izero);
    aie::store_v(ev, aie::select(aie::broadcast<float, 16>(1.0f), den, dpos));
    vrecip16(ev);
    aie::store_v(ev, aie::select(z_v, aie::load_v<16>(ev), dpos));
    AIE_LOOP_NO_UNROLL
    for (int sp = 0; sp < GK_S; sp++)
      vmul16(ls[sp], ev); // w / den
    AIE_LOOP_NO_UNROLL
    for (int j = 0; j < n; j++) {
      const bfloat16 *__restrict a0 = ap + GK_APL * GK_S * h + 64 * hh;
      bfloat16 *__restrict out = xl + HD * (q0 + j);
      AIE_LOOP_NO_UNROLL
      for (int k = 0; k < HD; k += 16) {
        const int off = 128 * (HC * e + (k >> 6)) + (k & 63);
        v16accfloat r = broadcast_to_v16accfloat(0.0f);
        AIE_LOOP_NO_UNROLL
        for (int sp = 0; sp < GK_S; sp++) {
          const Vb16 o = aie::load_v<16>(a0 + GK_APL * sp + off);
          r = mac_elem_16_2(bf16_pair(o, o), scal_limbs(ls[sp][j]), r);
        }
        aie::store_v(out + k, Vb16(to_v16bfloat16(r)));
      }
      if (++e == GK_QPC) {
        e = 0;
        if (++hh == 2) {
          hh = 0;
          h++;
        }
      }
    }
  }
#endif
}

#if GK_B > 1
// batched inputs: sequence idx's previous output, then (idx == GK_B) the norm weights for all sequences
static COLD void in_res(const bfloat16 *__restrict e, bfloat16 *__restrict xl, bfloat16 *__restrict xres, int idx, int first) {
  if (idx < GK_B) {
    copy_bf(e, xl + GK_XL_V + GK_D * idx, GK_D);
    return;
  }
  AIE_LOOP_NO_UNROLL
  for (int b = 0; b < GK_B; b++) {
    pro_res(e, xres + (GK_RES32 ? 2 : 1) * GK_D * b, xl + GK_XS_D * b, xl + GK_XL_V + GK_D * b, first);
#if GK_BRES
    BIAS_IN(xl + GK_XS_D * b + GK_D, KB_RES);
#endif
  }
}

// sequence idx's linear input (n values) side by side in xl
static COLD void in_copy(const bfloat16 *__restrict e, bfloat16 *__restrict xl, int idx, int n) {
  copy_bf(e, xl + n * idx, n);
}

// GK_NAP objects of attention partials per sequence, merged into its QD slot after the last one
static COLD void in_comb(const bfloat16 *__restrict e, bfloat16 *__restrict xl, int idx) {
  const int q = idx >= GK_NAP, j = idx - GK_NAP * q; // two sequences
  copy_bf(e, xl + GK_XL_AP + 4096 * j, j == GK_NAP - 1 ? GK_AP_LAST : 4096);
  if (j == GK_NAP - 1) {
    combine(xl + GK_XL_AP, xl + GK_XS_QD * q);
#if GK_BO
    BIAS_IN(xl + GK_XS_QD * q + GK_QD, KB_O);
#endif
  }
}
#endif

#ifdef DEC_W8
// ---- W8A16-int GEMV: int16 activations x int8 weights on aie::mmul<2, 8, 8, int16, int8> ----
// Ported from a standalone probe (measured on Phoenix: 0.683 us per object, no soft-float helpers). Every
// conversion uses the 1.5 * 2^k magic-number idiom on 512-bit f32 / int32 vectors (no aie::to_float / to_fixed);
// shuffles are 512-bit; the only 256-bit int16 values are the mmul A operands.
// d_mid quantizes each GEMV input in place, per 64-value group (bf16 -> int16 in [-32640, 32640] with a power-of-two
// f32 scale per group and sequence at part[64 + b GK_GMAX + g]); d_tile multiplies two 64-k tiles per object, one C
// block of 2 x 8 (sequence x row) per block of 8 rows, and adds xs * ws * C into part[0..64): part[nb * 16 + b * 8 +
// n] = row 8 nb + n of sequence b (rows of this core's 32-row half of the panel).
#ifndef GK_GMAX
#error "DEC_W8 needs GK_GMAX (gen_spec.Plan.macros)"
#endif
#if GK_B > 2
#error "DEC_W8: the mmul's two A rows hold at most two sequences"
#endif

using MM = aie::mmul<2, 8, 8, int16, int8>;

static inline v16accfloat acc_of(aie::vector<float, 16> v) {
  aie::accum<accfloat, 16> a;
  a.from_vector(v);
  return a;
}

static inline aie::vector<float, 16> vec_of(v16accfloat a) { return aie::vector<float, 16>(v16float(a)); }

// [a 0-7 | b 0-7] and [a 8-15 | b 8-15]: a 512-bit int32 shuffle (bit-exact for floats)
static inline std::pair<aie::vector<float, 16>, aie::vector<float, 16>> zip8_f32(aie::vector<float, 16> a,
                                                                                aie::vector<float, 16> b) {
  const auto [lo, hi] = aie::interleave_zip(a.cast_to<int32_t>(), b.cast_to<int32_t>(), 8);
  return {lo.cast_to<float>(), hi.cast_to<float>()};
}

// a C block's int32 sums as f32 (rounded to 24 bits), without aie::to_float: hi = srs(C, 16), lo = C - 65536 hi
// (|lo| <= 65536), each half exact through the magic-number trick (the integer added to the bits of 1.5 * 2^39,
// whose ulp is 2^16, or of 1.5 * 2^23, whose ulp is 1), then one f32 add
static inline v16accfloat sums_f32(const MM &mm) {
  const aie::vector<int32_t, 16> c = mm.template to_vector<int32_t>(0);
  const aie::vector<int32_t, 16> hi = mm.template to_vector<int32_t>(16);
#ifdef DEC_W4
  // 65536 hi as two 512-bit shuffles instead of a multiply: |c| < 2^30 (128 k of int16 x int8), so |hi| < 2^14 fits
  // in int16. Unzip keeps the low int16 of each hi (little endian), zip puts it in the high half of a zero int32:
  // (int32)(lo16(hi) << 16) == 65536 hi bit for bit, negative hi included
  const aie::vector<int16, 32> z32 = aie::zeros<int16, 32>();
  const aie::vector<int16, 32> ev = aie::interleave_unzip(hi.cast_to<int16>(), z32, 1).first;
  const aie::vector<int32_t, 16> lo = aie::sub(c, aie::interleave_zip(z32, ev, 1).first.cast_to<int32_t>());
#else
  const aie::vector<int32_t, 16> lo = aie::sub(c, aie::mul(hi, int32_t(65536)).template to_vector<int32_t>());
#endif
  const aie::vector<float, 16> hf = aie::sub(aie::add(hi, aie::broadcast<int32_t, 16>(0x53400000)).cast_to<float>(),
                                             aie::broadcast<float, 16>(824633720832.0f)); // 65536 hi, exact
  const aie::vector<float, 16> lf = aie::sub(aie::add(lo, aie::broadcast<int32_t, 16>(0x4B400000)).cast_to<float>(),
                                             aie::broadcast<float, 16>(12582912.0f)); // lo, exact
  return acc_of(aie::add(hf, lf));
}

// quantizer pieces, all on 512-bit f32 / int32 vectors (no int16 arithmetic, no local arrays of vectors)
// |x| as int32 bits: the bf16 widened exactly to f32, sign bit cleared; non-negative floats order like their bits
static inline aie::vector<int32_t, 16> abs_bits(v16bfloat16 x) {
  return aie::bit_and(int32_t(0x7FFFFFFF), vec_of(ups_to_v16accfloat(x)).cast_to<int32_t>());
}

static inline aie::vector<int32_t, 16> imax(aie::vector<int32_t, 16> a, aie::vector<int32_t, 16> b) {
  return aie::select(a, b, aie::gt(b, a));
}

// q = round_even(x k) for a power of two k with |x k| <= 32640 (see quant_groups): x k is exact in f32, and
// x k + 1.5 * 2^23 lands on an integer whose f32 bits are 0x4B400000 + q (one binade for every |q| < 2^22). The low
// 16 bits of those bits are q's int16, the only part narrow2 keeps: no subtract, no clamp. kz = [k | 0]
static inline aie::vector<int32_t, 16> quant16(v16bfloat16 x, v32bfloat16 kz) {
  const v16bfloat16 zero = bf16_lanes(0);
  const aie::vector<float, 16> t =
      aie::add(vec_of(mul_elem_16_2(bf16_pair(x, zero), kz)), aie::broadcast<float, 16>(12582912.0f));
  return t.cast_to<int32_t>();
}

// two int32 vectors -> one 512-bit int16 vector of their low halves (a's 16 lanes, then b's): the even elements of
// the 16-bit unzip
static inline aie::vector<int16, 32> narrow2(aie::vector<int32_t, 16> a, aie::vector<int32_t, 16> b) {
  return aie::interleave_unzip(a.cast_to<int16>(), b.cast_to<int16>(), 1).first;
}

// symmetric bf16 -> int16 of n_groups consecutive groups of nv * 16 values, in place (the int16 of value k lands
// where its bf16 was), with power-of-two scales. Per group, from the bf16 bits mb of m = max |x| (biased exponent
// E = mb >> 7, so m is in [2^(E-127), 2^(E-126))): sc = 2^(E-141), the smallest power of two with m / sc <= 32767
// (m / sc is in [16384, 32640]; the largest bf16 mantissa, 1.9921875, gives 32640), and q = round_even(x k) with
// k = 1 / sc = 2^(141-E). sc (f32) and k (bf16) are built from E with integer ops, no scalar float math and no
// mulf / recip; x k is exact before the one rounding, and |q| <= 32640 needs no clamp. Values |x| >= m 2^-7 come out
// exact (q keeps all 8 bits of x); the step is at most twice the m / 32767 of an exact scale. A bias input
// [1 0 0 ..] gets sc = 2^-14, q = 16384: C sc ws = qw ws exactly. m < 2^-95 (mb < 0x1000: zero or too small to
// scale safely): k = 0 makes every q 0, sc = 0. m inf or NaN (E = 255): sc = NaN, so the GEMV result turns NaN (the
// host refuses non-finite logits) instead of silently losing the group. Past the floor, E is 32 .. 254: k's biased
// exponent 268 - E is 14 .. 236 and sc's E - 14 is 18 .. 240, both normal. Each pass of the store loop loads its two
// vectors before its one store (32 int16 over the same 32 bf16 values), so the in-place writes never meet an unread
// value. DEC_W4: nv = 4 (64-value groups of an int8 matrix) or 8 (128-value groups of an int4 one), one body for
// both; GK_W4_ALL: always 128-value groups (nv = 8); otherwise always 64-value groups (nv = 4)
#if defined(DEC_W4) && !GK_W4_ALL
static COLD void quant_groups(bfloat16 *xl, float *__restrict scale_out, int n_groups, int nv) {
#else
static COLD void quant_groups(bfloat16 *xl, float *__restrict scale_out, int n_groups) {
  const int nv = GK_W4_ALL ? 8 : 4;
#endif
  const v16bfloat16 zero = bf16_lanes(0);
  AIE_LOOP_NO_UNROLL
  for (int g = 0; g < n_groups; g++) {
    bfloat16 *p = xl + g * nv * 16;
    int16_t *q = (int16_t *)p;
    aie::vector<int32_t, 16> amax = abs_bits(aie::load_v<16>(p));
    AIE_LOOP_NO_UNROLL
    for (int j = 1; j < nv; j++)
      amax = imax(amax, abs_bits(aie::load_v<16>(p + j * 16)));
    const int32_t mb = aie::reduce_max(amax) >> 16; // bf16 bits of max |x| (the widening leaves the low 16 bits 0)
    const int32_t e = mb >> 7;                      // biased exponent E of max |x|
    int32_t kbits = 0, sbits = 0;                   // below the floor: k = 0, sc = 0
    if (mb >= 0x1000) {
      kbits = (268 - e) << 7;                         // bf16 bits of k = 2^(141-E)
      sbits = e == 255 ? 0x7FC00000 : (e - 14) << 23; // f32 bits of sc = 2^(E-141), NaN for inf / NaN
    }
    scale_out[g] = __builtin_bit_cast(float, sbits);
    const v32bfloat16 kz = bf16_pair(bf16_lanes(kbits), zero);
    AIE_LOOP_NO_UNROLL
    for (int j = 0; j < (nv >> 1); j++) {
      const Vb16 a = aie::load_v<16>(p + j * 32);
      const Vb16 b = aie::load_v<16>(p + j * 32 + 16);
      aie::store_v(q + j * 32, narrow2(quant16(a, kz), quant16(b, kz)));
    }
  }
}
#endif

extern "C" {

// the next phase of the token: its loop counts and kind. Per layer: [linear with norm prologue, mixer (conv or
// attention), out projection, gate/up with norm prologue, down]; after the GK_NL layers the LM head.
COLDX void d_phase(int32_t *st, int32_t l, int32_t hh) {
  const int L = st[S_LAY], p = st[S_PP]; // counted, not divided out of a phase number: no division routine
  st[S_L] = l;
  st[S_HH] = hh;
  st[S_IDX] = 0;
  st[S_U] = 0;
  st[S_NIN2] = 0;
  st[S_NOBJ] = 0;
  st[S_NOUT] = 0;
  st[S_PPO] = 1;
  st[S_EMIT] = 0;
  st[S_KTI] = KT_D;
  st[S_EPI] = 0;
  st[S_FIRST] = 0;
  st[S_KIND] = K_RES;
  st[S_NIN] = 2;
  SET_FMT(0); // int8 unless a linear phase below reads an int4 matrix (conv stays int8)
#if GK_LM_HDRAIN
  // after the LM head: no inputs, nothing to quantize (S_KTI 0: d_mid's quant_groups runs no group); lane 0 sends
  // every sequence's normed hidden state that d_mid kept at GK_XL_V, GK_D / 64 units of 32 values per sequence and
  // core (d_out), so the memtile's [core 0 | core 1] join gives the GK_D values in order; the other lanes send nothing
  if (L > GK_NL) {
    st[S_KIND] = K_HD;
    st[S_NIN] = 0;
    st[S_KTI] = 0;
    st[S_NOUT] = l == 0 ? GK_B * (GK_D / 64) : 0;
    st[S_LAY] = 0;
    st[S_PP] = 0;
    return;
  }
#endif
#if GK_B == 1
  const int PPL = 5;
  st[S_NEMIT] = 0;
#else
  // per layer: [linear + norm prologue] [mixer of sequence 0 .. GK_B-1] [out] [gate/up + norm]
  // [down, K slices 0 .. GK_W2S-1]
  const int PPL = 3 + GK_B + GK_W2S;
  st[S_NIN] = GK_B + 1;
  st[S_XS] = GK_XS_D;
  st[S_W2H] = 0;
  st[S_NEMIT] = GK_B;
#endif
  if (L == GK_NL) { // LM head: f32 logits, one panel per group, its 32 rows of this core = two 32-value units
    st[S_NOBJ] = NOBJ_LM[l];
    st[S_PPO] = 1;
    st[S_EPI] = 2;
#if GK_B == 1
    st[S_NEMIT] = 1;
#else
    st[S_NEMIT] = 2 * GK_B;
#endif
#if GK_W4_LM
    SET_FMT(1); // int4 LM head: GK_D / 256 objects of 256 k per panel
    st[S_KTI] = GK_D / 256;
#endif
    st[S_LAY] = GK_LM_HDRAIN ? GK_NL + 1 : 0; // GK_LM_HDRAIN: the hidden-state phase (K_HD) comes next
    st[S_PP] = 0;
    return;
  }
  const int end = p + 1 == PPL;
  st[S_PP] = end ? 0 : p + 1;
  st[S_LAY] = L + end;
  const int conv = LAYER_CONV[L];
#if GK_B == 1
  if (p == 0) {
    st[S_FIRST] = L == 0;
    st[S_NOBJ] = conv ? NOBJ_MAT1_CONV[l] : NOBJ_MAT1_ATT[l];
#if GK_BQ
    st[S_KTI] = KT_D + 1;
#endif
#ifdef DEC_W4
    if (!conv) {
      SET_FMT(GK_W4_QKV);
      st[S_KTI] = (GK_D / (GK_W4_QKV ? 256 : 128)) + GK_BQ;
    }
#endif
  } else if (p == 1) {
    st[S_KIND] = conv ? K_CONV : K_ATT;
    st[S_NIN] = conv ? 3 : 2 + GK_QKNORM; // attention: params, q|k|v|g (, q/k norm weights)
    // every 64-value unit goes out as two 32-value halves
    st[S_NOUT] = 2 * (conv ? GK_CONV_NOUT : ((l & (GK_S - 1)) == GK_S - 1 ? ATT_NOUT + HC : ATT_NOUT));
  } else if (p == 2) {
    st[S_KIND] = conv ? K_COPY1 : K_COMB;
    st[S_NIN] = conv ? 1 : GK_NAP;
    st[S_NOBJ] = NOBJ_OUT[l];
#ifdef DEC_W4
    if (!conv) {
      SET_FMT(GK_W4_O);
      st[S_KTI] = (GK_QD / (GK_W4_O ? 256 : 128)) + GK_BO;
    }
#else
    if (!conv)
      st[S_KTI] = KT_QD + GK_BO;
#endif
  } else if (p == 3) {
    st[S_EPI] = 1;
    st[S_PPO] = 2;
    st[S_NOBJ] = NOBJ_W13[l];
#ifdef DEC_W4
    SET_FMT(GK_W4_W13);
    st[S_KTI] = (GK_D / (GK_W4_W13 ? 256 : 128)) + GK_B13;
#elif GK_B13
    st[S_KTI] = KT_D + 1;
#endif
  } else {
    st[S_KIND] = K_COPY2;
#ifdef DEC_W4
    SET_FMT(GK_W4_W2);
    st[S_KTI] = (GK_FF_W2 / (GK_W4_W2 ? 256 : 128)) + GK_B2;
#else
    st[S_KTI] = KT_FF + GK_B2;
#endif
    st[S_NIN] = GK_NCOPY2;
    st[S_NOBJ] = NOBJ_W2[l];
  }
#else
  if (p == 0) {
    st[S_FIRST] = L == 0;
    st[S_NOBJ] = conv ? NOBJ_MAT1_CONV[l] : NOBJ_MAT1_ATT[l];
#if GK_BQ
    st[S_KTI] = KT_D + 1;
#endif
#ifdef DEC_W4
    if (!conv) {
      SET_FMT(GK_W4_QKV);
      st[S_KTI] = (GK_D / (GK_W4_QKV ? 256 : 128)) + GK_BQ;
    }
#endif
  } else if (p <= GK_B) {
    st[S_KIND] = conv ? K_CONV : K_ATT;
    st[S_NIN] = conv ? 3 : 2 + GK_QKNORM; // attention: params, q|k|v|g (, q/k norm weights)
    // every 64-value unit goes out as two 32-value halves
    st[S_NOUT] = 2 * (conv ? GK_CONV_NOUT : ((l & (GK_S - 1)) == GK_S - 1 ? ATT_NOUT + HC : ATT_NOUT));
  } else if (p == GK_B + 1) {
    st[S_KIND] = conv ? K_COPY1 : K_COMB;
    st[S_NIN] = conv ? GK_B : GK_B * GK_NAP;
    st[S_NOBJ] = NOBJ_OUT[l];
    if (!conv) {
#ifdef DEC_W4
      SET_FMT(GK_W4_O);
      st[S_KTI] = (GK_QD / (GK_W4_O ? 256 : 128)) + GK_BO;
#else
      st[S_KTI] = KT_QD + GK_BO;
#endif
      st[S_XS] = GK_XS_QD;
    }
  } else if (p == GK_B + 2) {
    st[S_EPI] = 1;
    st[S_PPO] = 2;
    st[S_NOBJ] = NOBJ_W13[l];
#ifdef DEC_W4
    SET_FMT(GK_W4_W13);
    st[S_KTI] = (GK_D / (GK_W4_W13 ? 256 : 128)) + GK_B13;
#elif GK_B13
    st[S_KTI] = KT_D + 1;
#endif
  } else {
    const int h = p - (GK_B + 3);
    // K tiles of slice h (with a bias, the last slice's count already includes the bias object)
#ifdef GK_W2KT_EQ
    const int kt = GK_W2KT_EQ;
#else
    static const uint8_t W2KT[GK_W2S] = GK_W2KT;
    const int kt = W2KT[h];
#endif
    st[S_KIND] = K_COPY2;
    st[S_KTI] = kt;
    st[S_NIN] = GK_B;
#ifdef DEC_W4
    SET_FMT(GK_W4_W2);
    st[S_XS] = kt * (GK_W4_W2 ? 256 : 128);
#else
    st[S_XS] = kt * KPO;
#endif
#if GK_W2S == 2
    st[S_W2H] = h + 1;
#else
    st[S_W2H] = h == 0 ? 1 : (h == GK_W2S - 1 ? 2 : 3);
#endif
    st[S_PAN] = 0;
    st[S_NOBJ] = NOBJ_W2[l];
    if (h < GK_W2S - 1) // only the last slice emits outputs
      st[S_NEMIT] = 0;
  }
#endif
}

// one input object of the current phase
COLDX void d_in(bfloat16 *__restrict e, bfloat16 *__restrict xl, bfloat16 *__restrict xres, bfloat16 *__restrict scr,
          int32_t *st) {
  rnd();
  const int idx = st[S_IDX];
  st[S_IDX] = idx + 1;
  const int hh = st[S_HH];
  switch (st[S_KIND]) {
#if GK_B == 1
  case K_RES:
    if (idx == 0) {
      copy_bf(e, xl + GK_XL_V, GK_D);
    } else {
      pro_res(e, xres, xl, xl + GK_XL_V, st[S_FIRST]);
#if GK_BRES
      BIAS_IN(xl + GK_D, KB_RES);
#endif
    }
    break;
  case K_COPY1:
    copy_bf(e, xl, GK_D);
    break;
  case K_COPY2:
    copy_bf(e, xl + 4096 * idx, 4096);
    break;
  case K_COMB:
    copy_bf(e, xl + GK_XL_AP + 4096 * idx, idx == GK_NAP - 1 ? GK_AP_LAST : 4096);
    break;
#else
  case K_RES:
    in_res(e, xl, xres, idx, st[S_FIRST]);
    break;
  case K_COPY1:
  case K_COPY2:
    in_copy(e, xl, idx, st[S_XS]);
    break;
  case K_COMB:
    in_comb(e, xl, idx);
    break;
#endif
#if GK_HAS_CONV
  case K_CONV:
    if (idx == 0)
      conv_bcx(e, scr, hh);
    else if (idx == 1)
      conv_st(e, scr, hh);
    else
      conv_mix(e, scr, hh);
    break;
#endif
  default: // K_ATT: params, q|k|v|g, (q/k norm weights,) then the cache blocks (S_NIN2)
    if (idx == 0)
      att_par(e, scr, st);
    else if (idx == 1) {
      att_qkv(e, scr, hh);
#if !GK_QKNORM
      att_norm(e, scr); // no weights object: att_norm does not read it without q/k norm
#endif
    }
#if GK_QKNORM
    else if (idx == 2)
      att_norm(e, scr);
#endif
    else
      att_blk(e, scr, st);
  }
}

// between the inputs and the outputs. int8 weights: then every GEMV input is quantized in place (see quant_groups)
COLDX void d_mid(bfloat16 *__restrict xl, bfloat16 *__restrict scr, float *__restrict part, int32_t *st) {
  rnd();
#if GK_LM_HDRAIN
  // LM head (S_EPI 2): keep every sequence's normed hidden state (d_in put it at xl + GK_XS_D b) at GK_XL_V + GK_D b,
  // where the previous output was (used up by the norm prologue; d_tile reads only the quantized inputs below it),
  // because quant_groups below overwrites it in place; the K_HD phase after the LM head sends it (d_out)
  if (st[S_EPI] == 2) {
    AIE_LOOP_NO_UNROLL
    for (int b = 0; b < GK_B; b++)
      copy_bf(xl + GK_XS_D * b, xl + GK_XL_V + GK_D * b, GK_D);
  }
#endif
#if GK_B == 1
  if (st[S_KIND] == K_COMB) {
    combine(xl + GK_XL_AP, xl);
#if GK_BO
    BIAS_IN(xl + GK_QD, KB_O);
#endif
  } else
#endif
  if (st[S_KIND] == K_ATT)
    att_cur(xl, scr, (st[S_L] & (GK_S - 1)) == GK_S - 1);
#ifdef DEC_W8
  // a linear phase (K_RES, K_COPY1, K_COPY2, K_COMB): its S_KTI objects of KPO = 128 k (with a bias object, if any)
  // are 2 S_KTI groups of 64; afterwards xl holds int16 and part[64..] the groups' f32 scales (K_HD: S_KTI 0, no
  // group)
  if (st[S_KIND] != K_ATT && st[S_KIND] != K_CONV) {
    const int ng = st[S_KTI] * 2;
#if defined(DEC_W4) && !GK_W4_ALL
    // an int4 matrix's objects of 256 k are 2 S_KTI groups of 128 (st[S_FMT] = 1)
    const int nv = st[S_FMT] ? 8 : 4;
    quant_groups(xl, part + 64, ng, nv);
#if GK_B > 1
    quant_groups(xl + st[S_XS], part + 64 + GK_GMAX, ng, nv);
#endif
#else
    // (GK_W4_ALL: every group is 128 values, quant_groups' constant nv)
    quant_groups(xl, part + 64, ng);
#if GK_B > 1
    quant_groups(xl + st[S_XS], part + 64 + GK_GMAX, ng);
#endif
#endif
  }
#endif
}

// GEMV: rows 32 hh .. 32 hh + 31 of each 64 x 64 tile
#if GK_B > 1 || defined(DEC_W4)
COLDX
#endif
void d_zero(float *__restrict part, int32_t *st) {
#ifdef DEC_W8
  // the 4 C-block accumulators only: part[64..] keeps the activation scales d_mid wrote
  for (int i = 0; i < 64; i += 16)
    aie::store_v(part + i, aie::zeros<float, 16>());
#else
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < GK_B * 32 * 16; i += 16)
    aie::store_v(part + i, aie::zeros<float, 16>());
#endif
  st[S_K] = 0;
}

#ifdef DEC_W8
#ifdef DEC_W4
// int8 and int4 weights (DEC_W4, the format per phase in st[S_FMT]). An int8 object as below: two 64-k groups, each
// [rows 0-31 | 32 scales | rows 32-63 | 32 scales] (2 x 2112 bytes), a half's 2048 int8 bytes 4 blocks of 8 rows (nb)
// x 8 tiles of 8 k (kb) at (nb * 8 + kb) * 64. An int4 object has the same size and shape with two 128-k groups: a
// half's 2048 bytes are 4 blocks of 8 rows x 16 tiles of 8 k at (nb * 16 + kb) * 32, each tile 64 int4 (two per
// byte, gen_engine.q4_into) unpacked to the int8 mmul B tile. Both: 512 bytes per block of rows, the scales at byte
// 2048 of a half, one epilogue per group and block. The kb loops stay rolled (program memory) and are not peeled:
// MM's default constructor marks the accumulator as zero, so the first mac (kb = 0) starts it from zero
void d_tile(bfloat16 *__restrict wv, bfloat16 *__restrict x, float *__restrict part, int32_t *st) {
  rnd();
  const int8_t *__restrict w = (const int8_t *)wv + 2112 * st[S_HH];
#if GK_W4_ALL
  const int w4 = 1; // every matrix int4: the int8 branches below fold away (constant gstep, nchunks, g0 shift)
#else
  const int w4 = st[S_FMT];
#endif
  const int gstep = w4 ? 128 : 64;   // k per group
  const int nchunks = w4 ? 4 : 2;    // 32-k chunks per group
  const int g0 = st[S_K] >> (w4 ? 7 : 6);
#if GK_B > 1
  const int xs = st[S_XS];
#endif
  alignas(64) bfloat16 wsb[64]; // a group's weight scales in C-block lane order: block nb at 16 nb, rows 8 nb.. twice
  alignas(64) int16_t abuf[16 * 16]; // a group's A operands: tile kb at 16 kb, [x0 k 8 kb .. 8 kb + 7 | x1 the same]
  AIE_LOOP_NO_UNROLL
  for (int t = 0; t < 2; t++) {
    const int g = g0 + t;
    // the A operands (x1 = 0 with one sequence): chunk c (k 32 c .. 32 c + 31) gives tiles 4 c .. 4 c + 3
    // (post-incremented pointers in all loops below: the core's post-increment loads and stores, no index math)
    const int16_t *__restrict px0 = (const int16_t *)x + st[S_K] + gstep * t;
#if GK_B > 1
    const int16_t *__restrict px1 = px0 + xs;
#endif
    int16_t *pab = abuf; // not restrict: the kb loops read abuf through pa in the same block
    AIE_LOOP_NO_UNROLL
    for (int c = 0; c < nchunks; c++) {
      const aie::vector<int16, 32> av = aie::load_v<32>(px0);
      px0 += 32;
#if GK_B > 1
      const aie::vector<int16, 32> bv = aie::load_v<32>(px1);
      px1 += 32;
#else
      const aie::vector<int16, 32> bv = aie::zeros<int16, 32>();
#endif
      const auto [lo, hi] = aie::interleave_zip(av, bv, 8);
      aie::store_v(pab, lo);
      aie::store_v(pab + 32, hi);
      pab += 64;
    }
    // activation scales over the C block's lanes: [xs0 x 8 | xs1 x 8]
#if GK_B > 1
    const aie::vector<float, 16> vxs =
        zip8_f32(aie::broadcast<float, 16>(part[64 + g]), aie::broadcast<float, 16>(part[64 + GK_GMAX + g])).first;
#else
    const aie::vector<float, 16> vxs = aie::broadcast<float, 16>(part[64 + g]);
#endif
    // [xs | 0]: xs (0, a power of two or NaN; quant_groups) is exact in one bf16
    const v32bfloat16 xz = bf16_pair(to_v16bfloat16(acc_of(vxs)), bf16_lanes(0));
    // weight scales: zipping the 32 row scales with themselves by 8 gives every block's 8 scales twice, in order
    const int8_t *__restrict wb = w + 4224 * t;
    const aie::vector<bfloat16, 32> vsc = aie::load_v<32>((const bfloat16 *)(wb + 2048));
    const auto [ws01, ws23] = aie::interleave_zip(vsc, vsc, 8);
    aie::store_v(wsb, ws01);
    aie::store_v(wsb + 32, ws23);
    AIE_LOOP_NO_UNROLL
    for (int nb = 0; nb < 4; nb++) {
      const int16_t *__restrict pa = abuf;
      const int8_t *__restrict pw = wb + nb * 512;
      MM mm; // zero for the first mac
      if (w4) {
        AIE_LOOP_NO_UNROLL
        for (int kb = 0; kb < 16; kb++) {
          mm.mac(aie::load_v<16>(pa), aie::unpack(aie::load_v<32>(pw).cast_to<int4>()));
          pa += 16;
          pw += 32;
        }
      } else {
        AIE_LOOP_NO_UNROLL
        for (int kb = 0; kb < 8; kb++) {
          mm.mac(aie::load_v<16>(pa), aie::load_v<64>(pw));
          pa += 16;
          pw += 64;
        }
      }
      const v16bfloat16 wsv = aie::load_v<16>(wsb + nb * 16);
      const v32bfloat16 cl = limbs(sums_f32(mm));
      // s = xs * ws: a power-of-two shift of the bf16 ws, so exact in one bf16 (over the same normal range as the f32
      // product), and C xs ws is one mac: c_hi s + c_lo s
      const v16bfloat16 s = to_v16bfloat16(mul_elem_16_2(xz, bf16_pair(wsv, wsv)));
      float *__restrict o = part + nb * 16;
      aie::store_v(o, vec_of(mac_elem_16_2(cl, bf16_pair(s, s), acc_of(aie::load_v<16>(o)))));
    }
  }
  st[S_K] += w4 ? 256 : 128;
}
#else
// int8 weights, one bf16 scale per row per 64 k: an object is two consecutive k-tiles of a panel, each
// [rows 0-31 int8 | their 32 scales | rows 32-63 int8 | their scales] (2 x 2112 bytes); the 2048 int8 bytes of a
// half are 4 blocks of 8 rows (nb) x 8 tiles of 8 k (kb), one row-major [8 k][8 n] mmul B tile each, at
// (nb * 8 + kb) * 64 (gen_engine.q8_into); the 32 scales are in row order. Per 64-k tile and block of 8 rows: C =
// sum_k x[b][k] w[n][k] in int32 (exact), then part += C * (xs[b] * ws[n]): C in two bf16 limbs, xs * ws in one
// (exact: xs is a power of two).
void d_tile(bfloat16 *__restrict wv, bfloat16 *__restrict x, float *__restrict part, int32_t *st) {
  rnd();
  const int8_t *__restrict w = (const int8_t *)wv + 2112 * st[S_HH];
  const int g0 = st[S_K] >> 6;
#if GK_B > 1
  const int xs = st[S_XS];
#endif
  alignas(64) bfloat16 wsb[64]; // a tile's weight scales in C-block lane order: block nb at 16 nb, rows 8 nb.. twice
  AIE_LOOP_NO_UNROLL
  for (int t = 0; t < 2; t++) {
    const int g = g0 + t;
    // the A operands: [x0 k 8 kb .. 8 kb + 7 | x1 the same k] for kb = 0 .. 7 (x1 = 0 with one sequence)
    const int16_t *__restrict x0 = (const int16_t *)x + st[S_K] + 64 * t;
    const aie::vector<int16, 32> a0 = aie::load_v<32>(x0), a1 = aie::load_v<32>(x0 + 32);
#if GK_B > 1
    const int16_t *__restrict x1 = x0 + xs;
    const aie::vector<int16, 32> b0 = aie::load_v<32>(x1), b1 = aie::load_v<32>(x1 + 32);
#else
    const aie::vector<int16, 32> b0 = aie::zeros<int16, 32>(), b1 = b0;
#endif
    const auto [ab01, ab23] = aie::interleave_zip(a0, b0, 8);
    const auto [ab45, ab67] = aie::interleave_zip(a1, b1, 8);
    const aie::vector<int16, 16> A[8] = {ab01.extract<16>(0), ab01.extract<16>(1), ab23.extract<16>(0),
                                         ab23.extract<16>(1), ab45.extract<16>(0), ab45.extract<16>(1),
                                         ab67.extract<16>(0), ab67.extract<16>(1)};
    // activation scales over the C block's lanes: [xs0 x 8 | xs1 x 8]
#if GK_B > 1
    const aie::vector<float, 16> vxs =
        zip8_f32(aie::broadcast<float, 16>(part[64 + g]), aie::broadcast<float, 16>(part[64 + GK_GMAX + g])).first;
#else
    const aie::vector<float, 16> vxs = aie::broadcast<float, 16>(part[64 + g]);
#endif
    // [xs | 0]: xs (0, a power of two or NaN; quant_groups) is exact in one bf16
    const v32bfloat16 xz = bf16_pair(to_v16bfloat16(acc_of(vxs)), bf16_lanes(0));
    // weight scales: zipping the 32 row scales with themselves by 8 gives every block's 8 scales twice, in order
    const int8_t *__restrict wb = w + 4224 * t;
    const aie::vector<bfloat16, 32> vsc = aie::load_v<32>((const bfloat16 *)(wb + 2048));
    const auto [ws01, ws23] = aie::interleave_zip(vsc, vsc, 8);
    aie::store_v(wsb, ws01);
    aie::store_v(wsb + 32, ws23);
    AIE_LOOP_NO_UNROLL
    for (int nb = 0; nb < 4; nb++) {
      const int8_t *__restrict wnb = wb + nb * 512;
      MM mm;
      mm.mul(A[0], aie::load_v<64>(wnb));
      AIE_LOOP_UNROLL_FULL
      for (int kb = 1; kb < 8; kb++)
        mm.mac(A[kb], aie::load_v<64>(wnb + kb * 64));
      const v16bfloat16 wsv = aie::load_v<16>(wsb + nb * 16);
      const v32bfloat16 cl = limbs(sums_f32(mm));
      // s = xs * ws: a power-of-two shift of the bf16 ws, so exact in one bf16 (over the same normal range as the f32
      // product), and C xs ws is one mac: c_hi s + c_lo s
      const v16bfloat16 s = to_v16bfloat16(mul_elem_16_2(xz, bf16_pair(wsv, wsv)));
      float *__restrict o = part + nb * 16;
      aie::store_v(o, vec_of(mac_elem_16_2(cl, bf16_pair(s, s), acc_of(aie::load_v<16>(o)))));
    }
  }
  st[S_K] += 2 * TK;
}
#endif
#else
void d_tile(bfloat16 *__restrict w, bfloat16 *__restrict x, float *__restrict part, int32_t *st) {
#if GK_B > 1
  const bfloat16 *__restrict xp = x + st[S_K];
  const bfloat16 *__restrict yp = xp + st[S_XS];
  const Vb16 x0 = aie::load_v<16>(xp), x1 = aie::load_v<16>(xp + 16), x2 = aie::load_v<16>(xp + 32),
             x3 = aie::load_v<16>(xp + 48);
  const Vb16 y0 = aie::load_v<16>(yp), y1 = aie::load_v<16>(yp + 16), y2 = aie::load_v<16>(yp + 32),
             y3 = aie::load_v<16>(yp + 48);
  const bfloat16 *__restrict wb = w + 32 * st[S_HH] * TK;
  for (int r = 0; r < 32; r++) {
    const bfloat16 *__restrict wr = wb + r * TK;
    const Vb16 w0 = aie::load_v<16>(wr), w1 = aie::load_v<16>(wr + 16), w2 = aie::load_v<16>(wr + 32),
               w3 = aie::load_v<16>(wr + 48);
    AccF16 acc;
    acc.from_vector(aie::load_v<16>(part + r * 16));
    acc = aie::mac(acc, w0, x0);
    acc = aie::mac(acc, w1, x1);
    acc = aie::mac(acc, w2, x2);
    acc = aie::mac(acc, w3, x3);
    aie::store_v(part + r * 16, acc.to_vector<float>());
    AccF16 acc2;
    acc2.from_vector(aie::load_v<16>(part + 512 + r * 16));
    acc2 = aie::mac(acc2, w0, y0);
    acc2 = aie::mac(acc2, w1, y1);
    acc2 = aie::mac(acc2, w2, y2);
    acc2 = aie::mac(acc2, w3, y3);
    aie::store_v(part + 512 + r * 16, acc2.to_vector<float>());
  }
  st[S_K] += TK;
}
#else
  const bfloat16 *__restrict xp = x + st[S_K];
  const Vb16 x0 = aie::load_v<16>(xp);
  const Vb16 x1 = aie::load_v<16>(xp + 16);
  const Vb16 x2 = aie::load_v<16>(xp + 32);
  const Vb16 x3 = aie::load_v<16>(xp + 48);
  const bfloat16 *__restrict wb = w + 32 * st[S_HH] * TK;
  for (int r = 0; r < 32; r++) {
    AccF16 acc;
    acc.from_vector(aie::load_v<16>(part + r * 16));
    const bfloat16 *__restrict wr = wb + r * TK;
    acc = aie::mac(acc, aie::load_v<16>(wr), x0);
    acc = aie::mac(acc, aie::load_v<16>(wr + 16), x1);
    acc = aie::mac(acc, aie::load_v<16>(wr + 32), x2);
    acc = aie::mac(acc, aie::load_v<16>(wr + 48), x3);
    aie::store_v(part + r * 16, acc.to_vector<float>());
  }
  st[S_K] += TK;
}
#endif
#endif

// out[0..16) = bf16(bf16(silu(a)) * b) from 16 gate (a) and 16 up (b) row sums. exp(-a), -a clamped to 80: a gate
// pre-activation below -88 would give infinity and 1 / inf = NaN (Qwen3 last layers reach it); silu(a) is ~0 there
// either way
static inline void silu_mul16(const float *__restrict a, const float *__restrict b, bfloat16 *__restrict out) {
  const Vb16 abf = bf_of(a);
  const Vb16 bbf = bf_of(b);
  alignas(64) float e[16];
  const aie::vector<float, 16> na = aie::mul(abf, aie::broadcast<bfloat16, 16>(-1.0f)).to_vector<float>();
  const aie::vector<float, 16> cap = aie::broadcast<float, 16>(80.0f);
  aie::store_v(e, aie::select(na, cap, aie::gt(na.cast_to<int32_t>(), cap.cast_to<int32_t>())));
  vexp16(e);
  aie::store_v(e, aie::add(aie::load_v<16>(e), aie::broadcast<float, 16>(1.0f)));
  vrecip16(e);
  const AccF16 sg(aie::load_v<16>(e));
  const Vb16 s = Vb16(to_v16bfloat16(mul_elem_16_2(bf16_pair(abf, abf), limbs(v16accfloat(sg)))));
  aie::store_v(out, to_bf(aie::mul(s, bbf)));
}

#if GK_B == 1
// end of a panel (32 rows of this core): bf16 -> the 32 values fill the unit; SiLU (S_EPI 1, two panels per unit)
// -> rows 0-15 gate (a), 16-31 up (b), 16 values bf16(bf16(silu(a)) * b) at 16 j (j = panel within the unit); the
// LM head (S_EPI 2) -> the 32 row sums as they are, f32: rows 0-15 fill the unit, rows 16-31 wait in scr[0..32)
// for d_out (the logits are not rounded to bf16: that rounding alone cost more KL than any other single step and
// made 3 % of the top logits exact ties). w4: compiled for size (once per panel; program memory)
#ifdef DEC_W4
COLDX
#endif
void d_fin(float *__restrict part, bfloat16 *__restrict out, bfloat16 *__restrict scr, int32_t *st) {
  rnd();
#ifdef DEC_W8
  // int8: part holds the C blocks [b0 rows 8 nb.. | b1 rows 8 nb..]; sequence 0's rows 0-15 and 16-31
  const aie::vector<float, 16> av = zip8_f32(aie::load_v<16>(part), aie::load_v<16>(part + 16)).first;
  const aie::vector<float, 16> ev = zip8_f32(aie::load_v<16>(part + 32), aie::load_v<16>(part + 48)).first;
  if (st[S_EPI] == 2) {
    aie::store_v((float *)out, av);
    aie::store_v((float *)scr, ev);
    return;
  }
  alignas(64) float a[16], e[16];
  aie::store_v(a, av);
  aie::store_v(e, ev);
#else
  if (st[S_EPI] == 2) {
    row_sums16(part, (float *)out);
    row_sums16(part + 256, (float *)scr);
    return;
  }
  alignas(64) float a[16], e[16];
  row_sums16(part, a);
  row_sums16(part + 256, e);
#endif
  if (st[S_EPI] == 0) {
    aie::store_v(out, bf_of(a));
    aie::store_v(out + 16, bf_of(e));
    return;
  }
  const int j = st[S_U];
  st[S_U] = j ^ 1;
  silu_mul16(a, e, out + 16 * j);
}
#endif

#if GK_B > 1
// end of a panel for every sequence (batched): as d_fin, into the staged units at scr + GK_SCR_STG (32 values
// each: unit b for sequence b; the LM head stages rows 0-15 of every sequence in units 0 .. GK_B-1 and rows 16-31
// in units GK_B .. 2 GK_B-1), sent by d_out after the panel group. j (S_U) is the panel within the unit: always 0
// with one panel per unit, 0 / 1 for SiLU. The down projection's K slices accumulate their row sums in
// scr + GK_SCR_PA: the first slice stores them, each middle slice adds and stores, the last slice adds and finishes.
// w4: compiled for size (once per panel; program memory)
#ifdef DEC_W4
COLDX
#endif
void d_fin2(float *__restrict part, bfloat16 *__restrict scr, int32_t *st) {
  rnd();
  const int j = st[S_U];
  st[S_U] = j + 1 == st[S_PPO] ? 0 : j + 1;
  const int pan = st[S_PAN];
  st[S_PAN] = pan + 1;
  float *__restrict pa = (float *)(scr + GK_SCR_PA);
#ifdef DEC_W8
  // int8: the C blocks unzipped into each sequence's rows 0-15 (a0 / a1) and 16-31 (e0 / e1)
  const auto [a0, a1] = zip8_f32(aie::load_v<16>(part), aie::load_v<16>(part + 16));
  const auto [e0, e1] = zip8_f32(aie::load_v<16>(part + 32), aie::load_v<16>(part + 48));
#endif
  AIE_LOOP_NO_UNROLL
  for (int b = 0; b < GK_B; b++) {
    alignas(64) float a[16], e[16];
#ifdef DEC_W8
    aie::store_v(a, b == 0 ? a0 : a1);
    aie::store_v(e, b == 0 ? e0 : e1);
#else
    row_sums16(part + 512 * b, a);
    row_sums16(part + 512 * b + 256, e);
#endif
    float *__restrict q = pa + (GK_PW2MAX * b + pan) * 32;
#ifdef DEC_W4
    // w4 (program memory): one store path for the first slice (1) and a middle slice (3, after the add)
    const int w2h = st[S_W2H];
    if (w2h >= 2) { // a later K slice: add the kept row sums
      aie::store_v(a, aie::add(aie::load_v<16>(a), aie::load_v<16>(q)));
      aie::store_v(e, aie::add(aie::load_v<16>(e), aie::load_v<16>(q + 16)));
    }
    if (w2h & 1) { // first (1) or middle (3) K slice: keep the 32 row sums
      aie::store_v(q, aie::load_v<16>(a));
      aie::store_v(q + 16, aie::load_v<16>(e));
      continue;
    }
#else
    if (st[S_W2H] == 1) { // first K slice of the down projection: keep the 32 row sums
      aie::store_v(q, aie::load_v<16>(a));
      aie::store_v(q + 16, aie::load_v<16>(e));
      continue;
    }
    if (st[S_W2H] >= 2) { // a later K slice: add the kept row sums
      aie::store_v(a, aie::add(aie::load_v<16>(a), aie::load_v<16>(q)));
      aie::store_v(e, aie::add(aie::load_v<16>(e), aie::load_v<16>(q + 16)));
#if GK_W2S > 2
      if (st[S_W2H] == 3) { // middle slice: keep the updated sums
        aie::store_v(q, aie::load_v<16>(a));
        aie::store_v(q + 16, aie::load_v<16>(e));
        continue;
      }
#endif
    }
#endif
    bfloat16 *__restrict out = scr + GK_SCR_STG + 32 * b;
    if (st[S_EPI] == 2) { // LM head: the row sums in f32 (see d_fin)
      aie::store_v((float *)out, aie::load_v<16>(a));
      aie::store_v((float *)(out + 32 * GK_B), aie::load_v<16>(e));
      continue;
    }
    if (st[S_EPI] == 0) {
      aie::store_v(out, bf_of(a));
      aie::store_v(out + 16, bf_of(e));
      continue;
    }
    silu_mul16(a, e, out + 16 * j);
  }
}

#endif

// one 32-value output unit sent from scr. A linear phase: GK_B = 1: the LM head's second unit (rows 16-31, f32,
// left in scr by d_fin); batched: the next staged unit (d_fin2). A non-GEMV phase: half (S_U & 1) of 64-value unit
// S_U >> 1; conv: YU y units, then the new state (unit k: slot k / YU, channels 64 (k % YU) ..); attention: the
// core's heads' o (HC units each), the [m l] unit (f32: m l of the heads, then zeros), then (last split) k (core 0)
// or v (core 1), HC units. GK_LM_HDRAIN (gen_design passes xl too): the K_HD phase's unit S_U = GK_D / 64 b + j
// is this core's half of values 64 j .. 64 j + 63 of sequence b's normed hidden state, kept at GK_XL_V by d_mid
#if GK_LM_HDRAIN
COLDX void d_out(bfloat16 *__restrict xl, bfloat16 *__restrict scr, bfloat16 *__restrict out, int32_t *st) {
  if (st[S_KIND] == K_HD) {
    const int u = st[S_U];
    st[S_U] = u + 1;
    copy_bf(xl + GK_XL_V + 64 * u + 32 * st[S_HH], out, 32);
    return;
  }
#else
COLDX void d_out(bfloat16 *__restrict scr, bfloat16 *__restrict out, int32_t *st) {
#endif
#if GK_B == 1
  if (st[S_EPI] == 2) { // LM head: second 16 f32 logits (rows 16..31 of this core)
    copy_bf(scr, out, 32);
    return;
  }
#else
  if (st[S_KIND] != K_ATT && st[S_KIND] != K_CONV) { // a linear phase: next staged 32-value unit
    const int u = st[S_EMIT];
    st[S_EMIT] = u + 1 == st[S_NEMIT] ? 0 : u + 1;
    copy_bf(scr + GK_SCR_STG + 32 * u, out, 32);
    return;
  }
#endif
  const int u2 = st[S_U];
  st[S_U] = u2 + 1;
  const int u = u2 >> 1, half = u2 & 1;
  const bfloat16 *__restrict src;
#if GK_HAS_CONV
  if (st[S_KIND] == K_CONV) {
    src = (u < YU ? scr + C_Y + 64 * u
                  : scr + C_NS + ((unsigned)(u - YU) / YU) * CPC + ((unsigned)(u - YU) % YU) * 64) + 32 * half;
  } else
#endif
  if (u < OU) {
    src = scr + A_O + 64 * u + 32 * half;
  } else if (u == OU) { // [m l]: the first half is A_ML as it is (att_norm zeroed the lanes past 2 GK_QPC), then zeros
    aie::store_v((float *)out, half ? aie::zeros<float, 16>() : aie::load_v<16>((const float *)(scr + A_ML)));
    return;
  } else {
    src = scr + (st[S_HH] ? A_V : A_K) + 64 * (u - OU - 1) + 32 * half;
  }
  copy_bf(src, out, 32);
}

} // extern "C"
