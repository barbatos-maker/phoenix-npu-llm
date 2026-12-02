# Design

## The hardware as the engine uses it

```
DDR (weights, KV caches, activations)
  └─ 8 read channels ("lanes", 2 per column)
       └─ memory tile (one per column)
            └─ 2 cores per lane → 16 AIE2 cores (64 KB data memory, 16 KB program memory each)
```

- Phoenix's NPU has 5 columns × 4 cores; IRON exposes 4 columns (16 cores). Each core does bf16 × bf16
  multiply-accumulate into f32 natively. It has no scalar floating-point unit: a scalar float multiply or compare
  is a software routine.
- Weights are re-laid out at load time into 64 × 64 tiles (4,096 values, one "object"), in the order each lane
  streams them, so every lane reads one contiguous run. int8 tiles carry a bf16 scale per row per 64 inputs (4,224
  bytes per tile). An int4 object has the same size and holds 64 rows × 256 inputs: two 128-input groups, each with
  a bf16 scale per row, so int4 and int8 matrices stream through the same buffers and one build.
- The two cores of a lane take the upper and lower 32 rows of each tile. Each core keeps the full residual stream
  and the current input vector.
- Outputs: each core makes 64-value units, the memory tile joins two of them into 128-value objects that go back
  to DDR and become the next phase's input.

## One token

1. **Host** writes the token's embedding row and the position words (RoPE values, KV-cache block ranges) into the
   activation buffer.
2. **NPU, one run.** One runtime sequence covers every layer: input norm → q/k/v(/gate) (or the short-conv input
   projection) → attention over the KV cache in DDR (or the conv mixer) → output projection → MLP norm → gate/up
   with SiLU → down → residual; then the final norm and the LM head. Per token only the position and the cache
   block counts change (`DispatchTime` parameters); the instruction stream (about 0.4–0.9 MB) for the next token is
   built while this one runs.
3. **Host** reads the logits and samples the next token.

Prompts (prefill): positions 0..n-2 go through NPU GEMMs (16 cores, 64 × 64 tiles) that read the decode engine's
own weight buffers at the right offsets (int8 and int4 tiles are dequantized to bf16 on the cores), while norms,
RoPE and attention run on the CPU in PyTorch (f32 attention, bf16 elsewhere, the residual stream in f32 when the
cores keep it in f32). Keys, values and conv states are written straight into the engine's state buffer; the last
prompt token runs through the engine and gives the first logits.

## Attention over the cache

The 8 lanes are split as KV heads × cache splits; a core takes half of the query heads of its KV head. Each lane
walks its share of the cached positions in block objects (16 or 32 positions per object) with an online softmax
(running maximum and sum); the splits are merged in the output projection's prologue. The current token's key and
value are folded in by the last split and written back to the cache.

Scores are computed for 16 positions at a time: the 16 dot products, the scaling, the mask, the subtraction of the
running maximum, the exp and the sum are vector operations, and the maximum is found on integer keys. The first
version did this one position at a time and spent most of its time in the software float routines. Decode speed
with a 6,000-token prompt in the cache, before → after (short contexts did not change):

| Model | Weights | Before | After |
|---|---|---|---|
| Llama-3.2-1B | int8 | 8.95 tokens/s | 15.55 |
| Llama-3.2-1B | bf16 | 6.12 | 8.89 |
| Qwen3-Embedding-0.6B (as a decoder) | bf16 | 9.45 | 12.76 |
| LFM3-1.7B | int8 | 11.45 | 12.76 |

`--tune sexp=1` replaces the exact exp of the softmax by a shorter one (a little faster at thousands of positions,
logits a little noisier); it is off by default.

## Number formats

- **Weights** are bf16, int8 with a bf16 scale per row per 64 inputs, or int4 with a bf16 scale per row per 128
  inputs (below).
- **Between operations** values are bf16; norms, RoPE, softmax and SiLU compute in f32.
- **Integer matrices.** With int8 or int4 weights the decode cores do not turn the weights into bf16. Each matrix
  input is quantized in place to int16 per 64-value group, with a power-of-two scale (the smallest that keeps the
  group's largest magnitude within the int16 range, so `x × scale` is exact in f32 and only the rounding to an
  integer loses anything). The native int16 × int8 MAC sums into int32 (int4 weights are unpacked to int8 first);
  each group's sum is scaled once by activation scale × weight scale, which is a shift of the bf16 weight scale and
  therefore exact, and accumulated in f32.
- **Logits** leave the cores as f32. A bf16 logit near the top has steps of 0.06–0.25, so two candidates often
  round to the same value; with f32 logits the exact ties are gone and, over 5,120 positions against the precise
  reference, the KL divergence fell to 0.55 (Llama-3.2-1B), 0.72 (Qwen3-1.7B) and 0.86 (LFM3-1.7B) of its former
  value with bf16 weights (0.86 / 0.94 / 0.94 with int8). Decoding became about 1 % slower at most.
- **Residual stream** (`res32`): kept in f32 inside the cores and in the prompt path, rounded to bf16 only where a
  norm reads it, instead of being rounded at every add. On top of the f32 logits this took the KL to 0.77 / 0.61 /
  0.75 of its value with bf16 weights and 0.91 / 0.89 / 0.86 with int8, at the same speed (alternating runs
  differed by 0.2 %). It costs two more bytes of core data memory per hidden value and sequence, so the plan turns
  it on only when the core's 64 KB take it. Every model that has run has it on.

## What the cores lack, and how it is computed anyway

| Missing | Done instead |
|---|---|
| f32 multiply (vector: emulated, scalar: software) | split an f32 into two bf16 "limbs" (high + rest); a bf16 MAC accumulates exact products in f32, so an f32 times a bf16 is one MAC (mlir-aie's `bf16_limbs.h`) |
| exp | 2^k · e^r: k by the 1.5·2²³ rounding trick, e^r by a polynomial, 2^k added into the exponent bits (adapted from mlir-aie's `exp_f32.h`) |
| divide, sqrt | 1/√x from the 0x5f3759df bit trick plus Newton steps in limbs; 1/x as (1/√x)² |
| int → float | decode needs none: int8 / int4 weights multiply int16 activations on the integer MAC (above). The prompt GEMMs still dequantize weights to bf16: for int4, the int16 `0x4308 + q` is the bf16 bit pattern of 136 + q, and one two-term MAC gives (136 + q)·s − 136·s = q·s exactly, so no `to_float` conversion is needed |
| scalar float compare | the softmax's running maximum is found on the floats' bit patterns as integers |
| rounding | the core starts in truncating mode; every kernel that converts to bf16 sets round-to-nearest-even (without it the logits' cosine drops to 0.996–0.999) |
| overflow guard | exp's input is capped at 80 (a very negative SiLU gate made exp(−a) infinite and its reciprocal NaN in Qwen3's last layers) |
| 16 KB program memory | the model's sizes are compile-time constants (one build per model); code that runs once per phase is size-optimized |

## Models as data

What differs between the decoder-only families the core program covers is host-side: the names of config keys and
weights, matrices stored fused (q|k|v, gate|up), where the RoPE table comes from (plain, YaRN, a second table for
window layers, rotation of a part of each head, layers without rotation), and scalars a model applies around its
blocks. `gen_family.py` holds one table entry per family; `gen_spec.Spec` reads its shapes through the entry and
`gen_engine` packs the weights through it. Scalars are folded into weights on the host, and a model with an odd
number of query heads per KV head gets one zero query head per KV head. A hidden size below 1,024 (every lane needs
two 64-row panels of every matrix) is run at 1,024 with zero channels: zero embedding columns and zero rows in
every matrix that writes the residual stream keep the added channels at exactly zero, and the norms' mean divides
by the model's own width. The core program has compile-time switches for norms on both sides of a block, the
attention output gate, q/k norms, short-conv layers and biases; nothing else in it is model-specific.

Eleven families are in the table. Models of six of them have run against a CPU reference (`llama`, `qwen2`, `qwen3`,
`lfm3`, `lfm2`, `kanana2_tiny`); four entries (`smollm3`, `granite`, `phi3`, `ministral3`) have run only as small
random-weight models built by `fam_synth.py`, which test the table entry and nothing about a real model's
quality; `mistral` has not run.

## Linear-layer biases

A bias is one more input column whose input is 1. A matrix with a bias is stored with one more weight object per
panel behind its last input columns, with the bias in that object's first column; the input vector gets `1 0 0 …`
behind its last value, and the tile loop of the matrix-vector product runs one object longer. The kernels that
multiply are unchanged, so the bias is added inside the f32 row sums, before the one rounding to bf16. There are
four such matrices per attention layer (q|k|v, output, gate|up, down), and each can have a bias. The cores write
the 1 themselves behind the normed vector and behind the merged attention output; the down projection's 1 sits
behind the MLP activations in DDR and arrives with its input.

- **int8.** The bias column holds the int8 value 1 and the row's scale there is the bias itself, a bf16 value, so
  the cores reproduce the checkpoint's bias exactly instead of rounding it once more.
- **Prompts.** The prompt GEMM reads the same weight buffers and gets the same `1 0 0 …` columns, so a prompt and
  a decode step compute the same sum.
- **Cost.** One more object per 64 rows of a biased matrix, and program memory: +208 bytes with q / k / v biases
  (the same shape built with and without them: 13,712 → 13,920 bytes in bf16), +288 with all four. A model without
  biases compiles none of this code.

Which families take biases, and which of them have run: [usage.md](usage.md#what-is-accepted).

## int4 weights (W4A16 g128)

`--w4` stores the layer matrices and the LM head as signed int4, one bf16 scale per row per 128 inputs, with the
16-bit activations of the section above. Decoding reads half the bytes of int8, and the decode time follows
(Llama-3.2-1B in one series of runs: 67.4 ms per token with int8, 33.8–34.1 with int4 layers and an int8 LM head,
30.2 with the LM head in int4 as well; [usage.md](usage.md#int4-weights---w4)).

- **Which matrices.** An int4 object holds 256 inputs, so a matrix is int4 when its input width is a multiple of
  256; the others and short-conv projections stay int8 in the same build. An MLP width 128 short of a multiple of
  256 (Kanana-2 1.3B: 5,760) gets one zero group in the down projection's input (5,888): zero weight columns, zero
  activations behind the MLP output, scale 0, so it adds exactly 0 and the down projection can be int4 too. Kanana-2
  1.3B: 35.8 ms per token with `--w4`, against 69.7 ms with the down projections left in int8 (`w4_w2=0`).
- **LM head with exact top logits.** The LM head is the largest single matrix of a small model, but an int4 LM head
  moves the top of the distribution. The cores therefore keep the final normed hidden state before they quantize it,
  and after the LM head an extra phase lets lane 0 send it back to DDR next to the logits (one more drain, no extra
  core data memory). The host recomputes the 64 highest int4 logits as f32 dot products with the checkpoint's bf16
  rows of those tokens. With Llama-3.2-1B this saved 130 MiB of weight buffers and 13 % of the decode time against
  an int8 LM head, for 1.5–2.2 ms of host work per token and +0.001 to +0.004 of KL.
- **No int8 code when nothing is int8.** When every matrix of the decode program is int4, the core program is
  compiled without its int8 matrix branch, which leaves room in the 16 KB of program memory.
- **Scales.** The engine packs `rtn_v1` itself: per group, the best of eight scale candidates by squared rounding
  error. `pack_w4.py` packs calibrated recipes offline from English and Korean text (`awq_v1`: the same search scored
  by activation-weighted error; `gptq_v1`: GPTQ with that search for the scales), one layer at a time from the
  memory-mapped checkpoint, and keeps for every matrix the candidate with the least output error on held-out text.
  The result goes into the packed-weight cache (below), from which the engine loads it like its own packing. Plain
  rounding loses noticeably, more for Korean than for English (on Llama-3.2-1B the down projections carried about
  64 % of the KL); the calibrated recipes and keeping the down projections in int8 recover much of it. Numbers:
  [usage.md](usage.md#int4-quality-and-the-offline-packer-pack_w4py).

## What fits a core

`gen_spec.Plan` decides, before anything is compiled, which rows each lane computes and what every core must hold,
and refuses a shape with the reason:

- **Hidden size.** The limit is the format of one streamed object, not the residual stream: the input vector is one
  object of 4,096 values, and models with norms on both sides of a block put two norm-weight vectors into one
  object, so they stop at 2,048. For a single sequence the 64 KB of data memory end later: a synthetic shape with
  hidden size 3,840 and an MLP of 16,384 links with 208 bytes free, hidden size 4,096 with the same MLP does not
  fit. The widest real model that has run is Kanana-2 3B (hidden size 2,560, int8).
- **Data memory.** `Plan.core_data()` adds up the buffers, the stack and a reserve for constants; `gen_fit.py`
  compiles a build from the `config.json` alone and reads what the link used. For the builds measured the two
  agree within the 128 bytes reserved for constants.
- **Program memory.** The builds use 11.9–15.9 KB of the 16 KB. int4 builds carry both matrix formats and the
  hidden-state drain; all 18 int4 builds checked with `gen_fit.py` (one and two sequences, the supported models
  including LFM2.5-1.2B and Qwen2.5-1.5B) link, with 1,424–3,648 bytes free for one sequence and at least 496 bytes
  for the tightest two-sequence build. Models with short conv, an attention gate and both norms in one program
  (LFM3) do not fit with the integer matrix path and run in bf16.
- **Two sequences** need both inputs side by side in the core's input buffer (9,216 values in that build). When
  the results were measured (2026-11-27), models in which many query heads share one KV head (MiniCPM5: 16 / 2,
  Kanana-2 3B: 32 / 8 with head size 128) needed 13,312 values, an int8 two-sequence build needed half the MLP width
  to be a whole number of 128-column weight objects (Kanana-2 1.3B: 2,880 is not), and half the MLP width had to fit
  one object of 4,096 values (Qwen2.5-1.5B: 4,480 does not); the plan refused these. The down projection of a
  two-sequence build is now split into 2 to 4 K slices, and the current plan accepts the two-sequence shapes of
  these models as well (int4 builds pad Kanana-2 1.3B's MLP width, below). Two-sequence runs of them have not been
  measured; the speculative decoding below uses such builds for Qwen2.5-1.5B and Kanana-2 1.3B.

## How it got fast

Numbers as measured when each step was made (LFM3-1.7B unless noted); current values are in
[results.md](results.md).

| Problem | Change | Effect |
|---|---|---|
| ~14 ms per JIT call (the design's identity hash is recomputed) | call the compiled kernel directly | 0.23 ms |
| GEMM bound by data movement | 64 × 64 tiles, 16-row input bands, pre-tiled weights | 1.4–1.6x, up to 2.5 TFLOPS bf16 |
| decode reads every weight once per token | matrix-vector design using all 8 DDR read channels | close to the NPU's read rate |
| bytes read set the speed | int8 weights with per-64 bf16 scales, dequantized on the cores | ~2x decode |
| CPU ↔ NPU round trips per layer | every small op on the cores too | bf16 6.6, int8 12.4 tokens/s |
| 25 NPU runs per token | one runtime sequence over all layers, 8 numbers change per token, next stream prefetched | 6.8 / 12.7 tokens/s |
| prompts token by token | prompt GEMMs on the engine's weight buffers, int8 dequantized on the cores | 33-token prompt 4.9 s → 0.57 s |
| 4,096-token cache limit | cache layout and block splits | longer caches (6,000-token prompts are in the regression set) |
| PyTorch's OpenMP workers spinning 200 ms after every op | `KMP_BLOCKTIME=0` | same speed, far less CPU power between tokens |
| attention one cached position at a time, in software float routines | 16 positions per block as vectors | Llama int8 at 6,000 tokens: 8.95 → 15.55 tokens/s |
| logits and residual stream rounded to bf16 | f32 logits, f32 residual stream where it fits | KL to the precise reference 0.43–0.65 of before (bf16 weights), same speed |
| int8 bytes still set the speed | int4 layer matrices (W4A16 g128) on the int16 × int8 MAC | Llama-3.2-1B 67.4 → 33.8–34.1 ms per token, weight buffers 1,217 → 739 MiB |
| the int8 LM head is the largest matrix left | int4 LM head, top-64 logits recomputed exactly on the host | Llama-3.2-1B 30.2 ms per token, 609 MiB |
| Kanana-2's MLP width (5,760) kept its down projection int8 | one zero group in the down projection's input | Kanana-2 1.3B 69.7 → 35.8 ms per token |
| plain int4 rounding loses accuracy, Korean most | offline calibrated packer (AWQ-style, guarded GPTQ) | Llama-3.2-1B KL 0.41 → 0.21 at the same speed (0.067 with int8 down projections) |
| packing the weights at every start | packed-weight cache, compile before packing | warm server start 24–40 s → 4–9 s |
| int4 dequantization in the prompt GEMM | 14 instead of 36 bundles in the inner loop | int4 GEMM 1.54–1.66 TFLOPS, prompt GEMM time −10 % (1,024-token prompts) |
| one token per NPU run for one user | prompt-lookup drafts checked by the two-sequence program on one KV cache | Llama-3.2-1B int4: 1.80x on repeated text, 1.00–1.02x on chat |

## Conversation continuation

`Engine.feed(ids, start=K)` keeps positions 0..K-1 and processes the rest: RoPE positions start at K, the
prefill's attention reads the cached keys/values of 0..K-1 back from the state buffer (queries in blocks of 128
with a causal mask), and short-conv layers start from the saved conv state instead of zero padding. Three or fewer
new positions go through decode steps. The decode kernel already ignores cache positions beyond the current one,
so it needed no change. The server keeps, per sequence slot, the tokens its state holds and continues any prompt
that starts with them (conv models: only from the very end of what is held).

## Two sequences per run (`batch=2`)

Decode is bound by reading the weights, so using each weight tile for two sequences raises throughput:

- **Layout.** Activations and state get one region per sequence (`Plan.ACTS` / `Plan.STS` apart). Sequence 0's
  region is the single-sequence layout, so the single-sequence program runs sequence 0 alone on the same buffers.
- **Phases per layer.** Linear + norm (both inputs) → mixer of sequence 0 → mixer of sequence 1 → output
  projection → gate/up → down in K slices. Each core holds both inputs side by side, a residual stream and
  accumulators per sequence; a weight tile is read once and multiplied with both inputs.
- **Down projection in K slices.** Two full MLP-width inputs do not fit next to everything else in 64 KB, so the
  down projection streams its weights in 2 to 4 K slices (the fewest whose inputs fit); the earlier slices' row sums
  wait in the core's scratch and the last slice adds them.
- **Outputs.** A panel group's two output units are staged in scratch and sent one after the other; the runtime
  writes them to each sequence's region.
- **Result.** bf16 1.93–1.94x; int8 1.25–1.41x: in int8 the cores' dequantization plus the doubled multiplies
  outrun the data arriving, so the cores become the limit. These numbers are from the earlier int8 path, which
  dequantized every weight tile to bf16 on the cores; the integer MAC path that replaced it is not part of that
  measurement.

## Speculative decoding on one KV cache (`shared_kv=1`)

For one user, the second sequence of the two-sequence program can check a guessed token instead of serving a second
request. With `--tune batch=2 --tune shared_kv=1` both rows of a two-sequence run use one sequence's KV cache: row 0
decodes the current token at position t, row 1 a draft token at t + 1 that attends to positions 0..t, including the
key and value row 0 has just written (the design orders row 0's cache write before row 1's read). The core program
and the weights are those of `batch=2`, unchanged; only row 1's KV-cache offsets point at row 0's cache, so the
state holds one sequence and the build costs about 30 MB more than one sequence alone.

- **Drafts.** `src/spec_draft.py` looks up the longest suffix of prompt + output (2 to 4 tokens) that occurred
  before and proposes the token that followed it there: no draft model, a few microseconds per token. Prompts that
  quote or edit earlier text (code edits, retrieval, repeated text) get many hits; free chat gets few.
- **Exactness.** A draft is kept only when the token picked from row 0's logits equals it; then row 1's logits give
  the next token at once and decoding moves two positions. A rejected draft leaves its key and value in slot t + 1,
  which the next step overwrites before anything reads it. Under greedy decoding the output is the plain one, up to
  the rounding difference between the one- and two-sequence programs (the down projection sums its K slices in
  another order). A step without a draft runs the one-sequence program, so misses cost nothing.
- **Coverage.** Attention-only models (no conv state to roll back), checked on Llama-3.2-1B, Qwen2.5-1.5B,
  TinyLlama-1.1B, Qwen3-1.7B and Kanana-2 1.3B (including its 1,024-position window layers at the window's edge).
  Results: [results.md](results.md#speculative-decoding).

## Start-up

- The NPU programs are compiled from the plan alone before any weight buffer exists, so the compiler's memory peak
  does not sit on top of the pinned weights.
- Packed weights are cached on disk under a SHA-256 key over the checkpoint headers, the weight layout, the packing
  code and the int4 recipe, and read straight into the NPU buffers: a warm server start went from 24–40 s to 4–9 s.
  The offline int4 packer writes into the same cache.
- The state buffer comes zeroed from its allocation, so the KV cache (up to several hundred MB) is not cleared and
  synced again at start.

## Limits and what was not done

- Decode speed follows the bytes read per token. Through the eight read channels the NPU read 25–27 GB/s in a
  pass-through probe (3.8 GB/s through one channel); the same chip's integrated GPU decodes 2.5–2.6 times faster
  with llama.cpp. The NPU's Turbo power mode raised the read rate to 28.7 GB/s and Llama int8 decode by 11 %, for
  42 % more energy per token.
- The prefill's attention runs on the CPU and grows with the square of the prompt length. It stays f32: on this CPU
  PyTorch's bf16 attention was 2.13 times slower than f32 (`prefill_attn`).
- The prompt GEMMs dequantize int4 and int8 weights to bf16 before the bf16 MAC. A rewrite of the int4 dequantization
  (scale table from 7 shuffles, no int → float conversion, one flattened loop) cut its inner loop from 36 to 14
  instruction bundles; the int4 GEMM now reaches 1.54–1.66 TFLOPS, and Llama-3.2-1B with int4 weights processes
  1,024-token prompts at 443–473 tokens/s. The gate/up output is rearranged through a strided view instead of an
  index gather, which removes a large temporary in the MLP part of the prefill.
- **Next step for prompts (not built).** A standalone microbenchmark of the native int8 × int4 matrix multiply
  (`mmul<4,8,8,int8,int8>` with the int4 weights unpacked to int8) reached 2.69–2.80 TFLOPS on the cores, 1.62–1.69
  times the int4 dequantization plus bf16 GEMM, with outputs exact against its bf16 reference. Using it in the
  prefill means quantizing the prompt activations to int8, which changes the prompt arithmetic; it is the main
  remaining speedup for prompts.
- Not built: norms on the output side of a block only, head size 256, more than 8 KV heads, GELU and ungated
  MLPs, LayerNorm, a bias on the LM head, other mixers (state-space layers, Gated DeltaNet), mixture-of-experts.
