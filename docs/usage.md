# Usage

All commands run from the repository through `scripts\run.cmd <script> [args]`: the environment comes from
`scripts\env.cmd` and the working directory is `src\`, so file arguments are relative to `src\` (the examples use
`..\results\...`, which is right when `PHOENIX_NPU_LLM_HOME` is the repository folder, its default). Data lives in
`PHOENIX_NPU_LLM_HOME`: models in `models\<name>`, result JSON files in `results\`.

## Models

```bat
scripts\run.cmd model_download.py llama-3.2-1b-instruct qwen3-1.7b
```

downloads the named models into `models\` (no name = all of the list) and checks every LFS file against its SHA256.
The list is `REPOS` in `src\model_download.py`:

| Name | Hugging Face repository |
|---|---|
| `llama-3.2-1b-instruct` | `unsloth/Llama-3.2-1B-Instruct` (an ungated copy; the Llama 3.2 Community License applies) |
| `qwen3-1.7b` | `Qwen/Qwen3-1.7B` |
| `lfm3-1.7b` | `LiquidAI/LFM3-1.7B` |
| `lfm2.5-1.2b` | `LiquidAI/LFM2.5-1.2B-Instruct` |
| `tinyllama-1.1b` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |
| `hyperclovax-seed-0.5b` | `naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B` |
| `hyperclovax-seed-1.5b` | `naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-1.5B` (gated) |
| `minicpm5-1b`, `minicpm5-2b` | `openbmb/MiniCPM5-1B`, `openbmb/MiniCPM5-2B` |
| `kanana-2-1.3b`, `kanana-2-3b` | `kakaocorp/kanana-2-1.3b-instruct`, `kakaocorp/kanana-2-3b-instruct` |
| `qwen2.5-0.5b`, `qwen2.5-1.5b` | `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct` |

A gated repository needs a Hugging Face access token of an account that accepted the model's terms: set `HF_TOKEN`
in the environment for that run. The token is sent to huggingface.co only and is not written anywhere. A
repository's own Python files are not downloaded; nothing here runs them.

Any Hugging Face folder with safetensors and a `config.json` the engine accepts works: put it under
`models\<name>` and pass `--model <name>` (or an absolute path).

### What is accepted

`gen_spec.Spec` and `gen_spec.Plan` check a model before anything is compiled and say what does not fit.

- Model type in the family table (`src\gen_family.py`): `llama`, `mistral`, `qwen2`, `qwen3`, `lfm3`, `lfm2`,
  `smollm3`, `granite`, `kanana2_tiny`, `phi3`, `ministral3`. Models of `llama`, `qwen2`, `qwen3`, `lfm3`, `lfm2`
  and `kanana2_tiny` have run; the `smollm3`, `granite`, `phi3` and `ministral3` entries have run only as small
  random-weight models (`fam_synth.py`), and `mistral` has not run at all.
- Decoder-only, RMSNorm, SiLU-gated MLP, RoPE.
- Linear-layer biases on q, k, v, the attention output and the MLP matrices: `qwen2` always has them on q, k and
  v; `llama`, `granite` and `smollm3` configs may set `attention_bias` and `mlp_bias`, `qwen3` configs
  `attention_bias`. `phi3`, `ministral3` and `kanana2_tiny` configs that set them are refused, as is any bias in a
  model with short-conv layers. Of these, only `qwen2` has run with real weights (Qwen2.5); `llama` and `granite`
  with every bias have run as random-weight models, `smollm3` and `qwen3` with biases have not run.
- Head size 64 or 128; 1, 2, 4 or 8 KV heads; hidden size and MLP width multiples of 128, MLP width at least
  1,024; hidden size at most 4,096 (2,048 for models with norms on both sides of a block); attention width at most
  4,096. A hidden size below 1,024 is run at 1,024 with zero-filled channels (not for models with short-conv
  layers).
- The plan adds up what a core must hold (64 KB of data memory) and refuses a shape that does not fit. Two
  sequences per run (`batch=2`) have tighter limits; when they are not met the plan says that the model runs one
  sequence per run.
- Weight formats: bf16 for every accepted model; int8 (`--w8`) for every model except those with short-conv layers
  and an attention output gate (LFM3). For those the plan refuses int8 and int4 (the core program with the integer
  matrix path does not fit the 16 KB of program memory); run them in bf16. int4 (`--w4`) has been verified on the
  pure-attention models (Llama, Qwen2.5, Qwen3, Kanana-2, MiniCPM5, TinyLlama); hybrid short-conv models without the
  gate (LFM2.5) run int8, and their `--w4` builds compile and fit, but they have not been verified on the NPU with
  `--w4`.

`scripts\run.cmd gen_fit.py --models <name> --plan-only` prints the verdict and the predicted data memory without
compiling; without `--plan-only` it compiles the build from the `config.json` alone (no weights are loaded) and
prints what the link used of the 16 KB of program memory and the 64 KB of data memory. `--formats` picks the weight
formats to check, comma-separated from `bf16`, `w8` and `w4` (default `bf16,w8`).

## gen_run.py: tests and benchmarks

```bat
scripts\run.cmd gen_run.py --model llama-3.2-1b-instruct --w8 --gen
```

| Option | What |
|---|---|
| `--w8` | int8 weights (default bf16) |
| `--w4` | int4 weights, W4A16 g128 (below); the matrices that cannot be int4 stay int8 |
| `--tmax N` | KV cache positions per attention layer (default 4096, 2048 with `--single-user`; compiled size, each value its own build) |
| `--single-user` | lean preset for one user: `--tmax 2048` unless `--tmax` is given (the KV cache per sequence halves: Llama-3.2-1B −67 MB, Qwen3-1.7B −235 MB, Kanana-2 1.3B −268 MB) |
| `--no-pack-cache` | pack the weights from the checkpoint, neither reading nor writing the packed-weight cache (below) |
| `--tune k=v` | tuning knob, repeatable; `--knobs` lists them (lane splits, FIFO depths, prefill rows, `batch`, `res32`, `sexp`, ...) |
| `--gen [--new-tokens N]` | chat-template prompts in Korean and English, decode speed and text |
| `--speed N` | decode tokens/s over N steps |
| `--ref X.npz [--ref-prefill P]` | logits against a CPU reference, teacher-forced; `P` (or `-1` = the reference's prompt) goes through the prefill first |
| `--ref-split K [--split-steps J]` | with `--ref-prefill`: first K tokens, then the rest continued from K (conversation continuation); J tokens before K through decode steps |
| `--refgen a.npz,b.npz` | free generation from the references' prompts: tokens identical to the CPU's |
| `--long X.npz [--long-split K]` | long prompt (from `long_ref.py`) through the prefill, then 64 steps against the CPU |
| `--tune batch=2 --ref2 a.npz,b.npz` | both sequences at once against their references, and each alone for comparison (`file.npz:P` gives the prompt length) |
| `--tune batch=2 --speed2 N` | decode speed of one sequence and of two together |
| `--tune batch=2 --tune shared_kv=1 --spec-test N` | the two-token verify step of speculative decoding (below) against single-sequence steps at positions 0..N, then greedy generation with drafts against plain decoding on repeat / edit / RAG / chat prompts; `--spec-new` tokens per prompt (default 128), `--spec-tol` minimum logits cosine (default 0.999), `--spec-ngram MIN:MAX` (default 2:4) |
| `--qual [--qual-win A:B] [--qual-name X]` | accuracy harness: every window of the precise reference through decode steps (below) |
| `--pack-hash` | SHA-256 of the packed weight buffers: equal before and after a change to the packing code means the same bytes go to the NPU |
| `--energy-decode N --energy-prefill P:S` | timed windows for `gen_energy.py` |
| `--omp-blocktime ms` | PyTorch OpenMP spin time (default 0) |

Results land in `results\gen_results.json` under `<model>|<bf16|w8|w4>|<tag>` (`--tag`).

Compiled designs are cached and keyed by a build fingerprint (16 hex digits of a SHA-256): `build_fp` for the decode
program over the core program source, the mlir-aie kernel headers it includes, the compile-time macros, the plan's
buffer layout and the mlir-aie / llvm-aie versions; `prefill_fp` for the prompt GEMM over its kernel sources and
headers and the same versions. A change to any of them compiles anew instead of reusing a stale xclbin or core object.
Both are logged when the engine loads (`decode xclbin (fp ...)`, `prefill GEMM xclbin (fp ...)`) and written into
the result entry (`build_fp`, with `batch=2` also `build_fp_b1` for the single-sequence program, and `prefill_fp`).

`--gen`, `--speed`, `--speed2` and the energy windows stop with an error at the first logits that are not finite
(NaN or infinity) instead of taking the largest of them; `--refgen` compares whatever the NPU gives. An NPU run that
does not complete ends the process with exit code 4 without touching the device again (free physical memory below 2.5 GB: exit code 3; other errors: exit code 1).

Two knobs change the arithmetic, the others only the layout:

- `res32` (default auto): the residual stream stays f32 in the cores and in the prompt path. Auto turns it on when
  the core data memory takes it; `res32=0` gives the bf16 residual stream, `res32=1` refuses a model that does not
  fit.
- `sexp=1` (default 0): a shorter exp for the attention weights. A few percent faster at thousands of cached
  positions for models with head size 64 and two query heads per core; the logits move two to three times as much
  as a reordering of the sums alone moves them.

### int4 weights (`--w4`)

`--w4` stores the layer matrices and the LM head as signed int4 with one bf16 scale per row per 128 inputs (W4A16
g128). As with int8, activations cross layers as bf16; the decode cores quantize each matrix input in place to int16
with a power-of-two scale per 64-value group and run the native int16 × int8 MAC (int4 weights are unpacked to int8
on the core), so the sums are int32 and then f32; the prompt GEMMs dequantize int8 and int4 weights to bf16 instead.
Without an offline recipe (below), each group's scale is chosen while the weights are packed (`rtn_v1`): of eight
candidates between 0.72 and 1.00 times the group's largest magnitude / 7.5, the one with the least squared rounding
error over the group's 128 values is kept.

- **The LM head** is int4 too when the hidden size is a multiple of 256 (`w4_lm=1`, the default). The cores keep the
  final normed hidden state before they quantize it and send it back after the logits; the host then recomputes the
  64 highest logits of every step exactly, as f32 dot products with the checkpoint's bf16 rows of those tokens
  (`w4_lm_topk=64`; the rows are read through a memory map of the checkpoint). Greedy decoding and sampling from the
  top of the distribution therefore see exact logits for the candidates that matter. `--tune w4_lm=0` keeps the LM
  head in int8; `--tune w4_lm_topk=0` keeps it int4 without the rescoring.
- **The down projection** is int4 too (`w4_w2=1`, the default). An MLP width 128 short of a multiple of 256
  (Kanana-2 1.3B: 5,760) is zero-padded to the next one (5,888) in the down projection's input: zero weight columns
  and zero activations, so the padding adds exactly 0. `--tune w4_w2=0` keeps the down projections in int8 while the
  other matrices are int4; it is the quality option of the table below.
- Every other layer matrix whose input width is not a multiple of 256 stays int8 (an int4 weight object holds two
  128-input groups), as do short-conv projections. The plan line in the log (and `plan` in the result entry) lists
  the int4 matrices as `w4_mats`. When every matrix of the decode program is int4 (no conv layers, nothing left in
  int8), the core program is compiled without its int8 branch (`w4_all`).
- int4 and int8 matrices share one decode xclbin and one prefill xclbin; the format is chosen per matrix.
- Verified on the pure-attention models (Llama, Qwen2.5, Qwen3, Kanana-2, MiniCPM5, TinyLlama). Models with
  short-conv layers and an attention output gate (LFM3) are refused, as with int8: run them in bf16. Hybrid
  short-conv models without the gate (LFM2.5): the `--w4` builds compile and fit program memory, but have not been
  verified on the NPU; use `--w8`.

Speed and weight memory, Llama-3.2-1B-Instruct, one sequence, `--tmax 2048`, measured on the current engine in early
December 2026 (with its own int8 run; that int8 speed is below the 2026-11-27 table of [results.md](results.md),
which was measured with an earlier int8 path, so compare these rows with each other):

| Weights | Decode, ms per token (tokens/s) | Packed weight buffers |
|---|---|---|
| int8 (`--w8`) | 67.4 (14.8) | 1,217 MiB (layers 957 + LM head 260) |
| int4, LM head int8 (`--w4 --tune w4_lm=0`) | 33.8–34.1 (29.3–29.6) | 738.8 MiB |
| int4, LM head int4 with top-64 rescoring (`--w4`) | 30.2 (33.1) in the best run | 608.8 MiB |

The rescoring costs 1.5–2.2 ms per token and is included. Kanana-2 1.3B with `--w4`: 35.8 ms per token (27.9
tokens/s), against 69.7 ms with the down projections in int8 (`w4_w2=0`) and 46.3 ms with the LM head in int8
(`w4_lm=0`).

### int4 quality and the offline packer (`pack_w4.py`)

Rounding every group to the nearest int4 step (`rtn_v1`, what `--w4` packs by itself) costs accuracy that int8 does
not, more for Korean than for English. `pack_w4.py` packs calibrated int4 weights offline and writes them into the
packed-weight cache (below), where the engine finds them on its next start; nothing else changes.

```bat
scripts\run.cmd pack_w4.py --model llama-3.2-1b-instruct
scripts\run.cmd pack_w4.py --model llama-3.2-1b-instruct --recipe gptq
scripts\run.cmd pack_w4.py --model llama-3.2-1b-instruct --recipe gptq --tune w4_w2=0
scripts\run.cmd gen_run.py --model llama-3.2-1b-instruct --w4 --tune w4_w2=0 --qual
```

- `--recipe awq` (default, recipe `awq_v1`): the scale search above, but every candidate is scored by the
  activation-weighted squared error (activation statistics from the calibration text).
- `--recipe gptq` (`gptq_v1`): GPTQ, columns quantized in order with the error fed forward through the inverse
  Hessian, group scales chosen by the same activation-weighted search. A matrix with too few calibration tokens for
  its input width (`--gptq-min-ratio`, default 2 per column: Llama-3.2-1B's down projection with 8,192 inputs) keeps
  the `awq_v1` result.
- Guards: each matrix keeps the candidate (RTN, AWQ, GPTQ) with the least output error on held-out calibration text,
  so per matrix `gptq_v1` ≤ `awq_v1` ≤ `rtn_v1` on that text (`--no-eval` turns the held-out split off).
- Calibration text: `--cal` (default `src\cal_bilingual.txt`, English and Korean prose kept apart from the accuracy
  harness's `qual_text.txt`), `--cal-tokens` (default 16,384, half per language), `--seq-len` (default 512).
- `--tune` takes the knobs the engine will run with: the cache key follows the plan's weight layout, so a run with
  `--tune w4_w2=0` needs its own pack. `--dry-eval` reports the errors without writing a file, `--force` packs again
  over an existing entry, `--pack-cache DIR` names the cache folder, `--selftest` runs CPU checks without a model.
- Memory: the layers are processed one at a time from the memory-mapped checkpoint; peak resident memory was
  1.4–1.6 GB. It runs on the CPU and does not touch the NPU.

Accuracy on the NPU, Llama-3.2-1B-Instruct, the first two windows of the harness (1,024 positions of alternating
English and Korean passages), against the precise reference:

| Weights | Pack time | Top token = reference | KL | English: top, KL | Korean: top, KL |
|---|---|---|---|---|---|
| int8 (`--w8`) | – | 97.56 % | 0.00152 | | |
| int4 `rtn_v1`, LM head int8 | – | 62.40 % | 0.4100 | 0.340 (KL) | 0.516 (KL) |
| int4 `awq_v1` | ~68 s | 64.84 % | 0.3098 | 75.27 %, 0.203 | 56.31 %, 0.397 |
| int4 `gptq_v1` (`--w4`) | 4–5 min | 71.58 % | 0.2126 | 80.04 %, 0.1457 | 64.65 %, 0.2673 |
| int4 `gptq_v1`, down projections int8 (`--w4 --tune w4_w2=0`) | ~3.3 min | 84.57 % | 0.0673 | 87.42 %, 0.0570 | 82.24 %, 0.0758 |

- The `gptq_v1` rows ran with the default int4 LM head and top-64 rescoring, the `rtn_v1` row with the LM head in
  int8. The LM head's format alone moved KL by +0.001 to +0.004 in our runs, small next to the differences between
  recipes.
- `gptq_v1` with every matrix int4 halves the KL of `rtn_v1` at full int4 speed. Keeping the down projections in
  int8 brings it to 0.067 and the Korean KL from 0.516 to 0.076, but those matrices (about a quarter of Llama-3.2-1B's
  layer weights) are then read at int8 width; that variant's decode speed was not measured in this series.
- int4 stays well behind int8 on this measure (KL 0.07–0.21 against 0.0015). Use int4 where its speed and memory
  matter more than that distance, and pick the recipe accordingly.
- Kanana-2 1.3B, `awq_v1` against `rtn_v1` (pack ~93 s, 1.39 GB peak memory): English KL 1.084 → 0.691, Korean KL
  0.596 → 0.317.

### Packed-weight cache

Packing the weights (re-tiling, scales, int4 search) takes most of a start. The engine keeps the packed buffers on
disk and reads them straight into the NPU buffers on the next start: a warm server start took 4–9 s instead of
24–40 s, of which 0.3–0.4 s was reading the cache, with the same bytes going to the NPU (`--pack-hash`).

- Folder: `NPU_PACK_CACHE` if set, else `<NPU_CACHE_HOME or %USERPROFILE%\.npu\cache>\packed`. `NPU_PACK_CACHE=0`
  turns the cache off; `gen_run.py --no-pack-cache` does the same for one run.
- Key: a SHA-256 over the checkpoint's headers, the plan's weight layout, the packing code and the int4 recipe. A
  change to any of them packs anew instead of reading a stale file.
- int4 recipes are looked up in the order `gptq_v1`, `awq_v1`, `rtn_v1`: whatever `pack_w4.py` has written is used,
  else the engine packs `rtn_v1` itself. `NPU_W4_RECIPE=awq_v1` (or a comma-separated list) sets the order and the
  set; when none of the listed recipes is in the cache and `rtn_v1` is not listed, the engine stops with an error
  instead of packing something else.
- Other start-up work: the NPU programs are compiled before the weight buffers are allocated (the compiler's memory
  peak does not sit on top of the pinned weights), and the KV cache, which comes zeroed from its allocation, is not
  cleared and synced a second time.

### CPU references

```bat
scripts\run.cmd gen_ref.py llama-3.2-1b-instruct ..\results\ref_llama_en.npz 48 en "date=26 Jul 2024"
scripts\run.cmd gen_ref.py llama-3.2-1b-instruct ..\results\ref_llama_ko.npz 48 ko "date=26 Jul 2024"
scripts\run.cmd long_ref.py 6000 64 ..\results\long_llama_6000.npz llama-3.2-1b-instruct
```

`gen_ref.py <model> <out.npz> [new tokens] [en|ko|your text] [stream] ["date=..."]` runs the model in PyTorch bf16
on the CPU: the chat-template prompt, a greedy continuation with repetition penalty 1.1, then the logits of every
position. `date=` pins the date that Llama 3.x chat templates put into the prompt (otherwise a reference made
today does not match the server's prompt tomorrow). `stream` as the fifth argument runs the model layer by layer
over the memory-mapped checkpoint (`ref_stream.py`), for models whose bf16 weights do not fit the RAM.
`long_ref.py` makes a reference for a long English text (mlir-aie's programming guide, from `MLIR_AIE_DIR`) fed in
1,024-token chunks.

A reference in bf16 has exact ties between logits at a few percent of positions; the engine's logits are f32. See
[results.md](results.md) for what that means for "identical tokens" counts.

### Accuracy harness

A larger comparison than the references above: 512-token windows of `src\qual_text.txt` (original English and
Korean prose, 10 windows = 5,120 positions for most tokenizers), every position teacher-forced, against a precise
reference of the same model.

```bat
scripts\run.cmd qual_ref.py --model llama-3.2-1b-instruct --variant ref32
scripts\run.cmd qual_ref.py --model llama-3.2-1b-instruct --variant bf16
scripts\run.cmd gen_run.py --model llama-3.2-1b-instruct --qual
scripts\run.cmd gen_run.py --model llama-3.2-1b-instruct --w8 --qual
scripts\run.cmd qual_report.py --model llama-3.2-1b-instruct
```

- `qual_ref.py --variant ref32` makes the reference: the released bf16 weights with fp32 activations
  (`results\qual_ref_<model>.npz`). The weights stay bf16 in memory and are widened one matrix at a time, so a
  1.7B model fits. `--variant bf16` scores plain PyTorch bf16; `res32`, `resbf` and `--head32` are CPU emulations
  of an f32 residual stream, a bf16 residual stream alone, and f32 logits.
- `gen_run.py --qual` runs the NPU engine over the same windows through decode steps and writes a per-position
  file (`--qual-win A:B` splits a long run into parts; `--qual-name` names the variant, default `npu-bf16` /
  `npu-w8` / `npu-w4`).
- `qual_report.py` prints, per variant: positions, top-token agreement (strict, and counting ties), KL(reference ‖
  variant), and paired differences between variants with standard errors from blocks of 64 positions.
- `qual_kld.py --model M --file F --name V` scores a logits file written by llama.cpp's
  `llama-perplexity -f qual_text.txt -c 512 --kl-divergence-base F` against the same reference (llama.cpp scores
  the second half of each window: 2,550 positions).

The harness measures the decode path at up to 512 positions of context. It does not cover the prompt path, two
sequences per run or long contexts; those are covered by the reference tests above.

### Family entries without a download

`scripts\run.cmd fam_synth.py` builds small random-weight models with Transformers' own class of a family (odd
query heads per KV head, Granite's scalars, layers without RoPE, fused matrices with partial RoPE, a YaRN table,
linear-layer biases, a hidden size below 1,024), writes a CPU reference for each into `src\synth\<name>`, and
checks the family table on the CPU first. Then

```bat
scripts\run.cmd gen_run.py --model %CD%\src\synth\syn-granite --ref synth\syn-granite\ref.npz --ref-prefill -1
```

(from the repository folder; `--model` takes a name under `models\` or an absolute path) compares the engine with
it. These models test a table entry, not a real model's quality.

## gen_server.py: OpenAI-style server

```bat
scripts\gen-server.cmd --model llama-3.2-1b-instruct --w8
```

| Option | Default | |
|---|---|---|
| `--model`, `--w8`, `--w4`, `--tmax`, `--tune` | | as in `gen_run.py` |
| `--batch 1|2` | 2 | two sequence slots: a second request joins the running one and both decode in the same NPU runs. Use `--batch 1` for models whose two-sequence build the plan refuses |
| `--host`, `--port` | 127.0.0.1, 8095 | other machines need `--host 0.0.0.0` and a Windows firewall rule |
| `--think` | off | `enable_thinking` default for chat templates that have it |
| `--max-tokens` | 1024 | default `max_tokens` |
| `--name` | model folder | model name in replies |
| `--min-free-gb` | 2.5 | exit (code 3) when free physical memory drops below this |
| `--api-key KEY` | env `PHOENIX_NPU_LLM_API_KEY`, else none | bearer token required on every request except `GET /health` |
| `--allow-origin ORIGIN` | none | browser origin (e.g. `http://localhost:3000`) allowed to call the server, repeatable |
| `--max-body-mb N` | 8 | largest accepted request body |
| `--prefill-chunk N` | 512 | prompt tokens fed per scheduler turn while another request runs or waits, so a long prompt does not stall the other slot (0 = the whole prompt at once) |
| `--prefill-chunk-solo N` | 0 | the same for a request alone (0 = the whole prompt at once: chunks then only cost time) |
| `--spec` | off | speculative decoding for greedy requests (below); builds the engine with `--tune batch=2 --tune shared_kv=1` instead of `--batch`: one sequence slot, other requests wait in the queue. Attention-only models |
| `--spec-ngram MIN:MAX` | 2:4 | with `--spec`: the suffix lengths the drafter looks up, longest first |
| `--omp-blocktime ms` | 0 | PyTorch OpenMP spin time (`default` = PyTorch's own) |

For one user on one PC, `--tmax 2048` halves the KV cache, and `--spec` speeds up greedy replies that repeat text
from the prompt (below). The packed-weight cache ([above](#packed-weight-cache); `NPU_PACK_CACHE=0` turns it off for
the server) makes a restart take seconds.

Endpoints:

| | |
|---|---|
| `POST /v1/chat/completions` | `messages` (string or text-part contents), the model's chat template; `stream` (server-sent events), `stream_options.include_usage` |
| `POST /v1/completions` | `prompt` as text or token ids |
| `GET /v1/models`, `GET /health` | model, slots, cached positions, free memory; `/health` also gives the weight format as `int8` and `int4` (`--w8`: `int8` true; `--w4`: both true, since int4 runs on the int8 engine; read from the options after `--tune`, so `--tune w4=1` reports int4 and `--w4 --tune w4=0` int8). It answers 503 with `status: "loading"` while the model loads and 503 once the server is shutting down after a fatal error (below) |
| `POST /tokenize` | `{"content": text}` → `{"tokens": [...]}` |
| `POST /admin/shutdown` | from 127.0.0.1 only |

Access: every request first passes one check. A request with an `Origin` header (sent by browsers) that is not
listed with `--allow-origin` gets 403, so a web page open on the same PC cannot drive the server even on 127.0.0.1;
preflight `OPTIONS` requests from a listed origin get the CORS headers. With a key, everything except `GET /health`
needs `Authorization: Bearer <key>` (401 otherwise; the OpenAI client sends its `api_key` this way). POST bodies
must be `Content-Type: application/json` (415) with a `Content-Length` (400) of at most `--max-body-mb` (413).
Starting with a non-loopback `--host` and no key logs a warning. There is no TLS: put a reverse proxy in front if
the server must be reachable from an untrusted network.

Request fields: `max_tokens` / `max_completion_tokens`, `temperature` (0 = greedy), `top_p`, `top_k`, `min_p`,
`repetition_penalty` (over prompt + output, as in Transformers), `presence_penalty`, `frequency_penalty`, `seed`,
`stop`, `chat_template_kwargs`. Unset sampling values come from the model's `generation_config.json`
(`do_sample` false or absent → greedy). Extras: `cache_prompt` (default true), `ignore_eos`, `return_tokens`
(token ids in the reply). Replies carry llama.cpp-style `timings` (`prompt_n`, `cache_n`, `prompt_ms`,
`predicted_n`, `predicted_per_second`, `queued_ms`, `slot`; with `--spec` also `spec_verifies` and `spec_accepted`)
and the OpenAI `usage`, with `usage.prompt_tokens_details.cached_tokens` (= `cache_n`). With
`stream_options.include_usage` a stream ends with a usage chunk (empty `choices`). A prompt longer than the cache
gets error code `context_length_exceeded`.

Sampling values are checked before a request is queued; one that does not fit gets 400 (`bad sampling parameters:
...`). Numbers must be JSON numbers (not strings or `true` / `false`) and finite; `max_tokens`, `top_k` and `seed`
must be integers. `max_tokens` at least 1, `temperature` and `top_k` at least 0, `top_p` and `min_p` between 0 and 1,
`repetition_penalty` above 0, `seed` at least 0; `stop` is a string or a list of strings. `top_p` 0 keeps only the
most likely token (greedy at any temperature). With several `stop` strings the reply ends at the one that appears
first in the text, not the first one listed.

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8095/v1", api_key="none")
r = c.chat.completions.create(model="llama-3.2-1b-instruct",
                              messages=[{"role": "user", "content": "Why is the sky blue?"}], max_tokens=64)
print(r.choices[0].message.content)
```

Behaviour:

- **Conversation continuation.** Each slot remembers the tokens its state holds (the last prompt + reply). A new
  prompt that starts with them keeps those positions and only the rest is processed: in the server test the
  prompt of a follow-up question in a 1,824-token conversation took 0.62 s instead of 4.84 s. Models with short-conv layers
  (LFM3, LFM2.5) continue only when the new prompt starts with *all* of the held tokens. The kept positions were
  computed along a different path (decode steps or a prompt of another length), so free-running text can differ
  from a from-scratch run where two candidates are nearly tied.
- **Two requests together.** With `--batch 2`, a request that arrives while another is generating is prefilled
  (in `--prefill-chunk` pieces between the other request's decode steps), then every NPU run decodes both. One
  request alone runs the single-sequence program. A new request goes to the slot that keeps the most of its
  conversation; when none does, to the slot whose eviction loses the fewest cached positions, so a short unrelated
  request does not evict a long conversation.
- Requests beyond the slots wait in a queue. A client that disconnects is noticed between prompt chunks and between
  decode steps, also when not streaming, and its request is cancelled; the prompt positions already processed stay
  in the slot for a continuation.
- **Speculative decoding** (`--spec`). For a greedy request (temperature 0; penalties allowed) a prompt-lookup
  drafter (`src\spec_draft.py`) finds the longest recent suffix of prompt + output (`--spec-ngram`, 2 to 4 tokens)
  that occurred earlier and proposes the token that followed it. One NPU run then decodes the current token and
  checks the draft at the next position on the same KV cache; the draft is kept only when it is the token decoding
  would pick anyway, so the reply is the one plain decoding gives, up to the rounding difference between the one- and
  two-sequence programs. No draft, a sampled request (temperature above 0) or a token budget about to end runs the
  plain single-sequence step. The drafter needs no model and a few dictionaries of token ids; the engine's second program and its buffers add about 30 MB to a one-sequence server.
  Results: [results.md](results.md#speculative-decoding).
- **Start-up.** The port is bound exclusively before the model loads (a port in use fails at once); until the model
  is ready every request gets 503.
- **Memory guard.** Free physical memory below `--min-free-gb` for 2 s (at once when 1 GB below) is fatal (below);
  while it is less than 0.5 GB above the limit, new completions get 503 with `Retry-After`.
- **Windows console.** Log lines go through one thread and QuickEdit is turned off, so a mouse selection in the
  console window cannot freeze the server; output that is not valid in the console's code page (Korean Windows:
  cp949) is escaped instead of raising an error.
- **Logits that are not finite.** When a step gives NaN or infinite logits, that request ends with an error (500,
  or an `error` event when streaming), its slot's state is dropped so nothing of it is reused, and the server keeps
  serving the other slot and the queue.
- **Fatal errors.** An NPU run that does not complete (exit code 4) or free memory below `--min-free-gb` (exit code
  3) makes the server stop serving: every running and queued request gets an error (503, or an `error` event when
  streaming), new requests get 503, and `GET /health` answers 503 with `status: "unhealthy"`, `reason` and
  `exit_code`. The process then exits with that code after the replies are written, at the latest 2 s later even if
  the shutdown hangs; the NPU is not called again. A fault while the model loads exits with code 4 at once.

```bat
scripts\run.cmd gen_server_test.py --spawn "--model llama-3.2-1b-instruct --w8" --refs ..\results\ref_llama_en.npz,..\results\ref_llama_ko.npz
```

starts a server, runs the checks (CPU reference tokens, chat template ids, streaming, stop, seed, two requests
together, disconnect, continuation, long prompt, speed, errors, access rules) and shuts it down; results in
`results\gen_server_results.json`. The chat check sends the date given with `--date-string` (default
`26 Jul 2024`): make the references with the same `date=`. With `--api-key K` (and `--api-key K` inside `--spawn`)
it sends the key and also checks that requests without it fail.

```bat
scripts\run.cmd gen_server_unit.py
```

runs the server's own logic without the NPU (Python and numpy only; `python src\gen_server_unit.py` works without
the NPU toolchain too): a fake engine stands in for the model, and the real request loop and HTTP server are driven
with real requests. It checks parameter validation, `top_p` 0, stop strings, slot choice, non-finite logits, NPU
faults during the prompt and during decoding, the memory guard and the access rules; it prints PASS / FAIL per check
and exits 1 if one fails.

## Tuning

`gen_tune.py --model lfm3-1.7b --w8 --variants "base;in_depth=2;in_depth=6;core_depth=3"` compiles and measures
each variant in its own process. On the machine here the layout defaults were within ±1 % of the best (decode is
bound by the DDR reads).

## Energy

```bat
scripts\run.cmd gguf_download.py gen
scripts\run.cmd gen_energy.py --llama-dir C:\llama.cpp --label mine
```

`gen_energy.py` runs, per model, the NPU engine (bf16, int8) and llama.cpp's `llama-server` on the GPU (Vulkan)
and the CPU (`<llama-dir>\vulkan\` and `<llama-dir>\cpu\`, e.g. the b12626 release builds) on the same token ids: a
768-token greedy decode window and 512-token prompts for 40 s, with rest phases in between, while `hw_sampler.py`
logs the APU power (AMD ADL, from the Radeon driver) and the RAPL package power (Windows "Energy Meter" counters)
once per second. Nothing is installed. It reports J/token in total and above the neighbouring rest phases. The
numbers mean something only when the machine is otherwise idle: check the rest power the tool prints. DRAM power
is not measured.

## NPU power mode

`C:\Windows\System32\AMD\xrt-smi.exe configure --pmode turbo` (or `default`) changes the NPU's power mode (only
while no program uses the NPU; `xrt-smi examine -d -r platform` shows the current one). All published numbers are
in Default. Turbo was measured once: [results.md](results.md).
