# phoenix-npu-llm

> **Unfinished and experimental.** This engine is a work in progress. It has been tested on one machine only, it
> runs a limited set of model architectures, and features are added when they are needed. Read [Limits](#limits)
> before you rely on it.

LLM text generation on the **AMD Ryzen AI "Phoenix" NPU (XDNA, first generation)** under **Windows**. Every layer of
a decode step runs on the NPU's 16 AI Engine cores, programmed directly with AMD's open-source
[IRON / mlir-aie](https://github.com/Xilinx/mlir-aie) toolchain: no ONNX, no vendor runtime, weights in bf16, int8 or int4.

It was written for and measured on one machine, a Ryzen 5 PRO 7640HS mini PC, and is not affiliated with AMD. In
our own test on this machine (one embedding model), AMD's Ryzen AI Software 1.9 placed no operator on the Phoenix
NPU, which is why the engine is written at this level.

[한국어 README](README.ko.md)

## What it does

- **The whole decode step on the NPU, one NPU run per token.** Norms, RoPE, attention over the KV cache, the gated
  MLP, short-conv mixers and the LM head all run on the cores; the host writes the token's embedding row and reads
  the logits.
- **One core program for many models.** The model's `config.json` and checkpoint are read through a table of
  eleven model families (`src/gen_family.py`); each model gets its own compiled core program. Fourteen models have
  run (table below).
- **bf16, int8 or int4 weights.** int8 carries a bf16 scale per row per 64 inputs. Decoding is bound by how fast the
  NPU reads system memory, so int8 is 1.7–1.9 times as fast as bf16. `--w4` stores the layer matrices and the LM
  head as int4 (W4A16 g128: a bf16 scale per row per 128 inputs); the 64 highest logits of every step are then
  recomputed exactly on the host from the checkpoint's bf16 rows. Against int8 this halves the weight memory and
  roughly halves the time per token (Llama-3.2-1B: 30.2 instead of 67.4 ms in the same series of runs). int4 costs
  accuracy, more for Korean than for English; an offline packer (`src/pack_w4.py`) calibrates the int4 weights on
  English and Korean text and recovers much of it ([below](#int4-weights)). int4 has been verified on the
  pure-attention models (Llama, Qwen2.5, Qwen3, Kanana-2, MiniCPM5, TinyLlama); the hybrid short-conv model LFM2.5
  compiles with it but has not been verified. Models with short-conv layers and an attention output gate (LFM3) now
  run in bf16 only: the plan refuses int8 and int4 for them, and the LFM3 int8 numbers below were measured with the
  earlier int8 path.
- **f32 where it counts.** The logits leave the cores as f32, and the residual stream stays f32 inside the cores
  whenever a core's 64 KB of data memory take it (all models below).
- **Long prompts** go through NPU matrix multiplies that read the decode engine's own weight buffers (no second
  copy of the weights); attention over the cache is computed 16 positions at a time.
- **OpenAI-compatible server** (`/v1/chat/completions`, `/v1/completions`, streaming) with conversation
  continuation, two requests decoded together in one NPU run, and access control (bearer key, browser-origin
  allow-list, request size limit). Packed weights are cached on disk, so a restart takes seconds (4–9 s instead of
  24–40 s).
- **Speculative decoding for one user** (`--spec`): a token guessed from earlier text (prompt lookup, no draft
  model) is checked in the same NPU run as the current token, on the same KV cache. Greedy replies are those of
  plain decoding (up to the rounding difference between the one- and two-sequence programs); replies that repeat or
  edit text from the prompt come up to 1.8 times faster, chat at the same speed.

## Results

Ryzen 5 PRO 7640HS, Windows 11, NPU power mode Default. Speeds are from the morning of 2026-11-27 with nothing else
running on the machine. Conditions, more numbers and where each one comes from: [docs/results.md](docs/results.md).

### Models that ran, and decode speed

Tokens per second after a short prompt (64–96 decode steps).

| Model | int8 | bf16 | Two requests together, int8 (total) |
|---|---|---|---|
| HyperCLOVAX-SEED-Text-Instruct-0.5B | 34.3 | 19.9 | 44.0 |
| Qwen2.5-0.5B-Instruct | 31.9 | 18.1 | 40.2 |
| MiniCPM5-1B | 21.5 | 12.1 | one request per run only |
| TinyLlama-1.1B-Chat | 20.3 | 11.2 | 27.0 |
| LFM2.5-1.2B-Instruct | 19.3 | 10.4 | 27.2 |
| Llama-3.2-1B-Instruct | 18.6 | 10.1 | 25.7 |
| Kanana-2 1.3B | 14.9 | 7.9 | one request per run only |
| HyperCLOVAX-SEED-Text-Instruct-1.5B | 14.4 | 7.7 | 20.0 |
| Qwen2.5-1.5B-Instruct | 13.6 | 7.3 | one request per run only |
| Qwen3-1.7B | 13.3 | 7.1 | 18.3 |
| LFM3-1.7B | 13.0 | 6.9 | 17.7 |
| MiniCPM5-2B | 9.5 | 5.2 | one request per run only |
| Kanana-2 3B | 7.1 | does not fit this PC's RAM | one request per run only |
| Qwen3-Embedding-0.6B (run as a decoder, to test the Qwen3-0.6B shape) | 31.8 | 18.7 | 41.1 |

With a 6,000-token prompt in the cache, Llama-3.2-1B decodes at 15.7 tokens/s (int8) and 9.2 (bf16), LFM3-1.7B at
12.6 (int8).

### int4 weights

Measured on the current engine in early December 2026, one request, `--tmax 2048`. The int8 row is that series' own
baseline: it is slower than the table above, which was measured with an earlier int8 path, so compare these rows
with each other.

| Llama-3.2-1B-Instruct | Decode, ms per token (tokens/s) | Weight buffers |
|---|---|---|
| int8 (`--w8`) | 67.4 (14.8) | 1,217 MiB |
| int4, LM head int8 (`--w4 --tune w4_lm=0`) | 33.8–34.1 (29.3–29.6) | 739 MiB |
| int4 with the LM head (`--w4`) | 30.2 (33.1), best run | 609 MiB |

Kanana-2 1.3B with `--w4`: 35.8 ms per token (27.9 tokens/s).

Accuracy against the precise reference, Llama-3.2-1B, 1,024 positions of English and Korean text:

| Weights | Top token = reference | KL | KL English / Korean |
|---|---|---|---|
| int8 | 97.56 % | 0.0015 | |
| int4, rounded by the engine | 62.40 % | 0.410 | 0.340 / 0.516 |
| int4, `pack_w4.py --recipe gptq` | 71.58 % | 0.213 | 0.146 / 0.267 |
| int4, `pack_w4.py --recipe gptq`, down projections int8 (`--tune w4_w2=0`) | 84.57 % | 0.067 | 0.057 / 0.076 |

int4 is well behind int8 on this measure even with the packer; use it where speed and memory matter more. More
rows (`awq_v1`, Kanana-2) and the conditions: [docs/results.md](docs/results.md#int4-weights---w4).

### Speculative decoding

Llama-3.2-1B with `--w4`, greedy, `--spec` against plain decoding: tokens identical in every case; 1.80x faster when
the reply repeats text from the prompt (up to 46 tokens/s), 1.26x when it answers from a given passage, 1.14x for a
code edit, 1.00–1.02x for chat.

### Accuracy

Measured over 5,120 positions of English and Korean text, teacher-forced, against a precise reference (the
released bf16 weights with fp32 activations), for Llama-3.2-1B, Qwen3-1.7B and LFM3-1.7B:

| | Top token = reference | KL(reference ‖ variant) |
|---|---|---|
| NPU, bf16 weights | 98.2–99.1 % | 0.0002–0.0009 |
| NPU, int8 weights | 96.8–97.9 % | 0.0011–0.0033 |
| PyTorch on the CPU, bf16 | 97.1–97.9 % (99.0–99.5 % if a tie with the reference's token counts) | 0.0005–0.0015 |

By KL the engine with bf16 weights is closer to the precise reference than a bf16 PyTorch run on the CPU, because
its logits and its residual stream are f32.

### Energy per generated token

Whole-APU energy / energy above rest, in joules, from the APU's own power telemetry (not a wall meter; DRAM is
outside it). The machine rested at 5–6 W during this run. llama.cpp b12626 with the same token ids.

| Model | NPU int8 | GPU, llama.cpp Vulkan Q8_0 | CPU, llama.cpp Q8_0 |
|---|---|---|---|
| Llama-3.2-1B | 0.49 / 0.21 (18.1 tokens/s) | 0.80 / 0.69 (47.0) | 1.32 / 1.13 (28.7) |
| Qwen3-1.7B | 0.69 / 0.29 (12.7) | 1.15 / 0.98 (32.9) | 1.91 / 1.64 (19.9) |
| LFM3-1.7B | 0.74 / 0.31 (12.8) | 1.17 / 1.00 (32.5) | 1.82 / 1.55 (21.0) |

- Counting everything the APU draws, the NPU's int8 path uses 37–40 % less energy per generated token than the
  integrated GPU with Q8_0; the GPU is 2.5–2.6 times faster.
- While generating, the APU draws 8.4–9.4 W with the NPU, 29–38 W with the GPU and 34–38 W with the CPU.
- Prompt processing costs about the same energy per token or a little less on the GPU (NPU 0.036–0.062 J, GPU
  0.033–0.050 J; pair by pair the GPU needs between 3 % more and 28 % less), and the GPU is 2–3.6 times faster at
  it.

## How it works (short)

- Eight lanes (one DDR read channel each) feed 64 × 64 weight tiles through the memory tiles to two cores per lane.
  Every lane computes its share of each matrix's rows; the 128-value outputs go back to DDR and become the next
  phase's input. One runtime sequence covers all layers; per token only the position and the KV-cache block ranges
  change, and the next token's instruction stream is built while the current token runs.
- What the cores lack is emulated: f32 multiply through bf16 "limbs", exp by range reduction and a polynomial,
  1/sqrt by the bit trick and Newton steps. int8 and int4 weights are not turned into bf16 for decoding: the cores
  quantize each matrix input in place to int16 per group (with a power-of-two scale) and multiply on the native
  int16 × int8 MAC (int4 unpacked to int8); only the prompt GEMMs dequantize the weights to bf16.
- A plan step checks every model against the cores' memories before anything is compiled, and says why when a model
  or a two-request build does not fit.
- Details: [docs/design.md](docs/design.md).

## Getting started

1. Set up mlir-aie (IRON) for Windows, the XRT SDK and the VS 2022 build tools: [docs/setup.md](docs/setup.md).
2. Copy `scripts\env.example.cmd` to `scripts\env.cmd` and set your paths.
3. Download a model and run the server:

```bat
scripts\run.cmd model_download.py llama-3.2-1b-instruct
scripts\gen-server.cmd --model llama-3.2-1b-instruct --w8
```

For int4, optionally pack calibrated weights first (a few minutes on the CPU, written into the packed-weight
cache), then start with `--w4`; `--spec` adds speculative decoding for a single user:

```bat
scripts\run.cmd pack_w4.py --model llama-3.2-1b-instruct --recipe gptq
scripts\gen-server.cmd --model llama-3.2-1b-instruct --w4 --tmax 2048 --spec
```

```bash
curl http://127.0.0.1:8095/v1/chat/completions -H "Content-Type: application/json" \
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Why is the sky blue?\"}],\"max_tokens\":64}"
```

Tests, CPU references, the accuracy harness, the server test and the energy benchmark:
[docs/usage.md](docs/usage.md).

## Limits

- **One NPU, one OS, one machine.** Phoenix (XDNA1, `xrt-smi` shows "NPU Phoenix") under Windows 11, NPU driver
  32.0.20101 or newer, tested only on a Ryzen 5 PRO 7640HS. Later NPUs (XDNA2) are a different device and are not
  supported.
- **Model shapes.** Decoder-only models with RMSNorm, a SiLU-gated MLP and RoPE; head size 64 or 128; 1, 2, 4 or 8
  KV heads; hidden size up to 4,096 in multiples of 128, as far as a core's data memory takes the shape (at most
  2,048 for models with norms on both sides of a block, such as LFM3). A hidden size below 1,024 is run at 1,024
  with zero-filled channels (Qwen2.5-0.5B: 896). Not supported: LayerNorm, GELU or ungated MLPs, encoder and
  encoder-decoder models, mixture-of-experts, other mixers. The widest model that has run has a hidden size of
  2,560.
- **Linear-layer biases** on the attention matrices (q, k, v, output) and the MLP matrices are computed on the
  cores. The family table takes them for `qwen2` (q / k / v, always) and for `llama`, `granite`, `smollm3` and
  `qwen3` configs that set them, and refuses them for `phi3`, `ministral3` and `kanana2_tiny`. Only Qwen2.5 has
  run with real weights; `llama` and `granite` with every bias have run as small random-weight models, `smollm3`
  and `qwen3` with biases have not run. Not supported: a bias on the LM head, and biases in a model with
  short-conv layers.
- **RAM.** The weights stay in system memory next to the NPU buffers. On this PC (about 9 GB free) that means int8
  models of up to about 3–4 B parameters and bf16 models of up to about 2 B. int4 halves the weight buffers of int8.
- **int4 accuracy.** int4 is clearly less accurate than int8 (KL to the precise reference 0.07–0.41 against 0.0015
  on Llama-3.2-1B, depending on the packing recipe), more so in Korean.
- **Two requests together** were refused by the plan for some shapes when the table above was measured (the
  current plan accepts them, but those runs have not been measured), and with int8 weights they gave 1.25–1.41
  times the throughput of one request, not twice.
- **Speculative decoding** serves one request at a time, helps greedy requests only (sampled ones decode plainly),
  and runs on attention-only models (not LFM2.5 or LFM3).
- **Speed.** The integrated GPU of the same chip decodes 2.5–2.6 times faster with llama.cpp. The NPU's "Turbo"
  power mode is not the default: it gave +11 % decode speed for +42 % energy per token.
- Research code: no stability promises, little error handling beyond what the tests needed.

## Layout

| Path | What |
|---|---|
| `src/gen_spec.py` | model description from `config.json`, tuning knobs, layout plan and its checks, core-program constants |
| `src/gen_family.py` | model families as a table: config keys, weight names, fused matrices, RoPE variants, scalars |
| `src/gen_kern.cc` | the AIE core program (C++, AIE API), compiled per model with the plan's constants |
| `src/gen_design.py` | the IRON designs: one token (`gen_token`), two sequences (`gen_token2`) |
| `src/gen_engine.py` | host side: weight packing and its disk cache, per-token step, speculative verify step, prompt prefill, continuation |
| `src/pack_w4.py`, `src/cal_bilingual.txt` | offline int4 packer (calibrated AWQ-style and GPTQ recipes) and its English / Korean calibration text |
| `src/spec_draft.py` | prompt-lookup drafter for speculative decoding |
| `src/prefill_gemm.py`, `src/q8_dequant.cc`, `src/q4_dequant.cc`, `src/mm_epi_bf16.cc` | prompt GEMM on the engine's weight buffers |
| `src/gen_server.py`, `src/gen_server_test.py`, `src/gen_server_unit.py` | OpenAI-style HTTP server, its test on the NPU, its CPU-only unit tests |
| `src/gen_run.py`, `src/gen_ref.py`, `src/ref_stream.py`, `src/long_ref.py` | tests and benchmarks, CPU references |
| `src/qual_lib.py`, `src/qual_ref.py`, `src/qual_report.py`, `src/qual_kld.py`, `src/qual_text.txt` | accuracy harness (5,120 positions against a precise reference) |
| `src/gen_fit.py`, `src/gen_tune.py`, `src/fam_synth.py` | core memory used by a build, tuning sweep, small random-weight models that test a family entry |
| `src/gen_energy.py`, `src/hw_sampler.py` | energy per token against llama.cpp (read-only power counters) |
| `src/model_download.py`, `src/gguf_download.py` | model and GGUF downloads with SHA256 checks |
| `data/sample_sentences.json` | 128 short test sentences (Korean and English) used by the tools |

## How this was written

The code and documents in this repository were written by Claude, Anthropic's AI model, working with the repository
owner, who directed the work and ran everything on their own machine.

## License

Apache-2.0 WITH LLVM-exception (see [LICENSE](LICENSE)), the same as mlir-aie, from which `src/prefill_gemm.py` and
parts of `src/gen_kern.cc` are derived. Third-party notes: [NOTICE.md](NOTICE.md). Model weights are not included
and keep their own licenses.
