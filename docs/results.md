# Results

Machine: AMD Ryzen 5 PRO 7640HS mini PC (Phoenix, XDNA1 NPU, Radeon 760M iGPU), dual-channel DDR5, Windows 11 Pro,
NPU driver 32.0.20102.4480, NPU power mode Default. Software versions: [setup.md](setup.md). CPU references:
Hugging Face Transformers 5.24, PyTorch 2.15 in bf16 on the same machine.

Conditions that apply to everything below:

- **One machine, single runs.** Most numbers are one run each, not means of repeats; the same decode speed
  measured on different occasions that morning differs by a few percent (Llama-3.2-1B int8: 18.2–19.0 tokens/s).
- **Speed and energy** were measured on the morning of 2026-11-27 with nothing else running on the machine (it
  rested at 5–6 W). **Accuracy** counts do not depend on load; where they come from another run than the speeds, the
  section says so.
- The KV cache is compiled for 4,096 positions (`--tmax 4096`) unless noted.
- The int8 numbers of the 2026-11-27 tables were measured with an earlier int8 path that dequantized every weight
  tile to bf16 on the cores; the current engine multiplies int16 activations on the integer MAC instead. The int4,
  speculative-decoding and start-up sections near the end were measured on the current engine in early December
  2026, each with its own int8 baseline from the same series.

## Models that ran

| Model | Family | Hidden / MLP width | Layers | Query / KV heads × head size | Packed weights, int8 / bf16 (GiB) | Lowest free memory during the run, int8 / bf16 (GB) |
|---|---|---|---|---|---|---|
| HyperCLOVAX-SEED-Text-Instruct-0.5B | `llama` | 1,024 / 4,096 | 24 | 16 / 8 × 128 | 0.54 / 1.06 | 7.2 / 6.7 |
| Qwen2.5-0.5B-Instruct | `qwen2` | 896 (run at 1,024) / 4,864 | 24 | 14 (run as 16) / 2 × 64 | 0.55 / 1.07 | 6.8 / 6.3 |
| MiniCPM5-1B | `llama` | 1,536 / 4,608 | 24 | 16 / 2 × 128 | 0.85 / 1.64 | 7.2 / 6.4 |
| TinyLlama-1.1B-Chat | `llama` | 2,048 / 5,632 | 22 | 32 / 4 × 64 | 1.00 / 1.93 | 7.4 / 6.4 |
| LFM2.5-1.2B-Instruct | `lfm2` | 2,048 / 8,192 | 16 (10 conv) | 32 / 8 × 64 | 1.14 / 2.20 | 7.2 / 6.0 |
| Llama-3.2-1B-Instruct | `llama` | 2,048 / 8,192 | 16 | 32 / 8 × 64 | 1.19 / 2.31 | 6.2 / 5.4 |
| Kanana-2 1.3B | `kanana2_tiny` | 1,280 / 5,760 | 32 (24 window) | 32 / 8 × 128 | 1.24 / 2.41 | 6.2 / 5.2 |
| HyperCLOVAX-SEED-Text-Instruct-1.5B | `llama` | 2,048 / 7,168 | 24 | 16 / 8 × 128 | 1.52 / 2.95 | 6.2 / 4.8 |
| Qwen2.5-1.5B-Instruct | `qwen2` | 1,536 / 8,960 | 28 | 12 / 2 × 128 | 1.49 / 2.88 | 5.9 / 4.5 |
| Qwen3-1.7B | `qwen3` | 2,048 / 6,144 | 28 | 16 / 8 × 128 | 1.65 / 3.21 | 5.9 / 4.6 |
| LFM3-1.7B | `lfm3` | 2,048 / 7,680 | 24 (13 conv, 5 window) | 16 / 4 × 128 | 1.68 / 3.25 | 6.0 / 4.9 |
| MiniCPM5-2B | `llama` | 2,048 / 6,144 | 42 | 16 / 2 × 128 | 2.16 / 4.19 | 5.7 / 3.7 |
| Kanana-2 3B | `qwen3` | 2,560 / 8,192 | 32 | 32 / 8 × 128 | 3.06 / (6.1, does not fit) | 4.5 / – |
| Qwen3-Embedding-0.6B (as a decoder) | `qwen3` | 1,024 / 3,072 | 28 | 16 / 8 × 128 | 0.57 / 1.11 | 7.2 / 6.1 |

- Free memory at the start of these runs was 8–9 GB; the tools stop below 2.5 GB. The last column is from the
  regression runs, which for Llama, LFM3 (int8) and Qwen3-Embedding (bf16) include the long-prompt test with a cache
  of 8,192 positions.
- Kanana-2 3B in bf16 needs 6.1 GB for the weights alone and does not fit this PC. Qwen3-1.7B in bf16 ran with a
  1,024-position cache in this set and, in a separate run with the default 4,096 positions, at
  7.0 tokens/s with 4.1 GB left at the lowest point; the night
  before, with less memory free, the same build stopped at the 2.5 GB guard six times out of six.
- Qwen3-Embedding-0.6B is an embedding model with the Qwen3-0.6B shape. It is run here as a decoder against its
  own CPU reference to test that shape; its text is not meaningful.
- HyperCLOVAX-SEED-Text-Instruct-1.5B is a gated repository.
- The two Qwen2.5 models have biases on the q, k and v matrices ([design.md](design.md#linear-layer-biases)).
  Qwen2.5-0.5B's hidden size, 896, is below the engine's 1,024: it runs at 1,024 with 128 zero
  channels, and its 7 query heads per KV head get one zero query head each.

## Decode speed

Tokens per second over 64–96 decode steps after a short prompt.

| Model | int8 | bf16 | Two sequences per run, int8: total (gain over one) |
|---|---|---|---|
| HyperCLOVAX-SEED-Text-Instruct-0.5B | 34.3 | 19.9 | 44.0 (1.27x) |
| Qwen2.5-0.5B-Instruct | 31.9 | 18.1 | 40.2 (1.25x) |
| MiniCPM5-1B | 21.5 | 12.1 | refused by the plan |
| TinyLlama-1.1B-Chat | 20.3 | 11.2 | 27.0 (1.33x) |
| LFM2.5-1.2B-Instruct | 19.3 | 10.4 | 27.2 (1.41x) |
| Llama-3.2-1B-Instruct | 18.6 | 10.1 | 25.7 (1.36x) |
| Kanana-2 1.3B | 14.9 | 7.9 | refused by the plan |
| HyperCLOVAX-SEED-Text-Instruct-1.5B | 14.4 | 7.7 | 20.0 (1.39x) |
| Qwen2.5-1.5B-Instruct | 13.6 | 7.3 | refused by the plan |
| Qwen3-1.7B | 13.3 | 7.1 | 18.3 (1.37x) |
| LFM3-1.7B | 13.0 | 6.9 | 17.7 (1.36x) |
| MiniCPM5-2B | 9.5 | 5.2 | refused by the plan |
| Kanana-2 3B | 7.1 | – | refused by the plan |
| Qwen3-Embedding-0.6B (as a decoder) | 31.8 | 18.7 | 41.1 (1.29x) |

- Decoding is bound by the NPU's DDR reads; int8 reads half the bytes.
- Two sequences per run: 1.25–1.41x with int8 (the cores' int8 dequantization, in the earlier int8 path, becomes the
  limit).
  With bf16 weights the gain is close to two: Llama-3.2-1B 9.9 → 19.2 tokens/s in total,
  LFM3-1.7B 6.8 → 13.3 (measured on 2026-11-26/27 with the f32 logits, before the regression
  set above; bf16 two-sequence runs are not part of that set).
- "Refused by the plan": at the time of these measurements the two-sequence build did not fit a core for this
  shape ([design.md](design.md#what-fits-a-core)) and the model ran one sequence per run. The current plan splits
  the down projection into up to 4 K slices and accepts these shapes too; two-sequence runs of them have not been
  measured.
- These speeds were measured before the f32 residual stream became the default, the two Qwen2.5 rows a few hours
  after the others (shortly after 11:00, in the runs that first checked those models). Alternating runs with it on
  and off gave 18.49 and 18.52 tokens/s (Llama-3.2-1B int8, three runs each), and the regression
  runs with it on (around midday; mid-afternoon for the two Qwen2.5 models), made while a background job was using
  the machine, gave between 4 % less and 3 % more than the table.
- Over a longer generation the speed falls a little as the cache fills: the 768-token window of the energy run
  gave 18.1 tokens/s for Llama-3.2-1B int8.

### Prompt processing

512-token prompts back to back for 40 s (the energy run's prompt window), tokens per second:

| Model | NPU int8 | NPU bf16 |
|---|---|---|
| Llama-3.2-1B | 435 | 546 |
| Qwen3-1.7B | 286 | 355 |
| LFM3-1.7B | 300 | 384 |

int8 prompts are slower than bf16 prompts because the cores dequantize every weight tile first.

### Long context

A 6,000-token English prompt through the prefill, then 64 decode steps compared with the CPU reference (KV cache
compiled for 8,192 positions).

| Model | Weights | Prompt time | Decode: short context → after 6,000 tokens | Top token = CPU (65 positions) | KL to the CPU |
|---|---|---|---|---|---|
| Llama-3.2-1B | int8 | 18.6 s (323 tokens/s) | 18.6 → 15.7 tokens/s | 64/65 | 0.0011 |
| Llama-3.2-1B | bf16 | 15.5 s (391 tokens/s) | 10.1 → 9.2 tokens/s | 64/65 | 0.0005 |
| LFM3-1.7B | int8 | 21.5 s (281 tokens/s) | 13.0 → 12.6 tokens/s | 63/65 | 0.0018 |
| Qwen3-Embedding-0.6B (as a decoder) | bf16 | 18.9 s (319 tokens/s) | 18.7 → 12.7 tokens/s | 63/65 | 0.0029 |

Llama has 8 KV heads and a head size of 64, so every lane reads a whole head's cache; LFM3 has 4 KV heads and only
6 of its 24 layers attend over the whole context.

## Accuracy

### Against a precise reference, 5,120 positions

`src/qual_text.txt` (English and Korean prose written for this purpose) cut into ten 512-token windows; every
position gets the true token, and the model's prediction is compared with a **precise reference**: the released
bf16 weights computed with fp32 activations on the CPU. Decode path only, up to 512 positions of context. "Top" is
the share of positions whose most probable token is the reference's; KL is KL(reference ‖ variant) in nats, a
lower bound that is exact on the reference's 2,048 most probable tokens. The standard error of a top-token share
here is about 0.2 points (blocks of 64 positions).

| Model | NPU bf16: top, KL | NPU int8: top, KL | PyTorch bf16 on the CPU: top (counting ties), KL | Reference's own logits rounded to bf16: top (counting ties), KL |
|---|---|---|---|---|
| Llama-3.2-1B | 99.14 %, 0.00020 | 97.87 %, 0.00109 | 97.87 % (99.47 %), 0.00048 | 98.12 % (100.00 %), 0.00021 |
| Qwen3-1.7B | 99.04 %, 0.00046 | 97.29 %, 0.00285 | 97.89 % (99.49 %), 0.00101 | 98.34 % (100.00 %), 0.00029 |
| LFM3-1.7B | 98.24 %, 0.00091 | 96.80 %, 0.00333 | 97.13 % (98.96 %), 0.00146 | 98.36 % (100.00 %), 0.00023 |

- The NPU columns are the engine with f32 logits and the f32 residual stream, which is the default (measured in
  the night and morning of 2026-11-27 with `--tune res32=1`, hours before that became the default).
- A run that returns bf16 logits has exact ties between the two most probable tokens at about 3 % of positions
  (the last column shows what rounding the logits alone costs). "Counting ties" counts a position as agreeing when
  the reference's token shares the highest logit. The engine's f32 logits have no ties.
- By KL the engine with bf16 weights is closer to the precise reference than PyTorch in bf16, because PyTorch in
  bf16 rounds the residual stream and the logits to bf16 and the engine does not.

Two more models, measured the same way but one step earlier (f32 logits, bf16 residual stream):

| Model | NPU bf16: top, KL | NPU int8: top, KL | Reference's own logits rounded to bf16 |
|---|---|---|---|
| HyperCLOVAX-SEED 0.5B (4,608 positions) | 98.46 %, 0.00053 | 96.94 %, 0.00207 | 97.72 % (100.00 %), 0.00033 |
| TinyLlama-1.1B | 99.28 %, 0.00019 | 98.01 %, 0.00092 | 98.38 % (100.00 %), 0.00017 |

One model with biases went through the harness, with int8 weights only (5,120 positions):

| Model | NPU int8, default: top, KL | NPU int8 with the bf16 residual stream: top, KL | Reference's own logits rounded to bf16 |
|---|---|---|---|
| Qwen2.5-0.5B | 96.89 %, 0.00226 | 96.78 %, 0.00234 | 97.99 % (100.00 %), 0.00024 |

Paired over the same positions, the f32 residual stream lowers this model's KL by 0.00008 ± 0.00004.

### llama.cpp on the same text

llama.cpp's `llama-perplexity` scores the second half of each window (2,550 positions). Against the same precise
reference, on those positions:

| Model | NPU int8: top, KL | llama.cpp Q8_0, CPU | llama.cpp Q8_0, Vulkan | llama.cpp F16, CPU |
|---|---|---|---|---|
| Llama-3.2-1B | 97.88 %, 0.00110 | 97.73 %, 0.00146 | 97.69 %, 0.00141 | 99.92 %, 0.00001 |
| Qwen3-1.7B | 97.61 %, 0.00281 | 96.98 %, 0.00590 | 96.35 %, 0.00589 | 100.00 %, 0.00006 |
| LFM3-1.7B | 97.02 %, 0.00293 | 94.75 %, 0.00834 | 94.98 %, 0.00822 | 96.39 %, 0.00406 |

Read this table with care. For Llama the two 8-bit formats are close to each other. For Qwen3 the Q8_0 and F16 GGUF files
come from different publishers. For LFM3, llama.cpp's F16 itself is at KL 0.004 from the Hugging Face
implementation, so that row compares implementations more than weight formats; we did not find the cause.

### Against the bf16 CPU reference, every model

Each model's own 48-token greedy continuation of an English and a Korean prompt (`gen_ref.py`, PyTorch bf16), every
position teacher-forced: from position 0 through decode steps, and with the prompt through the prefill. Cosine and
KL are between the engine's logits and the reference's. Engine:
today's default (f32 logits, f32 residual stream), run on 2026-11-27 around midday (the two Qwen2.5 models
in the afternoon).

| Model | Weights | Top token = CPU, from position 0 | after the prefilled prompt | Worst logits cosine (from 0 / after prompt) | Mean KL (from 0 / after prompt) | Free greedy generation: tokens identical to the CPU's (en · ko) |
|---|---|---|---|---|---|---|
| HyperCLOVAX-SEED-Text-Instruct-0.5B | int8 | 67/67 | 49/49 | 0.9972 / 0.9991 | 0.0014 / 0.0016 | 22/48 · 15/48 |
| HyperCLOVAX-SEED-Text-Instruct-0.5B | bf16 | 67/67 | 49/49 | 0.9992 / 0.9997 | 0.0007 / 0.0007 | 22/48 · 15/48 |
| Qwen2.5-0.5B-Instruct | int8 | 82/88 | 45/49 | 0.9139 / 0.9995 | 0.0136 / 0.0024 | 9/48 · 27/48 |
| Qwen2.5-0.5B-Instruct | bf16 | 86/88 | 47/49 | 0.9945 / 0.9998 | 0.0020 / 0.0009 | 9/48 · 27/48 |
| MiniCPM5-1B | int8 | 68/71 | 49/49 | 0.9906 / 0.9993 | 0.0042 / 0.0022 | 19/48 · 25/48 |
| MiniCPM5-1B | bf16 | 70/71 | 49/49 | 0.9982 / 0.9995 | 0.0020 / 0.0008 | 19/48 · 3/48 |
| TinyLlama-1.1B-Chat | int8 | 71/74 | 48/49 | 0.9959 / 0.9997 | 0.0022 / 0.0007 | 48/48 · 0/48 |
| TinyLlama-1.1B-Chat | bf16 | 73/74 | 48/49 | 0.9991 / 0.9999 | 0.0004 / 0.0004 | 26/48 · 0/48 |
| LFM2.5-1.2B-Instruct | int8 | 68/68 | 49/49 | 0.9982 / 0.9994 | 0.0013 / 0.0008 | 48/48 · 48/48 |
| LFM2.5-1.2B-Instruct | bf16 | 68/68 | 49/49 | 0.9993 / 0.9999 | 0.0009 / 0.0004 | 48/48 · 48/48 |
| Llama-3.2-1B-Instruct | int8 | 91/94 | 49/49 | 0.9812 / 0.9965 | 0.0062 / 0.0005 | 48/48 · 7/48 |
| Llama-3.2-1B-Instruct | bf16 | 90/94 | 49/49 | 0.9948 / 0.9997 | 0.0014 / 0.0002 | 48/48 · 17/48 |
| Kanana-2 1.3B | int8 | 67/70 | 48/49 | 0.9521 / 0.9481 | 0.0022 / 0.0017 | 48/48 · 4/48 |
| Kanana-2 1.3B | bf16 | 70/70 | 49/49 | 0.9927 / 0.9949 | 0.0011 / 0.0009 | 37/48 · 4/48 |
| HyperCLOVAX-SEED-Text-Instruct-1.5B | int8 | 66/67 | 48/49 | 0.9811 / 0.9959 | 0.0022 / 0.0024 | 48/48 · 9/48 |
| HyperCLOVAX-SEED-Text-Instruct-1.5B | bf16 | 67/67 | 48/49 | 0.9973 / 0.9988 | 0.0006 / 0.0007 | 48/48 · 9/48 |
| Qwen2.5-1.5B-Instruct | int8 | 86/88 | 48/49 | 0.9542 / 0.9995 | 0.0090 / 0.0010 | 44/48 · 25/48 |
| Qwen2.5-1.5B-Instruct | bf16 | 86/88 | 48/49 | 0.9805 / 0.9998 | 0.0046 / 0.0005 | 44/48 · 33/48 |
| Qwen3-1.7B | int8 | 69/71 | 49/49 | 0.9849 / 0.9992 | 0.0087 / 0.0085 | 17/48 · 48/48 |
| Qwen3-1.7B | bf16 | 71/71 | 48/49 | 0.9959 / 0.9998 | 0.0015 / 0.0023 | 48/48 · 15/48 |
| LFM3-1.7B | int8 | 37/41 | 9/9 | 0.9988 / 0.9992 | 0.0032 / 0.0002 | – |
| LFM3-1.7B | bf16 | 37/41 | 9/9 | 0.9996 / 0.9996 | 0.0010 / 0.0001 | – |
| MiniCPM5-2B | int8 | 70/70 | 48/48 | 0.9956 / 0.9980 | 0.0032 / 0.0025 | 47/47 · 48/48 |
| MiniCPM5-2B | bf16 | 70/70 | 48/48 | 0.9965 / 0.9992 | 0.0017 / 0.0011 | 47/47 · 47/48 |
| Kanana-2 3B | int8 | 67/70 | 47/49 | 0.9688 / 0.9891 | 0.0125 / 0.0072 | 18/48 · 14/41 |
| Qwen3-Embedding-0.6B (as a decoder) | int8 | 41/43 | 24/25 | 0.9110 / 0.9986 | 0.0329 / 0.0053 | 11/24 |
| Qwen3-Embedding-0.6B (as a decoder) | bf16 | 43/43 | 25/25 | 0.9981 / 0.9997 | 0.0019 / 0.0016 | 24/24 |

How to read the last column, and the counts in general:

- The reference here is PyTorch in **bf16**, whose logits have exact ties at a few percent of positions, and whose
  own distance from the precise reference is about as large as the engine's (previous section). A different top
  token therefore does not show which side is right; in the cases we examined, two candidates were tied or nearly
  tied.
- Free generation follows the reference until the first such position and then continues with other words, so an
  early split says little. Since the engine's logits are f32 it decides exact ties of the bf16 reference by the
  real values. Three early splits were looked at one by one in the morning's run (the Korean prompt with bf16
  weights: HyperCLOVAX-SEED 1.5B at 9/48, MiniCPM5-1B at 3/48, Kanana-2 1.3B at 4/48): each was at a position
  where the bf16 reference has an exact tie or where two CPU computations of the same model disagree with each
  other.
- The f32 residual stream brings the engine closer to the precise reference (previous section) but not closer to
  this bf16 reference, which rounds its own residual stream: compared with the morning's run without it, the top
  token agrees at 3,024 instead of 3,028 of 3,087 positions in total, with 12 of the table's counts
  higher and 12 lower.
- Kanana-2 and Qwen2.5 have the lowest worst cosines of the language models with int8 weights. Kanana-2:
  0.95–0.99, with a mean KL of 0.0125 from position 0 for Kanana-2 3B. Qwen2.5, from position 0: 0.914 (0.5B) and 0.954
  (1.5B), with a mean KL of 0.0136 and 0.0090. For Qwen2.5 the same runs with the bf16 residual stream, which is how
  this reference computes, gave 0.978 and 0.968; after the prefilled prompt both models are at 0.999 or above in
  both formats; and against the precise reference Qwen2.5-0.5B with int8 weights lies inside the range of the
  other models (section above).
- Qwen3-Embedding-0.6B int8 has one position with cosine 0.911 from position 0; it is an embedding model run as a
  decoder (see above).

### Two sequences per run

Both sequences decoded together, each teacher-forced against its reference after its prefilled prompt (int8), next
to the same check with one sequence per run:

| Model | Together: sequence 0 · sequence 1 | Alone |
|---|---|---|
| HyperCLOVAX-SEED-Text-Instruct-0.5B | 49/49 · 49/49 | 49/49 · 49/49 |
| Qwen2.5-0.5B-Instruct | 45/49 · 49/49 | 45/49 · 49/49 |
| TinyLlama-1.1B-Chat | 49/49 · 48/49 | 48/49 · 49/49 |
| LFM2.5-1.2B-Instruct | 49/49 · 49/49 | 49/49 · 49/49 |
| Llama-3.2-1B-Instruct | 49/49 · 46/49 | 49/49 · 46/49 |
| HyperCLOVAX-SEED-Text-Instruct-1.5B | 48/49 · 49/49 | 48/49 · 48/49 |
| Qwen3-1.7B | 48/49 · 47/49 | 49/49 · 48/49 |
| LFM3-1.7B | 9/9 · 12/12 | 12/12 |
| Qwen3-Embedding-0.6B (as a decoder) | 24/25 · 24/25 | 24/25 |

## int4 weights (`--w4`)

Current engine, early December 2026, one sequence per run, `--tmax 2048`. The int8 row is the same series' baseline;
its speed is below the 2026-11-27 table above (18.6 tokens/s for this model), which was measured with the earlier
int8 path and in another session, so compare the rows of this table with each other.

| Llama-3.2-1B-Instruct | Decode, ms per token (tokens/s) | Packed weight buffers |
|---|---|---|
| int8 (`--w8`) | 67.4 (14.8) | 1,217 MiB (layers 957 + LM head 260) |
| int4 layers, int8 LM head (`--w4 --tune w4_lm=0`) | 33.8–34.1 (29.3–29.6), 1.98x | 738.8 MiB |
| int4 layers and LM head, top-64 rescoring (`--w4`) | 30.2 (33.1) best run, +13 % over the row above | 608.8 MiB (−130 MiB) |

- The host's top-64 rescoring of the int4 LM head took 1.5–2.2 ms per token (included above) and moved KL to the
  precise reference by +0.001 to +0.004.
- Kanana-2 1.3B with `--w4`: 35.8 ms per token (27.9 tokens/s). With the down projections in int8 (`w4_w2=0`, which
  this model needed before its MLP width was padded) 69.7 ms; with the LM head in int8 (`w4_lm=0`) 46.3 ms.
- Every int4 build checked with `gen_fit.py` (18 builds, one and two sequences) fits the 16 KB of program memory:
  1,424–3,648 bytes free with one sequence, at least 496 with two.

### int4 accuracy by packing recipe

Llama-3.2-1B-Instruct, the first two windows of the accuracy harness (1,024 positions, English and Korean passages
alternating), NPU against the precise reference. The int8 row differs from the 5,120-position table above only
because it covers fewer positions.

| Weights | Top token = reference | KL | English: top, KL | Korean: top, KL |
|---|---|---|---|---|
| int8 | 97.56 % | 0.00152 | | |
| int4 `rtn_v1` (packed by the engine), LM head int8 | 62.40 % | 0.4100 | KL 0.340 | KL 0.516 |
| int4 `awq_v1` (`pack_w4.py`, ~68 s) | 64.84 % | 0.3098 | 75.27 %, 0.203 | 56.31 %, 0.397 |
| int4 `gptq_v1` (`pack_w4.py --recipe gptq`, 4–5 min) | 71.58 % | 0.2126 | 80.04 %, 0.1457 | 64.65 %, 0.2673 |
| int4 `gptq_v1`, down projections int8 (`--tune w4_w2=0`, ~3.3 min) | 84.57 % | 0.0673 | 87.42 %, 0.0570 | 82.24 %, 0.0758 |

- The `gptq_v1` rows use the default int4 LM head with top-64 rescoring. In `gptq_v1`, Llama-3.2-1B's down
  projections (8,192 inputs, too few calibration tokens for a full-rank Hessian) keep the `awq_v1` result.
- With plain rounding the Korean KL is about 1.5 times the English one, and the down projections carry about 64 % of
  the total. `gptq_v1` roughly halves the KL at full int4 speed; keeping the down projections in int8 lowers it to
  a sixth of plain rounding's, and the Korean KL from 0.516 to 0.076.
- All int4 variants stay far from int8 on this measure.
- Kanana-2 1.3B, `awq_v1` against `rtn_v1` (pack ~93 s, 1.39 GB peak memory): English KL 1.084 → 0.691, Korean KL
  0.596 → 0.317.

### Prompt processing with int4

After the rewrite of the int4 dequantization (inner loop 36 → 14 instruction bundles) the int4 prompt GEMM reaches
1.54–1.66 TFLOPS. The GEMM test checks, for int4 and int8 matrices alternating as in the engine, that the
dequantized weights equal bf16(q × s) bit for bit, that the products agree with a float64 reference, that prompt
lengths ending in a partial block give the same bits as a full block, that a second run gives the same bits, and
that the rows past the prompt stay untouched. For 1,024-token prompts the NPU GEMM time fell
by 10 %, and Llama-3.2-1B with int4 weights processes them at 443–473 tokens/s end to end.

### Start-up

With the packed-weight cache, compilation before packing and no second clearing of the KV cache, a warm server start
took 4–9 s instead of 24–40 s; reading the cache took 0.3–0.4 s, and the bytes sent to the NPU are the same as
from a fresh packing.

## Speculative decoding

`--spec` (prompt-lookup drafts, `--spec-ngram 2:4`, verified by the two-sequence program on one KV cache), Llama-3.2-1B-
Instruct with `--w4`, greedy, against plain decoding of the same prompts (`gen_run.py --spec-test`):

| Prompt kind | Speed against plain decoding | Tokens identical to plain decoding |
|---|---|---|
| repeating text from the prompt | 1.80x (up to 46 tokens/s) | all |
| retrieval (answer from a given passage) | 1.26x | all |
| code edit | 1.14x | all |
| chat | 1.00–1.02x | all |

- A step without a draft runs the one-sequence program, so chat, where drafts rarely hit, loses nothing.
- The verify step was also checked against one-sequence steps on Qwen2.5-1.5B, TinyLlama-1.1B, Qwen3-1.7B and
  Kanana-2 1.3B (across the edge of its 1,024-position window).
- The build adds about 30 MB to a one-sequence engine.

## Server

`gen_server_test.py` with Llama-3.2-1B int8 on the default engine (2026-11-27 11:47): all checks pass.

| Check | Result |
|---|---|
| Two requests at once | 5.8 s together, 7.83 s one after the other (1.35x); tokens identical to each request alone (64/64 and 64/64) |
| Follow-up in a 1,824-token conversation | 1,766 positions kept: prompt 0.62 s instead of 4.84 s, same answer |
| Short follow-up | 93 of 113 positions kept; 25/25 tokens identical to a from-scratch run |
| 1,500-token prompt | 3.56 s (421 tokens/s), then 17.9 tokens/s |
| Streaming | first piece after 0.06 s |
| Access rules | foreign `Origin` 403, wrong content type 415, oversized body 413 |

## Energy per token

Method (`gen_energy.py`): per model and backend one process; a 768-token greedy decode window, a rest, then
512-token prompts back to back for 40 s; rest phases of 40 s between processes. Power is the APU's own telemetry
read once per second: AMD ADL "ASIC power" from the Radeon driver, with the RAPL package counter next to it (the two
agreed within 0.7 W in every window). This is **not a wall meter**: DRAM, storage, fans and the power supply's
losses are outside it. "Above rest" subtracts the mean of the rest phases right before and after. llama.cpp
b12626 (`llama-server`, Vulkan on the Radeon 760M, 6 CPU threads for the CPU runs), same token ids on every
backend. Measured 2026-11-27 09:44–10:41; the rest phases were at 4.9–5.9 W.

Decode, joules per generated token, whole APU / above rest:

| Model | NPU int8 | GPU Q8_0 | CPU Q8_0 | NPU bf16 | GPU F16 | CPU F16 |
|---|---|---|---|---|---|---|
| Llama-3.2-1B | 0.49 / 0.21 | 0.80 / 0.69 | 1.32 / 1.13 | 0.86 / 0.33 | 1.11 / 0.93 | 2.14 / 1.80 |
| Qwen3-1.7B | 0.69 / 0.29 | 1.15 / 0.98 | 1.91 / 1.64 | 1.24 / 0.45 | 1.55 / 1.27 | 3.02 / 2.54 |
| LFM3-1.7B | 0.74 / 0.31 | 1.17 / 1.00 | 1.82 / 1.55 | 1.28 / 0.43 | 1.56 / 1.26 | 2.90 / 2.43 |

Decode speed in the same windows, tokens per second:

| Model | NPU int8 | GPU Q8_0 | CPU Q8_0 | NPU bf16 | GPU F16 | CPU F16 |
|---|---|---|---|---|---|---|
| Llama-3.2-1B | 18.1 | 47.0 | 28.7 | 9.9 | 26.9 | 16.0 |
| Qwen3-1.7B | 12.7 | 32.9 | 19.9 | 6.8 | 19.1 | 11.3 |
| LFM3-1.7B | 12.8 | 32.4 | 21.0 | 6.7 | 18.9 | 11.6 |

APU power while decoding, watts:

| Model | NPU int8 | GPU Q8_0 | CPU Q8_0 | NPU bf16 | GPU F16 | CPU F16 |
|---|---|---|---|---|---|---|
| Llama-3.2-1B | 8.8 | 37.8 | 37.9 | 8.5 | 29.9 | 34.2 |
| Qwen3-1.7B | 8.8 | 38.0 | 37.9 | 8.4 | 29.5 | 34.1 |
| LFM3-1.7B | 9.4 | 38.1 | 38.0 | 8.6 | 29.4 | 33.7 |

Prompt processing, joules per prompt token, whole APU / above rest (tokens/s):

| Model | NPU int8 | GPU Q8_0 | CPU Q8_0 | NPU bf16 | GPU F16 | CPU F16 |
|---|---|---|---|---|---|---|
| Llama-3.2-1B | 0.040 / 0.029 (435) | 0.034 / 0.031 (1508) | 0.175 / 0.158 (314) | 0.036 / 0.027 (546) | 0.033 / 0.028 (1294) | 0.340 / 0.307 (161) |
| Qwen3-1.7B | 0.062 / 0.043 (286) | 0.047 / 0.041 (1038) | 0.267 / 0.241 (206) | 0.058 / 0.044 (355) | 0.042 / 0.036 (943) | 0.503 / 0.453 (109) |
| LFM3-1.7B | 0.053 / 0.035 (300) | 0.050 / 0.044 (947) | 0.267 / 0.241 (206) | 0.049 / 0.035 (384) | 0.050 / 0.043 (775) | 0.517 / 0.464 (106) |

- **Decode.** Counting everything the APU draws, the NPU with int8 weights uses 37–40 % less
  energy per token than the GPU with Q8_0 (18–22 % less with bf16 against F16) and
  59–64 % less than the CPU with Q8_0. The GPU is 2.5–2.6 times faster
  (2.7–2.8 times with 16-bit weights).
- Above rest, the NPU's energy per token is 0.29–0.31 of the GPU's (int8 against Q8_0; 0.34–0.36
  for bf16 against F16).
- While decoding the APU draws 8.4–9.4 W with the NPU, 29–38 W with the GPU and
  34–38 W with the CPU.
- **Prompts.** Per prompt token the NPU uses 0.036–0.062 J and the GPU 0.033–0.050 J. Pair
  by pair the GPU needs between 3 % more and 28 % less than the NPU, and
  it processes prompts 2.0–3.6 times faster.
- An earlier measurement of ours (2026-11-24) ran while another job kept the machine at 19–20 W at rest. With that
  much rest power the faster backend wins on total energy; do not compare its numbers with these.

### NPU power mode Turbo

`xrt-smi configure --pmode turbo`, Llama-3.2-1B, measured once on 2026-11-27 (decode windows of the same tool):

| | Default | Turbo |
|---|---|---|
| Decode int8, tokens/s | 17.9 | 19.9 |
| APU power while decoding, W | 9.4 | 14.8 |
| J per token, whole APU | 0.52 | 0.74 |
| Decode bf16, tokens/s | 9.4 | 10.3 |
| J per token, bf16 | 0.95 | 1.39 |

11 % more speed for 42 % more energy per token (int8). Everything else in this document is in
Default.
