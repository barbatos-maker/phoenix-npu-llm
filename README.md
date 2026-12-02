# phoenix-npu-llm

Direct **[IRON / mlir-aie](https://github.com/Xilinx/mlir-aie)** LLM inference engine for the **AMD Ryzen AI "Phoenix" NPU (XDNA1)** on **Windows**.  
No ONNX, no vendor runtime — every decode layer runs on the NPU's 16 AIE2 cores in `bf16`, `int8`, or `int4` (W4A16).

> **Experimental.** Built and benchmarked on a single Ryzen 5 PRO 7640HS mini PC (Windows 11, Default NPU power mode). Not affiliated with AMD.

[한국어 README](README.ko.md)

---

## Features

- **Full-NPU decode:** Norms, RoPE, KV-cache attention, gated MLP, short-conv mixers, and LM head all run on the 16 AIE2 cores in one NPU call per token.
- **4-bit quantization (`--w4`, W4A16 g128):** Halves weight memory and roughly doubles decode speed vs `int8`. The LM head also runs in `int4` with exact `bf16` host rescoring of the top-64 logits (`~1.5–2.2 ms`, `ΔKL +0.001–0.004`).
- **Offline EN/KO W4 calibrator (`src/pack_w4.py`):** Streaming AWQ-lite and guarded GPTQ calibration on bilingual text, auto-loaded from the disk pack cache (`gptq_v1 > awq_v1 > rtn_v1`).
- **Zero-RAM speculative decoding (`--spec`):** Reuses the 2-sequence kernel on a single shared KV cache (`+30 MB` RAM) with n-gram prompt lookup — up to **1.89×** faster on repeat/RAG/edits, zero penalty on chat.
- **OpenAI-compatible server (`src/gen_server.py`):** `/v1/chat/completions`, `/v1/completions`, SSE streaming, prefix cache reuse, 2-request batching, and disk-cached weights (**4–9 s** warm restart vs 24–40 s cold).

---

## Benchmarks (Ryzen 5 PRO 7640HS, Windows 11)

### Decode Speed & Weight Memory (`tmax=2048`, B=1)

| Model | Format | Weight Buffers | Peak Decode | Notes |
|---|---|---:|---:|---|
| `Llama-3.2-1B-Instruct` | `int8` (`--w8`) | 1,217 MiB | 14.8 tok/s (67.4 ms) | Same-series baseline |
| `Llama-3.2-1B-Instruct` | `int4` (`--w4`, W8 LM) | 739 MiB | 29.3 tok/s (34.1 ms) | `--tune w4_lm=0` |
| `Llama-3.2-1B-Instruct` | **`int4` (`--w4`, default)** | **609 MiB (-50%)** | **33.1 tok/s (30.2 ms)** | `w4_lm=1, topk=64` |
| `Kanana-2-1.3B` | `int4` (`--w4`, W8 `w2`) | ~748 MiB | 14.3 tok/s (69.7 ms) | `--tune w4_w2=0` |
| `Kanana-2-1.3B` | **`int4` (`--w4`, default)** | **~635 MiB** | **27.9 tok/s (35.8 ms)** | `w2` K-padded `5760→5888` (**1.95×**) |

*14 models tested across 11 model families (`bf16`/`int8`/`int4`) and energy benchmarks vs `llama.cpp`: see [docs/results.md](docs/results.md).*

### W4 Calibration Quality (`Llama-3.2-1B-Instruct`, 1,024 EN+KO positions)

| Variant | Top-1 Agree | Mean KL (All) | EN KL | KO KL |
|---|---:|---:|---:|---:|
| `int8` (`--w8`) | 97.56% | 0.00152 | — | — |
| `int4` `rtn_v1` (online RTN, W8 LM) | 62.40% | 0.4100 | 0.340 | 0.516 |
| `int4` `awq_v1` (`--recipe awq`, ~68s pack) | 64.84% | 0.3098 (-24%) | 0.203 | 0.397 |
| `int4` `gptq_v1` (`--recipe gptq`, full W4) | 71.58% | **0.2126 (-48%)** | 0.146 | 0.267 |
| `int4` `gptq_v1` + `--tune w4_w2=0` (W8 `down_proj`) | **84.57%** | **0.0673 (-84%)** | 0.057 | **0.076 (6.8× better)** |

On `Kanana-2-1.3B`, `awq_v1` (~93s pack) cuts EN KL `1.084 → 0.691` (-36%) and KO KL `0.596 → 0.317` (-47%).

### Speculative Decoding (`--spec`, `Llama-3.2-1B-Instruct` W4, greedy)

| Prompt Type | Token Match | Speedup | Notes |
|---|---:|---:|---|
| Repeat / Quote | 100% | **1.80–1.89×** | Peak up to **46 tok/s** |
| RAG | 100% | **1.25–1.26×** | Prompt n-gram reuse |
| Code Edit | 100% | **1.09–1.14×** | — |
| Open Chat | 100% | **0.98–1.02×** | Auto `B=1` fallback on miss |

---

## Quick Start

Full setup (IRON / `mlir-aie`, XRT, Peano): [docs/setup.md](docs/setup.md)

```cmd
:: 1. Download a model
python src\model_download.py llama-3.2-1b-instruct

:: 2. (Optional) One-time offline bilingual W4 calibration (auto-cached in NPU_PACK_CACHE)
python src\pack_w4.py --model llama-3.2-1b-instruct --recipe gptq

:: 3. Start the OpenAI-compatible server (W4 + prompt-lookup speculative decode)
python src\gen_server.py --model llama-3.2-1b-instruct --w4 --tmax 2048 --spec
```

CLI benchmarks, tuning knobs, and server options: [docs/usage.md](docs/usage.md).

---

## Documentation & Layout

| Path | Description |
|---|---|
| [docs/setup.md](docs/setup.md) | Windows environment & `mlir-aie` / XRT installation |
| [docs/usage.md](docs/usage.md) | CLI flags, `pack_w4.py`, `NPU_PACK_CACHE`, server API & security |
| [docs/design.md](docs/design.md) | AIE2 kernel layout, W4A16, prefill GEMM, shared-KV verify, next steps |
| [docs/results.md](docs/results.md) | Full 14-model benchmark tables, accuracy, and energy vs `llama.cpp` |
| `src/gen_{spec,family,design,engine}.py`, `src/gen_kern.cc` | Core NPU decode engine and model family table |
| `src/prefill_gemm.py`, `src/q4_dequant.cc`, `src/q8_dequant.cc` | Shared-weight NPU prefill GEMM kernels |
| `src/pack_w4.py`, `src/cal_bilingual.txt`, `src/spec_draft.py` | Offline W4 calibrator and prompt-lookup drafter |
| `src/gen_server.py`, `src/gen_run.py`, `src/qual_*.py` | OpenAI HTTP server, test harness, and KL accuracy evaluator |

---

## Limits

- **Hardware:** Tested only on Phoenix XDNA1 (`Ryzen 5 PRO 7640HS`, Windows 11). The integrated GPU with `llama.cpp` is still ~2.5× faster on raw decode; the NPU advantage is low power and zero GPU/CPU L3-cache interference.
- **Architectures:** Decoder-only models using `RMSNorm`, `RoPE`, and `SwiGLU` with `hidden_size <= 4096` (up to ~8B fits in W4 plan; 1B–4B is practical for speed). No `LayerNorm`, `GELU`, `MoE`, or encoder-decoder models.
- **Quantization:** `LFM3` (short-conv + output gate) is `bf16`-only; `LFM2.5` compiles in W4 but is unverified. `int4` trades accuracy for speed — use `pack_w4.py` for real workloads.
- **Speculative decoding (`--spec`):** Single-slot, attention-only models, greedy requests only (sampled requests automatically use standard 1-token steps).

---

## License

Apache-2.0 WITH LLVM-exception ([LICENSE](LICENSE)) — third-party attributions in [NOTICE.md](NOTICE.md).  
Code and docs were written by the repository owner together with Claude (Anthropic) and Gemini / Antigravity (Google DeepMind).
