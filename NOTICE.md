# Notices

## Code derived from or used with mlir-aie (IRON)

[mlir-aie](https://github.com/Xilinx/mlir-aie), Copyright (C) Advanced Micro Devices, Inc., Apache License v2.0 with
LLVM Exceptions.

- `src/prefill_gemm.py` is derived from mlir-aie's `programming_examples/basic/matrix_multiplication/whole_array`
  design and keeps its copyright header.
- `src/gen_kern.cc` includes, at compile time from the installed mlir-aie, `aie_kernels/common/bf16_limbs.h` and
  `aie_kernels/common/exp_f32.h`; its `vexp16` and `sexp16` are adapted from `exp_f32.h` (fewer polynomial terms,
  no NaN path) and the file says so next to AMD's copyright line.
- `src/mm_epi_bf16.cc` includes mlir-aie's `aie_kernels/transformer/mm_activation_epilogue.cc`.
- `src/prefill_gemm.py` uses mlir-aie's matrix-multiply and zero kernels (`aie.iron.kernels.mm`, `.zero`) and, for
  activation epilogues, its lookup-table kernel source.

## Run-time dependencies (not included)

| | License |
|---|---|
| mlir-aie / IRON, llvm-aie (Peano) | Apache-2.0 WITH LLVM-exception |
| XRT (pyxrt) | Apache-2.0 |
| PyTorch | BSD-3-Clause |
| Hugging Face Transformers, tokenizers | Apache-2.0 |
| NumPy | BSD-3-Clause |
| ml_dtypes | Apache-2.0 |

## Models (not included)

The tools download models from Hugging Face. Each model keeps its own license and terms of use; read the model
card before you download or use one. As the model cards stated them on 2026-11-27:

| Model | License on the model card |
|---|---|
| Llama-3.2-1B-Instruct (`model_download.py` uses the ungated copy at `unsloth/Llama-3.2-1B-Instruct`) | Llama 3.2 Community License |
| Qwen3-1.7B, Qwen3-Embedding-0.6B | Apache-2.0 |
| Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct | Apache-2.0 (the `LICENSE` file in each repository) |
| TinyLlama-1.1B-Chat-v1.0 | Apache-2.0 |
| MiniCPM5-1B, MiniCPM5-2B | Apache-2.0 |
| LFM3-1.7B, LFM2.5-1.2B-Instruct | LFM Open License v1.0 (`lfm1.0`) |
| HyperCLOVAX-SEED-Text-Instruct-0.5B, 1.5B | the publisher's own license (`hyperclovax-seed`); the 1.5B repository is gated |
| Kanana-2 1.3B, Kanana-2 3B | KananaOpenLicense (`kanana-open-license`) |

Several of these are the publishers' own licenses with their own conditions. GGUF files for the llama.cpp comparison come from LiquidAI, Qwen,
ggml-org and unsloth.

## Data

- `data/sample_sentences.json`: 128 short Korean / English sentences written for this project's tests.
- `src/qual_text.txt`: English and Korean prose written for this project's accuracy evaluation.
- `src/cal_bilingual.txt`: English and Korean prose written for this project's int4 offline calibration (disjoint from `qual_text.txt`).
