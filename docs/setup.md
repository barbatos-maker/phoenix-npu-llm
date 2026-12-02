# Setup (Windows 11, Phoenix NPU)

Everything installs into folders of your choice; nothing machine-wide is changed except what the Visual Studio
Build Tools installer does (and an NPU driver, if yours is older than required).

## Hardware and driver

- AMD Ryzen 7040 series ("Phoenix") with the NPU enabled; only a Ryzen 5 PRO 7640HS was tested. Device Manager
  shows "NPU Compute Accelerator Device"; `C:\Windows\System32\AMD\xrt-smi.exe examine` shows **NPU Phoenix**.
- NPU driver **32.0.20101** or newer (results here: 32.0.20102.4480, XRT 2.21.0, firmware 1.5.5.391 — the driver that
  comes with AMD Adrenalin). `xrt-smi validate` should pass.
- RAM: the weights stay in system memory next to the NPU buffers. The packed weights take, for example, 1.2 GiB
  (int8) or 2.3 GiB (bf16) for Llama-3.2-1B, 1.7 / 3.2 GiB for Qwen3-1.7B and 3.1 GiB (int8) for Kanana-2 3B; the
  KV cache adds 0.05–0.5 GiB at 4,096 positions (twice that with `--batch 2`, which keeps two caches), and PyTorch
  and the tokenizer come on top. The development PC shares its memory with other software and started its runs with
  8–9 GB free; the lowest free memory seen per model is in [results.md](results.md). The tools stop by themselves
  when free memory drops below 2.5 GB.

## Components (versions used for the published results)

| Component | Version | Notes |
|---|---|---|
| Python | 3.13 (64-bit) | 3.13.17 was used; any normal install works |
| XRT Windows SDK | 2.21.75 | `xrt_windows_sdk.zip` from the Xilinx/XRT releases (provides `pyxrt` for CPython 3.13) |
| mlir-aie (IRON) | commit `a1fd967` | its `utils\iron_setup.py` installs `mlir_aie 1.4.6.dev66+ga1fd967` and `llvm-aie` (Peano) `22.0.0.2026102001` into a venv `ironenv` |
| Visual Studio 2022 Build Tools | MSVC 14.44, Windows SDK 10.0.26100 | the designs take run-time parameters (`DispatchTime`), which IRON compiles into a small host DLL per design with MSVC |
| PyTorch | 2.15.0 (CPU) | prompt prefill small ops and attention, tensors on the host |
| Transformers | 5.24.0 | tokenizers, chat templates, RoPE classes; CPU references |

The kernels include headers that are new in mlir-aie (`aie_kernels/common/bf16_limbs.h`, `exp_f32.h`); use the commit
above or a newer one.

## Steps

1. **Python 3.13** — install it (or unpack the `python` NuGet package) and note `python.exe`.
2. **XRT SDK** — unzip `xrt_windows_sdk.zip` (2.21.75) to e.g. `C:\npu\xrt`.
3. **mlir-aie** (needs Git):

   ```bat
   git clone --recurse-submodules https://github.com/Xilinx/mlir-aie C:\npu\mlir-aie
   cd /d C:\npu\mlir-aie
   git config core.longpaths true
   git checkout a1fd967 && git submodule update --init --recursive
   python utils\iron_setup.py --xrt-root C:\npu\xrt
   ```

   This creates `ironenv` and writes `iron_env.cmd` (activates the venv; sets `MLIR_AIE_INSTALL_DIR`,
   `PEANO_INSTALL_DIR`, `XRT_ROOT`, the XRT paths and `PYTHONPATH` for `pyxrt`).
4. **VS 2022 Build Tools** — the components `Microsoft.VisualStudio.Component.VC.Tools.x86.x64` and
   `Microsoft.VisualStudio.Component.Windows11SDK.26100` are enough, e.g.

   ```bat
   vs_BuildTools.exe --quiet --wait --norestart --installPath C:\npu\vsbt ^
     --add Microsoft.VisualStudio.Component.VC.Tools.x86.x64 --add Microsoft.VisualStudio.Component.Windows11SDK.26100
   ```

5. **Python packages** into ironenv:

   ```bat
   call C:\npu\mlir-aie\iron_env.cmd
   pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
   pip install transformers==5.24.0
   ```

6. **This repository** — copy `scripts\env.example.cmd` to `scripts\env.cmd` and set `MLIR_AIE_DIR`, `VCVARS` and,
   if the data should live elsewhere, `PHOENIX_NPU_LLM_HOME`.
7. **Check** — run one of mlir-aie's examples first (e.g. `programming_examples\basic\passthrough_kernel`), then

   ```bat
   scripts\run.cmd model_download.py llama-3.2-1b-instruct
   scripts\run.cmd gen_run.py --model llama-3.2-1b-instruct --w8 --gen
   ```

   The first run of a model compiles its core program and designs, once per model, weight type and batch setting
   (the decode design alone took 9–74 s per build here); they are cached in `NPU_CACHE_HOME` (77 MB for one model
   in int8 with both batch settings). The cached core program is named after the model's compile-time constants,
   not after its source: after editing `src\gen_kern.cc`, point `NPU_CACHE_HOME` at an empty folder so that the
   builds are compiled again.

## Environment variables

| Variable | Set by | Meaning |
|---|---|---|
| `PHOENIX_NPU_LLM_HOME` | `env.cmd` | data folder: `models\<name>`, `results\`, `logs\`, `bench\`, `cache\` (default: the repository) |
| `MLIR_AIE_DIR` | `env.cmd` | mlir-aie checkout with `iron_env.cmd` (also where `long_ref.py` finds its text) |
| `VCVARS` | `env.cmd` | `vcvars64.bat` of the build tools |
| `NPU_CACHE_HOME` | `env.cmd` | IRON's compile cache (otherwise under your user profile) |
| `HF_HOME` | `env.cmd` | Hugging Face cache (the tools load local folders only) |
| `HF_TOKEN` | you, for one run | access token for `model_download.py` when a repository is gated; sent to huggingface.co only |
| `PHOENIX_NPU_LLM_API_KEY` | you | default of `gen_server.py --api-key` |
| `CXX=cl` | `env.cmd` | IRON builds the dispatch DLLs with MSVC |
| `KMP_BLOCKTIME=0` | `gen_run.py`, `gen_server.py` | PyTorch's OpenMP workers sleep at once instead of spinning 200 ms after every op (spinning cost +17 W during decode at the same speed); `--omp-blocktime 200` restores the library default |

## Notes

- With a non-English MSVC, IRON's compiler-output reader thread can print `UnicodeDecodeError` tracebacks while a
  design compiles; they are harmless (the build continues). `VSLANG=1033` in `env.cmd` reduces them.
- `pyxrt`'s `run.wait()` holds the GIL; the engine prepares the next token's instruction stream between `start()`
  and `wait()`.
- A Hyper-V guest cannot use the NPU: there is no pass-through for it (AMD, amd/xdna-driver issue #178). Run on the
  host.
