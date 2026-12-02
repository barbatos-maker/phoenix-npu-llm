@echo off
rem phoenix-npu-llm environment. Copy this file to env.cmd and set the three paths (docs/setup.md).
rem PHOENIX_NPU_LLM_HOME: models\, results\, logs\, bench\ and the compile caches (default: the repository folder)
set "PHOENIX_NPU_LLM_HOME=%~dp0.."
rem MLIR_AIE_DIR: the mlir-aie checkout whose utils\iron_setup.py created ironenv and iron_env.cmd
set "MLIR_AIE_DIR=C:\npu\mlir-aie"
rem VCVARS: vcvars64.bat of the VS 2022 Build Tools (MSVC builds the per-design host dispatch DLLs)
set "VCVARS=C:\npu\vsbt\VC\Auxiliary\Build\vcvars64.bat"

set "NPU_CACHE_HOME=%PHOENIX_NPU_LLM_HOME%\cache\npu"
set "HF_HOME=%PHOENIX_NPU_LLM_HOME%\cache\hf"
if not exist "%PHOENIX_NPU_LLM_HOME%\results" mkdir "%PHOENIX_NPU_LLM_HOME%\results"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "VSCMD_SKIP_SENDTELEMETRY=1"
rem optional: keep compiler temp files off the system drive
rem set "TEMP=%PHOENIX_NPU_LLM_HOME%\tmp" & set "TMP=%PHOENIX_NPU_LLM_HOME%\tmp"
call "%VCVARS%" >nul
if errorlevel 1 echo vcvars64 failed
set "CXX=cl"
set "VSLANG=1033"
pushd "%MLIR_AIE_DIR%"
call iron_env.cmd
popd
