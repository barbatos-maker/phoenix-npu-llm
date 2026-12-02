@echo off
rem Run one of the src\ scripts in the phoenix-npu-llm environment: scripts\run.cmd gen_run.py --model ... [args]
setlocal
if not exist "%~dp0env.cmd" (echo copy scripts\env.example.cmd to scripts\env.cmd and set the paths & exit /b 1)
call "%~dp0env.cmd"
cd /d "%~dp0..\src"
python %*
exit /b %ERRORLEVEL%
