@echo off
rem phoenix-npu-llm server: scripts\gen-server.cmd --model llama-3.2-1b-instruct --w8 [--port 8095] [--batch 2] [--tmax 4096]
rem Stop with Ctrl+C or POST http://127.0.0.1:8095/admin/shutdown
setlocal
if not exist "%~dp0env.cmd" (echo copy scripts\env.example.cmd to scripts\env.cmd and set the paths & exit /b 1)
call "%~dp0env.cmd"
cd /d "%~dp0..\src"
python gen_server.py %*
exit /b %ERRORLEVEL%
