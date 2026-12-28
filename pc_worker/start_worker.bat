@echo off
cd /d "%~dp0"
set PC_WORKER_HOST=0.0.0.0
set PC_WORKER_PORT=8790
set NO_PROXY=*
echo Starting Nuvio Dub Local PC GPU Worker on port %PC_WORKER_PORT% (Idle VRAM = 0 MB)...
".venv\Scripts\python.exe" server.py
pause
