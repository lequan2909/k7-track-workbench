# Cai dat co lap 100% trong .venv cho Windows 11 + GTX 1080 (Pascal sm_61)
# KHONG sua registry, KHONG cai driver, KHONG anh huong Python he thong Win 11.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "=== Nuvio Dub PC GPU Worker Setup (Win 11 / GTX 1080 Safe) ===" -ForegroundColor Cyan
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

if (-not (Test-Path ".venv")) {
    Write-Host "Tao moi truong ao co lap .venv..."
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        uv venv .venv --python 3.11 --seed
    } else {
        python -m venv .venv
    }
}

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

$env:NO_PROXY = "*"
Write-Host "Cai dat PyTorch CUDA 12.1 (ho tro day du GTX 1080 Pascal sm_61)..."
& $py -m pip install --upgrade pip
& $py -m pip install torch==2.5.1+cu121 torchaudio==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121

Write-Host "Cai dat FastAPI server, pyannote.audio 3.3.2, transformers<5 va VieNeu-TTS..."
& $py -m pip install fastapi uvicorn python-multipart soundfile librosa "pyannote.audio==3.3.2" "transformers<5" vieneu

Write-Host "Kiem tra CUDA trong .venv..."
& $py -c "import torch; print('CUDA OK:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
Write-Host "HOAN TAT! Chay start_worker.bat de bat server (cong 8790, Idle = 0 MB VRAM)." -ForegroundColor Green
