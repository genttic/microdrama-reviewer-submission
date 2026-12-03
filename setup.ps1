# One-time setup on Windows (PowerShell). Needs Python 3.12+, an NVIDIA GPU (16 GB) and Ollama installed.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# faster-whisper pulls the CPU build of ONNX Runtime, which shadows the GPU build: keep only the GPU one,
# plus the CUDA 13 runtime it loads.
.\.venv\Scripts\python.exe -m pip uninstall -y onnxruntime onnxruntime-gpu
.\.venv\Scripts\python.exe -m pip install onnxruntime-gpu nvidia-cublas nvidia-cuda-runtime nvidia-cudnn-cu13 nvidia-cufft

# Face detection + recognition models (InsightFace buffalo_l, ~280 MB)
if (-not (Test-Path models\buffalo_l\det_10g.onnx)) {
    New-Item -ItemType Directory -Force models\buffalo_l | Out-Null
    Invoke-WebRequest https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip -OutFile models\buffalo_l.zip
    tar -xf models\buffalo_l.zip -C models\buffalo_l
    Remove-Item models\buffalo_l.zip
}

# Local language models (served by Ollama)
ollama pull gemma4:12b
ollama pull gemma4:26b-a4b-it-qat
ollama pull nomic-embed-text
Write-Host "Setup done. Start the app with .\run_server.ps1 (Whisper large-v3 downloads on the first review)."
