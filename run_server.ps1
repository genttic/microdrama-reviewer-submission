# Start the reviewer web app on http://localhost:8000 (Ollama must be running with the two Gemma 4 models pulled).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
& .\.venv\Scripts\python.exe -m uvicorn app.server:app --host 0.0.0.0 --port 8000
