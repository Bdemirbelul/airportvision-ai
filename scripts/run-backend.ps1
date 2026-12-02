$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location (Join-Path $Root "backend")
$Python = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
  py -3.12 -m venv .venv
  & $Python -m pip install -r requirements.txt
}
& $Python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
