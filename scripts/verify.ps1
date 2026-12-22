$ErrorActionPreference = "Stop"

Write-Host "Running tests..." -ForegroundColor Cyan
uv run pytest -q

Write-Host "Running Ruff..." -ForegroundColor Cyan
uv run ruff check .

Write-Host "Phase 1 verification passed." -ForegroundColor Green
