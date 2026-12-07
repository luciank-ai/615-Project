Set-Location $PSScriptRoot
Write-Host "Starting Hidden Markov Model NLP Studio on http://localhost:8501 ..." -ForegroundColor Green
$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (Test-Path $venvPython) {
    & $venvPython -m streamlit run app.py
} else {
    python -m streamlit run app.py
}
