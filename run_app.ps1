Set-Location $PSScriptRoot
Write-Host "Starting Hidden Markov Model NLP Studio on http://localhost:8501 ..." -ForegroundColor Green
if (Test-Path "$PSScriptRoot\.venv\Scripts\streamlit.exe") {
    & "$PSScriptRoot\.venv\Scripts\streamlit.exe" run app.py
} else {
    streamlit run app.py
}
