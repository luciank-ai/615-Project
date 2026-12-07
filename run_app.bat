@echo off
cd /d "%~dp0"
echo Starting Hidden Markov Model NLP Studio in 615-Project...
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -m streamlit run app.py
) else (
    python -m streamlit run app.py
)
pause
