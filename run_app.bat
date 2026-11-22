@echo off
cd /d "%~dp0"
echo Starting Hidden Markov Model NLP Studio in 615-Project...
if exist "%~dp0.venv\Scripts\streamlit.exe" (
    "%~dp0.venv\Scripts\streamlit.exe" run app.py
) else (
    streamlit run app.py
)
pause
