@echo off
:: ── Aadhaar PDF Pipeline Launcher ────────────────────────────────────────────
:: Usage:
::   run.bat detect        - scan PDFs and build detected queue
::   run.bat review        - open manual redaction UI
::   run.bat all           - detect then open UI
::   run.bat test          - run all tests
::
:: Edit the paths below to match your setup.
:: ─────────────────────────────────────────────────────────────────────────────

:: ── Environment variables (loaded from .env) ─────────────────────────────────
set PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
set GLOG_minloglevel=2
set FLAGS_use_mkldnn=0

:: ── Paths ─────────────────────────────────────────────────────────────────────
set INPUT_FOLDER=C:\test_aadhaar\input
set OUTPUT_FOLDER=C:\test_aadhaar\output
set STATE_DIR=C:\test_aadhaar\state
set MODEL_DIR=C:\Users\ADMIN\.paddlex\official_models

:: ── Python (use venv if available, else system Python) ───────────────────────
if exist ".venv\Scripts\python.exe" (
    set PYTHON=.venv\Scripts\python.exe
) else (
    set PYTHON=C:\Users\ADMIN\AppData\Local\Programs\Python\Python313\python.exe
)

:: ── Ensure output/state dirs exist ───────────────────────────────────────────
if not exist "%OUTPUT_FOLDER%" mkdir "%OUTPUT_FOLDER%"
if not exist "%STATE_DIR%"     mkdir "%STATE_DIR%"

:: ── Dispatch ─────────────────────────────────────────────────────────────────
set MODE=%1
if "%MODE%"=="" set MODE=all

if "%MODE%"=="test" (
    echo Running tests...
    %PYTHON% -m pytest tests\ -v
    goto end
)

echo.
echo ============================================================
echo  Mode      : %MODE%
echo  Input     : %INPUT_FOLDER%
echo  Output    : %OUTPUT_FOLDER%
echo  State     : %STATE_DIR%
echo  Models    : %MODEL_DIR%
echo ============================================================
echo.

%PYTHON% -m src.run_integration ^
    --input-folder  "%INPUT_FOLDER%"  ^
    --output-folder "%OUTPUT_FOLDER%" ^
    --model-dir     "%MODEL_DIR%"     ^
    --state-dir     "%STATE_DIR%"     ^
    --run-mode      %MODE%            ^
    --verbose

:end
pause
