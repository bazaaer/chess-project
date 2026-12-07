@echo off
setlocal
rem Resolve config and checkpoint paths relative to this launcher.
cd /d "%~dp0.." || exit /b 1
set "interpreter=%PYTHON%"
if not defined interpreter (
    if exist ".venv\Scripts\python.exe" (
        set "interpreter=%CD%\.venv\Scripts\python.exe"
    ) else (
        set "interpreter=python"
    )
)
"%interpreter%" -u -m fiveaichess.engines.capri_engine --config configs/capri-final.toml %*
exit /b %errorlevel%
