@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
pushd "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" (
    set "LM_PY=.venv\Scripts\python.exe"
    goto :found
)
where py >nul 2>nul
if not errorlevel 1 (
    py -3.11 -c "import sys; assert sys.maxsize > 2**32" >nul 2>nul
    if not errorlevel 1 (
        set "LM_PY=py -3.11"
        goto :found
    )
    py -3.12 -c "import sys; assert sys.maxsize > 2**32" >nul 2>nul
    if not errorlevel 1 (
        set "LM_PY=py -3.12"
        goto :found
    )
)
python -c "import sys; assert sys.version_info[:2] in [(3,11),(3,12)] and sys.maxsize > 2**32" >nul 2>nul
if not errorlevel 1 (
    set "LM_PY=python"
    goto :found
)
echo Please install 64-bit Python 3.11 or 3.12 from https://www.python.org/downloads/windows/
echo Then reopen LianMo.bat.
pause
popd
exit /b 1
:found
%LM_PY% -X utf8 lianmo.py %*
set "RC=%errorlevel%"
if not "%RC%"=="0" if "%~1"=="" pause
popd
exit /b %RC%
