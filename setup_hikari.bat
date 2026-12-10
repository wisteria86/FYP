@echo off
rem Sets up Hikari on a fresh Windows PC: Python 3.12, Node.js, the Python environment,
rem the AI models, the .env settings file and the web app. Double-click to run.
rem Safe to run again: finished steps are skipped or repeated without losing anything.
setlocal EnableExtensions
title Hikari setup
cd /d "%~dp0VoiceBot" 2>nul || (
  echo Could not find the VoiceBot folder next to this file.
  goto :fail_quiet
)

echo.
echo  ===============================================
echo    Hikari setup
echo    This downloads about 2 to 3 GB the first time.
echo  ===============================================
echo.

rem ---------------------------------------------------------------- 1. Python 3.12
echo [1/7] Checking for Python 3.12...
call :find_python
if defined PY goto :python_ok
call :need_winget || goto :fail_quiet
echo       Installing Python 3.12 with winget...
winget install --id Python.Python.3.12 -e --scope user --silent --source winget --accept-package-agreements --accept-source-agreements
call :find_python
if not defined PY (
  echo Python 3.12 was installed but could not be found. Close this window and run setup again.
  goto :fail_quiet
)
:python_ok
echo       Using %PY%

rem ---------------------------------------------------------------- 2. Node.js
echo [2/7] Checking for Node.js...
call :find_node
if defined NODE_OK goto :node_ok
call :need_winget || goto :fail_quiet
echo       Installing Node.js LTS with winget...
winget install --id OpenJS.NodeJS.LTS -e --silent --source winget --accept-package-agreements --accept-source-agreements
set "PATH=%ProgramFiles%\nodejs;%PATH%"
call :find_node
if not defined NODE_OK (
  echo Node.js was installed but could not be found. Close this window and run setup again.
  goto :fail_quiet
)
:node_ok
for /f "delims=" %%v in ('node -v') do echo       Using Node.js %%v

rem ---------------------------------------------------------------- 3. Python environment
echo [3/7] Preparing the Python environment...
set "VPY=%CD%\.venv\Scripts\python.exe"
if exist "%VPY%" (
  "%VPY%" -c "import sys; assert sys.version_info[:2]==(3,12)" >nul 2>&1 || (
    echo       The existing .venv is broken or not Python 3.12. Rebuilding it...
    rmdir /s /q .venv
  )
)
if not exist "%VPY%" (
  "%PY%" -m venv .venv || goto :fail_step
)
"%VPY%" -m pip install --upgrade pip --disable-pip-version-check -q || goto :fail_step

rem ---------------------------------------------------------------- 4. Python packages
echo [4/7] Installing Python packages. This is the longest step...
"%VPY%" -m pip install -r requirements.txt --disable-pip-version-check || goto :fail_step
rem Document search needs PyTorch. The CPU build is small and works on every PC.
"%VPY%" -c "import torch" >nul 2>&1 || (
  echo       Installing PyTorch for CPU...
  "%VPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu --disable-pip-version-check || goto :fail_step
)

rem ---------------------------------------------------------------- 5. Settings file
echo [5/7] Checking the settings file...
if not exist ".env" (
  copy /y ".env.template" ".env" >nul || goto :fail_step
  echo       Created .env from .env.template.
)
findstr /b /c:"LLM_API_KEY=your_llm_api_key_here" ".env" >nul && call :ask_key
findstr /r /b /c:"ADMIN_EMAILS=$" ".env" >nul && call :ask_admin

rem ---------------------------------------------------------------- 6. Models
echo [6/7] Downloading speech, voice and document-search models...
"%VPY%" scripts\setup_models.py
if errorlevel 1 (
  echo       Some models failed to download. Hikari still starts, and they download on first use.
  echo       Run this setup again later to retry.
)

rem ---------------------------------------------------------------- 7. Web app
echo [7/7] Building the web app...
pushd frontend
call npm ci --no-audit --no-fund || call npm install --no-audit --no-fund || (popd & goto :fail_step)
call npm run build || (popd & goto :fail_step)
popd

echo.
echo  ===============================================
echo    Hikari is set up.
echo    Start it any time with VoiceBot\start_hikari.cmd
echo  ===============================================
echo.
choice /c YN /m "Start Hikari now"
if errorlevel 2 goto :done
call start_hikari.cmd
:done
endlocal
exit /b 0

rem ================================================================ helpers

:find_python
set "PY="
for /f "delims=" %%p in ('py -3.12 -c "import sys; print(sys.executable)" 2^>nul') do set "PY=%%p"
if defined PY exit /b 0
for %%p in ("%LOCALAPPDATA%\Programs\Python\Python312\python.exe" "%ProgramFiles%\Python312\python.exe") do (
  if exist %%p set "PY=%%~p"
)
if defined PY exit /b 0
for /f "delims=" %%p in ('python -c "import sys; assert sys.version_info[:2]==(3,12); print(sys.executable)" 2^>nul') do set "PY=%%p"
exit /b 0

:find_node
set "NODE_OK="
where npm >nul 2>&1 && where node >nul 2>&1 && set "NODE_OK=1"
exit /b 0

:need_winget
where winget >nul 2>&1 && exit /b 0
echo.
echo winget is not available, so setup cannot install the missing tools for you.
echo Install these by hand, then run setup again:
echo   Python 3.12:  https://www.python.org/downloads/release/python-31210/
echo   Node.js LTS:  https://nodejs.org/
exit /b 1

:ask_key
echo.
echo       Hikari's characters need an LLM API key. The default provider is Groq,
echo       which has a free tier: https://console.groq.com/keys
set "HIKARI_KEY="
set /p "HIKARI_KEY=      Paste your Groq API key, or press Enter to add it to .env later: "
if not defined HIKARI_KEY (
  echo       Skipped. Put your key on the LLM_API_KEY line in VoiceBot\.env before starting.
  exit /b 0
)
call :set_env LLM_API_KEY HIKARI_KEY
exit /b 0

:ask_admin
echo.
set "HIKARI_ADMIN="
set /p "HIKARI_ADMIN=      Email of the account that should be admin, or press Enter to skip: "
if not defined HIKARI_ADMIN exit /b 0
call :set_env ADMIN_EMAILS HIKARI_ADMIN
exit /b 0

:set_env
rem Replaces the line NAME=... in .env with the value held in the variable named by %2.
rem PowerShell reads the value from the environment, so special characters stay intact.
set "HIKARI_NAME=%~1"
set "HIKARI_VALUE_VAR=%~2"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$n=$env:HIKARI_NAME; $v=[Environment]::GetEnvironmentVariable($env:HIKARI_VALUE_VAR).Trim();" ^
  "$lines=[IO.File]::ReadAllLines('.env') | ForEach-Object { if ($_ -like ($n+'=*')) { $n+'='+$v } else { $_ } };" ^
  "[IO.File]::WriteAllLines((Resolve-Path '.env'), $lines, (New-Object Text.UTF8Encoding $false))"
if errorlevel 1 (echo       Could not write %~1 to .env. Edit VoiceBot\.env by hand.) else (echo       Saved %~1 to .env.)
exit /b 0

:fail_step
echo.
echo Setup stopped because the step above failed. Read the error, fix it, and run setup again.
echo Steps that already finished will be skipped quickly.
:fail_quiet
echo.
pause
endlocal
exit /b 1
