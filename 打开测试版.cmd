@echo off
setlocal
cd /d "%~dp0"
set "TEST_ENV=%~dp0.test-env"
set "PATH=%TEST_ENV%;%TEST_ENV%\Library\bin;%TEST_ENV%\Scripts;%PATH%"
set "NAPARI_CONFIG=%~dp0.test-config\settings.yaml"
if not exist "%TEST_ENV%\python.exe" (
    echo Test environment missing: %TEST_ENV%
    pause
    exit /b 1
)
if "%~1"=="" (
    "%TEST_ENV%\python.exe" -m napari_lutify --demo
) else (
    "%TEST_ENV%\python.exe" -m napari_lutify %*
)
if errorlevel 1 pause
