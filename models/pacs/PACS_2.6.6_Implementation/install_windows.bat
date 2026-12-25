@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 goto use_python
for %%V in (3.13 3.12 3.11 3.10) do (
  py -%%V -c "import sys" >nul 2>nul
  if not errorlevel 1 (
    py -%%V -m venv .venv
    if errorlevel 1 goto fail
    goto install
  )
)
:use_python
python -c "import sys; assert (3,10) <= sys.version_info[:2] < (3,14), 'Python 3.10-3.13 required'"
if errorlevel 1 goto fail
python -m venv .venv
if errorlevel 1 goto fail
:install
set N=0
for %%F in (wheels\pacs_proteomics-*.whl) do (
  set /a N+=1 >nul
  set "WHEEL=%%F"
)
if not "%N%"=="1" goto fail
".venv\Scripts\python.exe" -c "import sys; assert (3,10) <= sys.version_info[:2] < (3,14)"
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install "%WHEEL%"
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 goto fail
".venv\Scripts\pacs.exe" --version
if errorlevel 1 goto fail
echo Installation completed. See START_ZH.md.
exit /b 0
:fail
echo Installation failed. Check Python 3.10-3.13, one bundled wheel, and dependency/network errors above.
exit /b 1
