@echo off
"%~dp0.venv\Scripts\python.exe" "%~dp0pacs_app\tools\validate_deployment.py" --baseline "%~dp0baselines\PACS_2.0\run_pacs.py" %*
exit /b %errorlevel%
