@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" ninja_cam.py %*
